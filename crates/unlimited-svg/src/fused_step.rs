//! Every decoder layer of a one-token decode step in a single CUDA launch
//! (`kernels/decode_step.cu`).
//!
//! With one kernel per operation a token took about 110 launches, and the many small kernels
//! left the memory bus idle while they started and drained, so a step took more than twice as
//! long as streaming its weights does. One cooperative launch keeps a block on every SM for the
//! whole step, with grid-wide barriers between its phases. The kernel writes the token's keys and
//! values straight into the cache buffers, which are grown beforehand.
//!
//! Its sums run in a different order from the per-operation kernels, so results can differ in the
//! last bits: it is off with `UNLIMITED_SVG_EXACT=1` (and with `UNLIMITED_SVG_FUSED=0`), and
//! answers `None` for a model or step it does not handle, so the caller runs the layers one by
//! one.

use crate::{config::DeepseekV2Config, transformer::cache::DynamicCache, transformer::weights::TransformerWeights};
use anyhow::Result;
use candle_core::Tensor;

/// The layers' weight addresses, built the first time a step runs fused.
#[derive(Clone, Default)]
pub struct FusedStep {
    #[cfg(feature = "cuda")]
    plan: std::sync::Arc<std::sync::OnceLock<Option<cuda::Plan>>>,
    #[cfg(feature = "cuda")]
    caches: std::sync::Arc<std::sync::Mutex<Option<cuda::Caches>>>,
}

impl std::fmt::Debug for FusedStep {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("FusedStep")
    }
}

/// The hidden state after every decoder layer for the one token `x` (f32, `hidden` elements, on
/// the GPU) at the position `cos` and `sin` rotate to, appending its keys and values to `cache`.
/// `None` when the fused step does not apply; the cache is then untouched.
pub fn decode_layers(
    x: &Tensor,
    weights: &TransformerWeights,
    cfg: &DeepseekV2Config,
    rope: (&Tensor, &Tensor),
    cache: &mut DynamicCache,
) -> Result<Option<Tensor>> {
    if !crate::fused_moe::wanted() || crate::fused_ops::exact() {
        return Ok(None);
    }
    #[cfg(feature = "cuda")]
    {
        cuda::decode_layers(x, weights, cfg, rope, cache)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, weights, cfg, rope, cache);
        Ok(None)
    }
}

#[cfg(feature = "cuda")]
#[allow(unsafe_code)]
pub(crate) mod cuda {
    use super::{DeepseekV2Config, DynamicCache, Result, Tensor, TransformerWeights};
    use crate::core::profile;
    use crate::fused_moe::cuda::{address, ptx::DECODE_STEP};
    use crate::transformer::weights::{DenseMlpWeights, LinearWeights, MlpWeights};
    use candle_core::cuda_backend::cudarc::driver::{
        CudaSlice, DevicePtr, DeviceRepr, LaunchConfig, PushKernelArg, sys::CUdevice_attribute, sys::CUfunction_attribute_enum,
    };
    use candle_core::{CudaDevice, CudaStorage, DType, Device, Storage, op::BackpropOp};

    const MODULE: &str = "unlimited_svg_decode_step";
    /// Matches `THREADS`, `HEAD_DIM`, `CHUNK`, `MAX_EXPERTS`, `MAX_TOPK`, `PLAN_SLOTS` and
    /// `CACHE_SLOTS` in the kernel.
    const THREADS: u32 = 256;
    const HEAD_DIM: usize = 128;
    const CHUNK: usize = 32;
    const MAX_EXPERTS: usize = 256;
    const MAX_TOPK: usize = 16;
    const PLAN_SLOTS: usize = 16;
    const CACHE_SLOTS: usize = 3;
    /// The kernel's phases in each layer, in order, as the profile names them; each includes
    /// the wait at the barrier that ends it.
    const PHASES: [&str; 7] =
        ["step.norm+qkv", "step.attention", "step.merge", "step.out_proj", "step.norm+router+shared_gate_up", "step.route+gate_up", "step.down"];
    /// Matches `PARTS`: the output and down projections are split in this many parts.
    const PARTS: usize = 2;
    /// Floats of the attention work area: query, key, CHUNK scores, two partial mixes, two stats.
    const ATTENTION_WORK: usize = 2 * HEAD_DIM + CHUNK + 2 * HEAD_DIM + 2;
    /// Shared memory a block may use without opting in to more.
    const SHARED_DEFAULT: usize = 48 * 1024;
    /// The most dynamic shared memory we ask for.
    const SHARED_MAX: usize = 96 * 1024;

    /// `StepArgs` in the kernel, field for field.
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct StepArgs {
        plans: u64,
        caches: u64,
        resid: u64,
        x_in: u64,
        x_out: u64,
        qkv: u64,
        partial: u64,
        mixed: u64,
        attn_out: u64,
        h: u64,
        mlp_out: u64,
        router_logits: u64,
        cos: u64,
        sin: u64,
        barrier: u64,
        times: u64,
        layers: i32,
        hidden: i32,
        heads: i32,
        rope_dim: i32,
        past: i32,
        chunks: i32,
        experts: i32,
        topk: i32,
        moe_inter: i32,
        norm_topk: i32,
        barriers_only: i32,
        routed_scale: f32,
        eps: f32,
        inv_n: f32,
        inv_scale: f32,
    }

    // SAFETY: `StepArgs` is `repr(C)`, made only of integers and floats, and laid out as the
    // kernel's `StepArgs` (sixteen 64-bit values, eleven 32-bit integers, four floats).
    unsafe impl DeviceRepr for StepArgs {}

    pub(super) struct Plan {
        plans: CudaSlice<u64>,
        /// Each MoE layer's expert address table, kept alive for `plans` to point into.
        _tables: Vec<CudaSlice<u64>>,
        barrier: CudaSlice<u32>,
        layers: usize,
        heads: usize,
        rope_dim: usize,
        experts: usize,
        topk: usize,
        moe_inter: usize,
        /// The widest MLP hidden row of any layer.
        widest_mlp: usize,
        blocks: u32,
        shared_bytes: usize,
    }

    /// The cache addresses last sent to the GPU, sent again only when a buffer moves.
    pub(super) struct Caches {
        host: Vec<u64>,
        device: CudaSlice<u64>,
    }

    fn norm_address(weight: &Tensor, hidden: usize) -> Result<Option<u64>> {
        address(Some(&weight.reshape((1, hidden))?), 1, hidden)
    }

    /// A projection weight's address, when it has no bias, its rows are a multiple of 8 values and
    /// it starts 16-byte aligned, as the kernel's 16-byte reads need.
    fn linear_address(linear: &LinearWeights, rows: usize, cols: usize) -> Result<Option<u64>> {
        if linear.bias.is_some() || !cols.is_multiple_of(8) {
            return Ok(None);
        }
        Ok(address(linear.weight.as_ref(), rows, cols)?.filter(|at| at.is_multiple_of(16)))
    }

    /// Gate, up and down addresses and the width of a dense MLP.
    fn dense_addresses(mlp: &DenseMlpWeights, hidden: usize) -> Result<Option<([u64; 3], usize)>> {
        let inter = mlp.gate_proj.out_dim;
        if !inter.is_multiple_of(8) || inter == 0 {
            return Ok(None);
        }
        let gate = linear_address(&mlp.gate_proj, inter, hidden)?;
        let up = linear_address(&mlp.up_proj, inter, hidden)?;
        let down = linear_address(&mlp.down_proj, hidden, inter)?;
        Ok(match (gate, up, down) {
            (Some(gate), Some(up), Some(down)) => Some(([gate, up, down], inter)),
            _ => None,
        })
    }

    fn build_plan(weights: &TransformerWeights, cfg: &DeepseekV2Config, device: &CudaDevice) -> Result<Option<Plan>> {
        let hidden = cfg.hidden_size;
        let heads = cfg.num_attention_heads;
        if heads == 0 || !hidden.is_multiple_of(heads) || hidden / heads != HEAD_DIM || weights.layers.is_empty() {
            return Ok(None);
        }
        let width = heads * HEAD_DIM;
        let rope_dim = match cfg.qk_rope_head_dim {
            Some(0) | None => HEAD_DIM,
            Some(dim) => dim,
        };
        let topk = cfg.num_experts_per_tok.unwrap_or(0);
        let moe_inter = cfg.moe_intermediate_size.unwrap_or(0);
        let fits = cfg.num_key_value_heads.unwrap_or(heads) == heads
            && cfg.v_head_dim.filter(|&d| d > 0).unwrap_or(HEAD_DIM) == HEAD_DIM
            && cfg.q_lora_rank.is_none()
            && cfg.kv_lora_rank.is_none()
            && !cfg.use_mla
            && rope_dim.is_multiple_of(2)
            && rope_dim <= HEAD_DIM
            && hidden.is_multiple_of(8)
            && moe_inter.is_multiple_of(8)
            && (heads * HEAD_DIM / PARTS).is_multiple_of(8)
            && topk <= MAX_TOPK
            && cfg.hidden_act == "silu"
            && cfg.scoring_func.as_deref().unwrap_or("softmax") == "softmax"
            && cfg.topk_method.as_deref().unwrap_or("greedy") == "greedy";
        if !fits {
            return Ok(None);
        }

        let mut plans = Vec::with_capacity(weights.layers.len() * PLAN_SLOTS);
        let mut tables = Vec::new();
        let mut experts = 0;
        let mut widest_mlp = 0;
        for layer in &weights.layers {
            let mut slots = [0u64; PLAN_SLOTS];
            let (Some(input_norm), Some(post_norm)) =
                (norm_address(&layer.input_layernorm.weight, hidden)?, norm_address(&layer.post_attention_layernorm.weight, hidden)?)
            else {
                return Ok(None);
            };
            slots[0] = input_norm;
            slots[1] = post_norm;
            let attention = &layer.attention;
            for (slot, linear) in [&attention.q_proj, &attention.k_proj, &attention.v_proj].into_iter().enumerate() {
                let Some(at) = linear_address(linear, width, hidden)? else { return Ok(None) };
                slots[2 + slot] = at;
            }
            let Some(o) = linear_address(&attention.o_proj, hidden, width)? else { return Ok(None) };
            slots[5] = o;
            match &layer.mlp {
                MlpWeights::Dense(dense) => {
                    let Some(([gate, up, down], inter)) = dense_addresses(dense, hidden)? else { return Ok(None) };
                    slots[7] = gate;
                    slots[8] = up;
                    slots[9] = down;
                    slots[10] = inter as u64;
                    widest_mlp = widest_mlp.max(inter);
                }
                MlpWeights::Moe(moe) => {
                    let count = moe.experts.len();
                    if count == 0
                        || count > MAX_EXPERTS
                        || topk == 0
                        || moe_inter == 0
                        || moe.aux_bias.is_some()
                        || (experts != 0 && experts != count)
                    {
                        return Ok(None);
                    }
                    experts = count;
                    let Some(router) = address(Some(&moe.gate_weight), count, hidden)?.filter(|at| at.is_multiple_of(16)) else { return Ok(None) };
                    let mut table = Vec::with_capacity(count * 3);
                    for pick in 0..3 {
                        for expert in &moe.experts {
                            let (linear, rows, cols) = match pick {
                                0 => (&expert.gate_proj, moe_inter, hidden),
                                1 => (&expert.up_proj, moe_inter, hidden),
                                _ => (&expert.down_proj, hidden, moe_inter),
                            };
                            let Some(at) = linear_address(linear, rows, cols)? else { return Ok(None) };
                            table.push(at);
                        }
                    }
                    let table = device.clone_htod(&table)?;
                    let table_at = slice_address(&table, &device.cuda_stream());
                    slots[6] = 1;
                    slots[7] = router;
                    slots[11] = table_at;
                    let mut shared_inter = 0;
                    if let Some(shared) = &moe.shared_experts {
                        let Some(([gate, up, down], inter)) = dense_addresses(shared, hidden)? else { return Ok(None) };
                        slots[12] = gate;
                        slots[13] = up;
                        slots[14] = down;
                        slots[15] = inter as u64;
                        shared_inter = inter;
                    }
                    widest_mlp = widest_mlp.max(topk * moe_inter + shared_inter);
                    tables.push(table);
                }
            }
            plans.extend_from_slice(&slots);
        }

        let widest = width.max(widest_mlp).max(ATTENTION_WORK);
        let shared_bytes = (hidden + widest) * 4;
        if shared_bytes > SHARED_MAX {
            return Ok(None);
        }
        let func = device.get_or_load_custom_func("decode_step", MODULE, DECODE_STEP)?;
        if shared_bytes > SHARED_DEFAULT {
            func.set_attribute(CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, shared_bytes as i32)?;
        }
        let per_sm = func.occupancy_max_active_blocks_per_multiprocessor(THREADS, shared_bytes, None)?;
        let sms = device.cuda_stream().context().attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?;
        // Blocks per SM: two unless `UNLIMITED_SVG_STEP_BLOCKS` asks for another number, at most
        // what fits at once.
        let wanted = std::env::var("UNLIMITED_SVG_STEP_BLOCKS").ok().and_then(|value| value.parse::<u32>().ok()).unwrap_or(2);
        let blocks = per_sm.min(wanted.max(1)) * u32::try_from(sms).unwrap_or(0);
        if blocks == 0 {
            return Ok(None);
        }
        Ok(Some(Plan {
            plans: device.clone_htod(&plans)?,
            _tables: tables,
            barrier: device.alloc_zeros::<u32>(2)?,
            layers: weights.layers.len(),
            heads,
            rope_dim,
            experts,
            topk,
            moe_inter,
            widest_mlp,
            blocks,
            shared_bytes,
        }))
    }

    fn f32_address(tensor: &Tensor, stream: &std::sync::Arc<candle_core::cuda_backend::cudarc::driver::CudaStream>) -> Result<Option<u64>> {
        if tensor.dtype() != DType::F32 || !tensor.layout().is_contiguous() {
            return Ok(None);
        }
        let (storage, layout) = tensor.storage_and_layout();
        let Storage::Cuda(storage) = &*storage else { return Ok(None) };
        let (base, _sync) = storage.as_cuda_slice::<f32>()?.device_ptr(stream);
        Ok(Some(base + (layout.start_offset() * 4) as u64))
    }

    fn slice_address<T>(slice: &CudaSlice<T>, stream: &std::sync::Arc<candle_core::cuda_backend::cudarc::driver::CudaStream>) -> u64 {
        let (at, _sync) = slice.device_ptr(stream);
        at
    }

    /// The device address of every layer's cache buffers and capacity, as the kernel reads them;
    /// sent to the GPU again only when a buffer has moved. The table stays alive in `fused` until
    /// the next change, and a replaced one is freed in stream order, after the launches using it.
    fn cache_table(fused: &super::FusedStep, cache: &DynamicCache, plan: &Plan, device: &CudaDevice) -> Result<Option<u64>> {
        let stream = device.cuda_stream();
        let mut addresses = Vec::with_capacity(plan.layers * CACHE_SLOTS);
        for layer in 0..plan.layers {
            let Some(entry) = cache.get(layer) else { return Ok(None) };
            let (key, value) = entry.buffers();
            let dims = key.dims();
            if dims.len() != 4 || dims[0] != 1 || dims[1] != plan.heads || dims[3] != HEAD_DIM || value.dims() != dims {
                return Ok(None);
            }
            let (Some(key_at), Some(value_at)) = (f32_address(key, &stream)?, f32_address(value, &stream)?) else { return Ok(None) };
            addresses.extend_from_slice(&[key_at, value_at, dims[2] as u64]);
        }
        let mut sent = fused.caches.lock().map_err(|_| anyhow::anyhow!("fused step cache table poisoned"))?;
        if sent.as_ref().is_none_or(|caches| caches.host != addresses) {
            *sent = Some(Caches { device: device.clone_htod(&addresses)?, host: addresses });
        }
        Ok(sent.as_ref().map(|caches| slice_address(&caches.device, &stream)))
    }

    pub(super) fn decode_layers(
        x: &Tensor,
        weights: &TransformerWeights,
        cfg: &DeepseekV2Config,
        rope: (&Tensor, &Tensor),
        cache: &mut DynamicCache,
    ) -> Result<Option<Tensor>> {
        let Device::Cuda(device) = x.device() else { return Ok(None) };
        let hidden = cfg.hidden_size;
        if x.dtype() != DType::F32 || x.elem_count() != hidden {
            return Ok(None);
        }
        let fused = &weights.fused_step;
        let plan = match fused.plan.get() {
            Some(plan) => plan,
            None => {
                let built = build_plan(weights, cfg, device)?;
                fused.plan.get_or_init(|| built)
            }
        };
        let Some(plan) = plan.as_ref() else { return Ok(None) };
        let (cos, sin) = (rope.0.contiguous()?, rope.1.contiguous()?);
        if cos.elem_count() != plan.rope_dim || sin.elem_count() != plan.rope_dim {
            return Ok(None);
        }
        // Every layer must hold the same past, then gets room for this token.
        let Some(past) = cache.uniform_len(plan.layers) else { return Ok(None) };
        if past == 0 || past >= i32::MAX as usize / 2 {
            return Ok(None);
        }
        cache.reserve_next(plan.layers)?;
        let stream = device.cuda_stream();
        let Some(caches_at) = cache_table(&weights.fused_step, cache, plan, device)? else { return Ok(None) };

        let x = x.contiguous()?;
        let (Some(x_at), Some(cos_at), Some(sin_at)) = (f32_address(&x, &stream)?, f32_address(&cos, &stream)?, f32_address(&sin, &stream)?) else {
            return Ok(None);
        };
        let width = plan.heads * HEAD_DIM;
        let chunks = (past + 1).div_ceil(CHUNK);
        // SAFETY: the kernel writes every element of these buffers before it reads it.
        let (resid, out, qkv, partial, mixed, attn_out, h, mlp_out, router_logits) = unsafe {
            (
                device.alloc::<f32>(2 * hidden)?,
                device.alloc::<f32>(hidden)?,
                device.alloc::<f32>(3 * width)?,
                device.alloc::<f32>(plan.heads * chunks * (HEAD_DIM + 2))?,
                device.alloc::<f32>(width)?,
                device.alloc::<f32>(PARTS * hidden)?,
                device.alloc::<f32>(plan.widest_mlp.max(1))?,
                device.alloc::<f32>(PARTS * hidden)?,
                device.alloc::<f32>(plan.experts.max(1))?,
            )
        };
        // `UNLIMITED_SVG_STEP_TIMES=1`: the kernel notes the GPU clock after each phase, and the
        // phases' times join the profile. `UNLIMITED_SVG_STEP_BARRIERS_ONLY=1` skips all the
        // work, to time the barriers alone: the answer is then wrong.
        let timed = std::env::var_os("UNLIMITED_SVG_STEP_TIMES").is_some_and(|value| value != "0");
        let barriers_only = std::env::var_os("UNLIMITED_SVG_STEP_BARRIERS_ONLY").is_some_and(|value| value != "0");
        let marks = 1 + plan.layers * PHASES.len();
        let times = if timed { Some(device.alloc_zeros::<u64>(marks)?) } else { None };
        let args = StepArgs {
            plans: slice_address(&plan.plans, &stream),
            caches: caches_at,
            resid: slice_address(&resid, &stream),
            x_in: x_at,
            x_out: slice_address(&out, &stream),
            qkv: slice_address(&qkv, &stream),
            partial: slice_address(&partial, &stream),
            mixed: slice_address(&mixed, &stream),
            attn_out: slice_address(&attn_out, &stream),
            h: slice_address(&h, &stream),
            mlp_out: slice_address(&mlp_out, &stream),
            router_logits: slice_address(&router_logits, &stream),
            cos: cos_at,
            sin: sin_at,
            barrier: slice_address(&plan.barrier, &stream),
            times: times.as_ref().map_or(0, |times| slice_address(times, &stream)),
            layers: plan.layers as i32,
            hidden: hidden as i32,
            heads: plan.heads as i32,
            rope_dim: plan.rope_dim as i32,
            past: past as i32,
            chunks: chunks as i32,
            experts: plan.experts as i32,
            topk: plan.topk as i32,
            moe_inter: plan.moe_inter as i32,
            norm_topk: i32::from(cfg.norm_topk_prob),
            barriers_only: i32::from(barriers_only),
            routed_scale: cfg.routed_scaling_factor,
            eps: cfg.rms_norm_eps,
            inv_n: (1.0 / hidden as f64) as f32,
            inv_scale: (1.0 / (HEAD_DIM as f64).sqrt()) as f32,
        };
        let func = device.get_or_load_custom_func("decode_step", MODULE, DECODE_STEP)?;
        let mut launch = stream.launch_builder(&func);
        launch.arg(&args);
        let config = LaunchConfig { grid_dim: (plan.blocks, 1, 1), block_dim: (THREADS, 1, 1), shared_mem_bytes: plan.shared_bytes as u32 };
        profile::kernel("kernel.decode_step", x.device(), || {
            // SAFETY: `args` matches the kernel's `StepArgs`. Its addresses are of live buffers:
            // the weights `plan` was built from (owned by `weights`), the plan and cache tables,
            // the buffers allocated above (freed in stream order after the launch), `x`, `cos`
            // and `sin`; every layer's cache holds at least `past + 1` rows (reserved above) of
            // `heads × 128` floats. The grid is the number of blocks that fit on the GPU at once,
            // as the cooperative launch needs, with the shared memory the plan sized and allowed.
            unsafe { launch.launch_cooperative(config) }?;
            Ok(())
        })?;
        cache.advance(plan.layers)?;
        if let Some(times) = times {
            let times = stream.clone_dtoh(&times)?;
            for (i, pair) in times.windows(2).enumerate() {
                let took = std::time::Duration::from_nanos(pair[1].saturating_sub(pair[0]));
                profile::record(PHASES[i % PHASES.len()], took);
            }
        }
        let out = CudaStorage::wrap_cuda_slice(out, device.clone());
        Ok(Some(Tensor::from_storage(Storage::Cuda(out), x.shape().clone(), BackpropOp::none(), false)))
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use crate::transformer::decoder::TransformerDecoder;
    use candle_core::{DType, Device};
    use std::sync::Arc;

    /// Small random weights of whatever shape is asked for.
    struct RandomWeights;

    impl candle_nn::var_builder::SimpleBackend for RandomWeights {
        fn get(&self, s: candle_core::Shape, _: &str, _: candle_nn::Init, dtype: DType, dev: &Device) -> candle_core::Result<Tensor> {
            Tensor::randn(0f32, 0.05, s, dev)?.to_dtype(dtype)
        }

        fn get_unchecked(&self, name: &str, _: DType, _: &Device) -> candle_core::Result<Tensor> {
            candle_core::bail!("`{name}` needs a shape")
        }

        fn contains_tensor(&self, name: &str) -> bool {
            !name.ends_with("bias")
        }
    }

    /// Unlimited-SVG's decoder shrunk to two layers (one dense, one of experts) of 128-wide heads.
    fn small_decoder(device: &Device) -> Result<(TransformerDecoder, Arc<DeepseekV2Config>)> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/unlimited-svg-config.json");
        let mut cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path)?)?;
        let small = serde_json::json!({"hidden_size": 256, "intermediate_size": 384, "moe_intermediate_size": 64, "n_routed_experts": 8,
            "num_experts_per_tok": 3, "n_shared_experts": 1, "num_attention_heads": 2, "num_key_value_heads": 2, "num_hidden_layers": 2,
            "vocab_size": 16});
        for (key, value) in small.as_object().into_iter().flatten() {
            cfg["language_config"][key] = value.clone();
        }
        let cfg: crate::config::DeepseekOcrConfig = serde_json::from_value(cfg)?;
        let cfg = Arc::new(cfg.resolved_language_config()?);
        let vb = candle_nn::VarBuilder::from_backend(Box::new(RandomWeights), DType::BF16, device.clone());
        let weights = Arc::new(TransformerWeights::load(&cfg, &vb)?);
        Ok((TransformerDecoder::new(cfg.clone(), weights), cfg))
    }

    /// Two decode steps in one launch each land where the layer-by-layer kernels do, and the
    /// second step reads the keys and values the first wrote into the cache.
    #[test]
    fn the_one_launch_step_matches_the_layer_by_layer_kernels() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let (decoder, cfg) = small_decoder(&device)?;
        let hidden = cfg.hidden_size;
        let prompt = Tensor::randn(0f32, 1.0, (1, 70, hidden), &device)?;
        let (mut fused, mut layered) = (DynamicCache::new(), DynamicCache::new());
        decoder.forward(&prompt, None, None, Some(&mut fused), true)?;
        decoder.forward(&prompt, None, None, Some(&mut layered), true)?;
        for step in 0..2 {
            let x = Tensor::randn(0f32, 1.0, (1, 1, hidden), &device)?;
            let past = fused.seq_len().unwrap_or(0);
            let one_launch = decoder.forward(&x, None, None, Some(&mut fused), true)?.hidden_states;
            // An all-ones padding mask changes nothing but sends the step down the layer-by-layer path.
            let keep_all = Tensor::ones((1, past + 1), DType::F32, &device)?;
            let reference = decoder.forward(&x, Some(&keep_all), None, Some(&mut layered), true)?.hidden_states;
            assert_eq!(fused.seq_len(), layered.seq_len());
            let worst = (one_launch - &reference)?.abs()?.max_all()?.to_scalar::<f32>()?;
            let scale = reference.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(worst <= scale * 1e-3, "step {step}: worst difference {worst} against values up to {scale}");
        }
        Ok(())
    }
}
