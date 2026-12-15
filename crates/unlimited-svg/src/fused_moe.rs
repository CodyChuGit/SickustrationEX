//! Our own CUDA kernels for one decode step of a mixture-of-experts layer.
//!
//! Decoding runs one token at a time, so a layer's experts are a handful of small matrix-vector
//! products. Run as separate tensor operations they cost dozens of GPU launches and a copy of the
//! routing back to the CPU per layer, which made the experts about half of every token. The
//! kernels in `kernels/moe_decode.cu` do the routing and all chosen experts in three launches.
//!
//! Without the `cuda` feature, or when a layer does not fit what the kernels handle, this answers
//! `None` and the caller runs the tensor path. `UNLIMITED_SVG_FUSED=0` forces the tensor path,
//! to compare the two.

use crate::{config::DeepseekV2Config, transformer::weights::MoeWeights};
use anyhow::Result;
use candle_core::Tensor;

/// The device addresses of a layer's expert weights, built the first time the layer runs fused.
#[derive(Clone, Default)]
pub struct FusedMoe {
    #[cfg(feature = "cuda")]
    table: std::sync::Arc<std::sync::OnceLock<Option<cuda::Table>>>,
}

impl std::fmt::Debug for FusedMoe {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("FusedMoe")
    }
}

/// Whether our kernels may run: `UNLIMITED_SVG_FUSED=0` turns them all off.
pub(crate) fn wanted() -> bool {
    static WANTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *WANTED.get_or_init(|| std::env::var_os("UNLIMITED_SVG_FUSED").is_none_or(|value| value != "0"))
}

/// The routed experts' combined output for one token, `x` shaped like the layer input, or `None`
/// when the fused kernels do not apply. Shared experts are not included.
pub fn routed_experts(x: &Tensor, moe: &MoeWeights, cfg: &DeepseekV2Config) -> Result<Option<Tensor>> {
    if !wanted() {
        return Ok(None);
    }
    #[cfg(feature = "cuda")]
    {
        cuda::routed_experts(x, moe, cfg)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, moe, cfg);
        Ok(None)
    }
}

#[cfg(feature = "cuda")]
#[allow(unsafe_code)]
pub(crate) mod cuda {
    use super::{DeepseekV2Config, MoeWeights, Result, Tensor};
    use candle_core::cuda_backend::cudarc::driver::{CudaSlice, DevicePtr, LaunchConfig, PushKernelArg};
    use candle_core::{CudaStorage, DType, Device, Storage, op::BackpropOp};

    /// Our kernels, compiled to PTX by `build.rs`.
    pub(crate) mod ptx {
        include!(concat!(env!("OUT_DIR"), "/ptx.rs"));
    }
    use ptx::MOE_DECODE;

    const MODULE: &str = "unlimited_svg_moe_decode";
    const THREADS: u32 = 256;
    const WARPS: u32 = THREADS / 32;
    /// Shared memory a block may use without opting in to more.
    const SHARED_LIMIT: usize = 48 * 1024;

    pub(super) struct Table {
        gate: u64,
        /// Every expert's gate weight, then every up weight, then every down weight.
        experts: CudaSlice<u64>,
        hidden: usize,
        inter: usize,
    }

    /// Device address of a bf16 weight's first element, if it is a contiguous, 8-byte aligned
    /// CUDA tensor of `rows × cols`.
    pub(crate) fn address(weight: Option<&Tensor>, rows: usize, cols: usize) -> Result<Option<u64>> {
        let Some(weight) = weight else { return Ok(None) };
        if weight.dtype() != DType::BF16 || weight.dims() != [rows, cols] {
            return Ok(None);
        }
        let (storage, layout) = weight.storage_and_layout();
        let Storage::Cuda(storage) = &*storage else { return Ok(None) };
        if !layout.is_contiguous() {
            return Ok(None);
        }
        let slice = storage.as_cuda_slice::<half::bf16>()?;
        let stream = storage.device.cuda_stream();
        let (base, _sync) = slice.device_ptr(&stream);
        let address = base + (layout.start_offset() * 2) as u64;
        Ok(address.is_multiple_of(8).then_some(address))
    }

    fn build_table(moe: &MoeWeights, cfg: &DeepseekV2Config, device: &candle_core::CudaDevice) -> Result<Option<Table>> {
        let hidden = cfg.hidden_size;
        let Some(inter) = cfg.moe_intermediate_size else { return Ok(None) };
        let experts = moe.experts.len();
        let topk = cfg.num_experts_per_tok.unwrap_or(0);
        let fits = experts > 0
            && experts <= 256
            && (1..=16).contains(&topk)
            && hidden.is_multiple_of(4)
            && inter.is_multiple_of(4)
            && (hidden + experts) * 4 <= SHARED_LIMIT
            && topk * inter * 4 <= SHARED_LIMIT
            && moe.aux_bias.is_none()
            && cfg.scoring_func.as_deref().unwrap_or("softmax") == "softmax"
            && cfg.topk_method.as_deref().unwrap_or("greedy") == "greedy";
        if !fits {
            return Ok(None);
        }
        let Some(gate) = address(Some(&moe.gate_weight), experts, hidden)? else { return Ok(None) };
        let mut addresses = Vec::with_capacity(experts * 3);
        for pick in 0..3 {
            for expert in &moe.experts {
                let (weight, rows, cols) = match pick {
                    0 => (&expert.gate_proj, inter, hidden),
                    1 => (&expert.up_proj, inter, hidden),
                    _ => (&expert.down_proj, hidden, inter),
                };
                if weight.bias.is_some() {
                    return Ok(None);
                }
                let Some(address) = address(weight.weight.as_ref(), rows, cols)? else { return Ok(None) };
                addresses.push(address);
            }
        }
        let experts = device.clone_htod(&addresses)?;
        Ok(Some(Table { gate, experts, hidden, inter }))
    }

    pub(super) fn routed_experts(x: &Tensor, moe: &MoeWeights, cfg: &DeepseekV2Config) -> Result<Option<Tensor>> {
        let Device::Cuda(device) = x.device() else { return Ok(None) };
        if x.dtype() != DType::F32 || x.elem_count() != cfg.hidden_size {
            return Ok(None);
        }
        let table = match moe.fused.table.get() {
            Some(table) => table,
            None => {
                let built = build_table(moe, cfg, device)?;
                moe.fused.table.get_or_init(|| built)
            }
        };
        let Some(table) = table.as_ref() else { return Ok(None) };
        let experts = moe.experts.len();
        let topk = cfg.num_experts_per_tok.unwrap_or(0);
        let (hidden, inter) = (table.hidden, table.inter);

        let x = x.contiguous()?;
        let (storage, layout) = x.storage_and_layout();
        let Storage::Cuda(storage) = &*storage else { return Ok(None) };
        let x_in = storage.as_cuda_slice::<f32>()?.slice(layout.start_offset()..layout.start_offset() + hidden);

        // SAFETY: every element of these buffers is written by the kernels below before it is read.
        let (mut idx, mut weight, mut h, mut out) =
            unsafe { (device.alloc::<i32>(topk)?, device.alloc::<f32>(topk)?, device.alloc::<f32>(topk * inter)?, device.alloc::<f32>(hidden)?) };
        let stream = device.cuda_stream();
        let (experts_i, hidden_i, inter_i, topk_i) = (experts as i32, hidden as i32, inter as i32, topk as i32);
        let norm_topk = i32::from(cfg.norm_topk_prob);
        let scale = cfg.routed_scaling_factor;

        let route = device.get_or_load_custom_func("moe_route", MODULE, MOE_DECODE)?;
        let mut launch = stream.launch_builder(&route);
        launch.arg(&x_in).arg(&table.gate).arg(&experts_i).arg(&hidden_i).arg(&topk_i).arg(&norm_topk).arg(&scale).arg(&mut idx).arg(&mut weight);
        let config = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (1024, 1, 1), shared_mem_bytes: ((hidden + experts) * 4) as u32 };
        // SAFETY: the arguments match `moe_route`'s parameters in order and type; `x_in` holds
        // `hidden` floats, `table.gate` addresses an `experts × hidden` bf16 weight that lives as
        // long as `moe`, `idx` and `weight` hold `topk` elements, and the shared memory fits.
        unsafe { launch.launch(config) }?;

        let gate_up = device.get_or_load_custom_func("moe_gate_up", MODULE, MOE_DECODE)?;
        let mut launch = stream.launch_builder(&gate_up);
        launch.arg(&x_in).arg(&table.experts).arg(&experts_i).arg(&idx).arg(&hidden_i).arg(&inter_i).arg(&mut h);
        let config = LaunchConfig {
            grid_dim: ((inter as u32).div_ceil(WARPS), topk as u32, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: (hidden * 4) as u32,
        };
        // SAFETY: arguments match `moe_gate_up`; `table.experts` holds `3 × experts` addresses of
        // `inter × hidden` / `hidden × inter` bf16 weights owned by `moe`, `idx` holds expert ids
        // below `experts` written by `moe_route`, and `h` holds `topk × inter` floats.
        unsafe { launch.launch(config) }?;

        let down = device.get_or_load_custom_func("moe_down", MODULE, MOE_DECODE)?;
        let mut launch = stream.launch_builder(&down);
        launch.arg(&h).arg(&table.experts).arg(&experts_i).arg(&idx).arg(&weight).arg(&hidden_i).arg(&inter_i).arg(&topk_i).arg(&mut out);
        let config = LaunchConfig {
            grid_dim: ((hidden as u32).div_ceil(WARPS), 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: (topk * inter * 4) as u32,
        };
        // SAFETY: arguments match `moe_down`; buffers as above, and `out` holds `hidden` floats.
        unsafe { launch.launch(config) }?;

        let out = CudaStorage::wrap_cuda_slice(out, device.clone());
        Ok(Some(Tensor::from_storage(Storage::Cuda(out), x.shape().clone(), BackpropOp::none(), false)))
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use crate::transformer::weights::{DenseMlpWeights, LinearWeights};
    use candle_core::{DType, Device};

    fn linear(rows: usize, cols: usize, device: &Device) -> Result<LinearWeights> {
        let weight = (Tensor::randn(0f32, 1.0, (rows, cols), device)? * (1.0 / (cols as f64).sqrt()))?.to_dtype(DType::BF16)?;
        let weight_f32 = Some(weight.to_dtype(DType::F32)?);
        Ok(LinearWeights { weight: Some(weight), weight_f32, bias: None, out_dim: rows, in_dim: cols, label: String::new() })
    }

    /// The kernels agree with the tensor path on Unlimited-SVG's real layer sizes, random weights.
    #[test]
    fn the_fused_kernels_match_the_tensor_path() -> Result<()> {
        // Built only with the `cuda` feature, which needs an NVIDIA GPU to run.
        let device = Device::new_cuda(0)?;
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/unlimited-svg-config.json");
        let cfg = crate::config::load_ocr_config(Some(&path))?.resolved_language_config()?;
        let (hidden, inter) = (cfg.hidden_size, cfg.moe_intermediate_size.unwrap_or(0));
        let routed = cfg.n_routed_experts.unwrap_or(0);
        let topk = cfg.num_experts_per_tok.unwrap_or(0);
        let mut experts = Vec::new();
        for _ in 0..routed {
            experts.push(DenseMlpWeights {
                gate_proj: linear(inter, hidden, &device)?,
                up_proj: linear(inter, hidden, &device)?,
                down_proj: linear(hidden, inter, &device)?,
            });
        }
        let moe = MoeWeights {
            gate_weight: Tensor::randn(0f32, 1.0, (routed, hidden), &device)?.to_dtype(DType::BF16)?,
            experts,
            shared_experts: None,
            aux_bias: None,
            fused: FusedMoe::default(),
        };
        for _ in 0..4 {
            let x = Tensor::randn(0f32, 1.0, (1, 1, hidden), &device)?;
            let fused = routed_experts(&x, &moe, &cfg)?.expect("the real layer sizes fit the kernels");
            let reference = crate::transformer::block::routed_experts_tensor_path(0, &x, &moe, &cfg, (routed, topk))?;
            let gap = (&fused - &reference)?.abs()?.max_all()?.to_scalar::<f32>()?;
            let scale = reference.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(gap <= scale * 1e-4 + 1e-6, "fused output is {gap} away from the tensor path (largest value {scale})");
        }
        Ok(())
    }
}
