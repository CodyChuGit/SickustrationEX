//! Our own CUDA kernels for one decode step of an attention layer.
//!
//! For one token, attention is three small matrix-vector products and a pass over the cached
//! keys and values; as tensor operations that was some forty GPU launches per layer. The kernels
//! in `kernels/attn_decode.cu` do it in four. Without the `cuda` feature, or when a layer does
//! not fit what the kernels handle, this answers `None` and the caller runs the tensor path;
//! `UNLIMITED_SVG_FUSED=0` forces that path, and `UNLIMITED_SVG_FUSED_ATTENTION=0` only here.

use crate::{
    config::DeepseekV2Config,
    transformer::{
        cache::{KvCacheChunk, KvCacheEntry},
        weights::AttentionWeights,
    },
};
use anyhow::Result;
use candle_core::Tensor;

/// The device addresses of a layer's projection weights, built the first time it runs fused.
#[derive(Clone, Default)]
pub struct FusedAttention {
    #[cfg(feature = "cuda")]
    table: std::sync::Arc<std::sync::OnceLock<Option<cuda::Table>>>,
}

impl std::fmt::Debug for FusedAttention {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("FusedAttention")
    }
}

/// `UNLIMITED_SVG_FUSED_ATTENTION=0` turns off just this kernel, to time it against the tensor path.
fn wanted() -> bool {
    static WANTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *WANTED.get_or_init(|| std::env::var_os("UNLIMITED_SVG_FUSED_ATTENTION").is_none_or(|value| value != "0"))
}

/// What one attention step needs besides its input.
pub struct Step<'a> {
    pub rope: Option<(&'a Tensor, &'a Tensor)>,
    pub past: Option<&'a KvCacheEntry>,
    pub bias: Option<&'a Tensor>,
}

/// The attention output for one token (shaped like `x`) and the new cache row, or `None` when
/// the fused kernels do not apply.
pub fn attention(x: &Tensor, weights: &AttentionWeights, cfg: &DeepseekV2Config, step: Step<'_>) -> Result<Option<(Tensor, KvCacheChunk)>> {
    if !crate::fused_moe::wanted() || !wanted() || step.bias.is_some() {
        return Ok(None);
    }
    #[cfg(feature = "cuda")]
    {
        cuda::attention(x, weights, cfg, step)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, weights, cfg, step.rope, step.past);
        Ok(None)
    }
}

#[cfg(feature = "cuda")]
#[allow(unsafe_code)]
mod cuda {
    use super::{AttentionWeights, DeepseekV2Config, KvCacheChunk, KvCacheEntry, Result, Step, Tensor};
    use crate::core::profile;
    use crate::fused_moe::cuda::{address, ptx::ATTN_DECODE};
    use candle_core::cuda_backend::cudarc::driver::{CudaSlice, LaunchConfig, PushKernelArg};
    use candle_core::{CudaStorage, DType, Device, Storage, op::BackpropOp};

    const MODULE: &str = "unlimited_svg_attn_decode";
    const THREADS: u32 = 256;
    const WARPS: u32 = THREADS / 32;
    const SHARED_LIMIT: usize = 48 * 1024;
    /// Cached positions per block of `attn_partial`; matches `CHUNK` in the kernel.
    const CHUNK: usize = 64;

    pub(super) struct Table {
        /// The q, k and v projection weights.
        qkv: CudaSlice<u64>,
        /// The output projection weight.
        o: CudaSlice<u64>,
        heads: usize,
        head_dim: usize,
        rope_dim: usize,
    }

    fn build_table(weights: &AttentionWeights, cfg: &DeepseekV2Config, device: &candle_core::CudaDevice) -> Result<Option<Table>> {
        let hidden = cfg.hidden_size;
        let heads = cfg.num_attention_heads;
        if heads == 0 || !hidden.is_multiple_of(heads) {
            return Ok(None);
        }
        let head_dim = hidden / heads;
        let rope_dim = match cfg.qk_rope_head_dim {
            Some(0) | None => head_dim,
            Some(dim) => dim,
        };
        let fits = cfg.num_key_value_heads.unwrap_or(heads) == heads
            && cfg.v_head_dim.filter(|&d| d > 0).unwrap_or(head_dim) == head_dim
            && cfg.q_lora_rank.is_none()
            && cfg.kv_lora_rank.is_none()
            && !cfg.use_mla
            && rope_dim.is_multiple_of(2)
            && rope_dim <= head_dim
            && head_dim.is_multiple_of(4)
            && hidden.is_multiple_of(4)
            && head_dim.is_multiple_of(32)
            && (CHUNK..=1024).contains(&head_dim)
            && hidden * 4 <= SHARED_LIMIT;
        if !fits {
            return Ok(None);
        }
        let width = heads * head_dim;
        let mut qkv = Vec::with_capacity(3);
        for weight in [&weights.q_proj, &weights.k_proj, &weights.v_proj] {
            if weight.bias.is_some() {
                return Ok(None);
            }
            let Some(address) = address(weight.weight.as_ref(), width, hidden)? else { return Ok(None) };
            qkv.push(address);
        }
        if weights.o_proj.bias.is_some() {
            return Ok(None);
        }
        let Some(o) = address(weights.o_proj.weight.as_ref(), hidden, width)? else { return Ok(None) };
        Ok(Some(Table { qkv: device.clone_htod(&qkv)?, o: device.clone_htod(&[o])?, heads, head_dim, rope_dim }))
    }

    /// The f32 slice behind a tensor and the offset of its first element, if it is a CUDA f32
    /// tensor whose elements are laid out contiguously from there.
    fn f32_offset(tensor: &Tensor) -> Option<usize> {
        let layout = tensor.layout();
        (tensor.dtype() == DType::F32 && layout.is_contiguous()).then(|| layout.start_offset())
    }

    pub(super) fn attention(
        x: &Tensor,
        weights: &AttentionWeights,
        cfg: &DeepseekV2Config,
        step: Step<'_>,
    ) -> Result<Option<(Tensor, KvCacheChunk)>> {
        let Device::Cuda(device) = x.device() else { return Ok(None) };
        let hidden = cfg.hidden_size;
        if x.dtype() != DType::F32 || x.elem_count() != hidden {
            return Ok(None);
        }
        let Some((cos, sin)) = step.rope else { return Ok(None) };
        let table = match weights.fused.table.get() {
            Some(table) => table,
            None => {
                let built = build_table(weights, cfg, device)?;
                weights.fused.table.get_or_init(|| built)
            }
        };
        let Some(table) = table.as_ref() else { return Ok(None) };
        let (heads, head_dim, rope_dim) = (table.heads, table.head_dim, table.rope_dim);
        let width = heads * head_dim;
        if cos.elem_count() != rope_dim || sin.elem_count() != rope_dim {
            return Ok(None);
        }
        let past = step.past.map_or(0, KvCacheEntry::seq_len);
        let (cache_k, cache_v) = match step.past {
            Some(entry) => {
                let (k, v) = entry.buffers();
                (Some(k), Some(v))
            }
            None => (None, None),
        };
        let mut capacity = 0;
        for buffer in [cache_k, cache_v].into_iter().flatten() {
            let dims = buffer.dims();
            if f32_offset(buffer) != Some(0) || dims.len() != 4 || dims[0] != 1 || dims[1] != heads || dims[3] != head_dim {
                return Ok(None);
            }
            capacity = dims[2];
        }
        if past >= i32::MAX as usize / 2 {
            return Ok(None);
        }

        let x = x.contiguous()?;
        let cos = cos.contiguous()?;
        let sin = sin.contiguous()?;
        let (Some(x_at), Some(cos_at), Some(sin_at)) = (f32_offset(&x), f32_offset(&cos), f32_offset(&sin)) else { return Ok(None) };
        let (x_storage, _) = x.storage_and_layout();
        let (cos_storage, _) = cos.storage_and_layout();
        let (sin_storage, _) = sin.storage_and_layout();
        let (Storage::Cuda(x_storage), Storage::Cuda(cos_storage), Storage::Cuda(sin_storage)) = (&*x_storage, &*cos_storage, &*sin_storage) else {
            return Ok(None);
        };
        let x_in = x_storage.as_cuda_slice::<f32>()?.slice(x_at..x_at + hidden);
        let cos_in = cos_storage.as_cuda_slice::<f32>()?.slice(cos_at..cos_at + rope_dim);
        let sin_in = sin_storage.as_cuda_slice::<f32>()?.slice(sin_at..sin_at + rope_dim);
        // Without a cache there is nothing to read; any f32 slice stands in for it.
        let cache_guards = (cache_k.map(|k| k.storage_and_layout()), cache_v.map(|v| v.storage_and_layout()));
        let cache_slices = match &cache_guards {
            (Some((k, _)), Some((v, _))) => match (&**k, &**v) {
                (Storage::Cuda(k), Storage::Cuda(v)) => Some((k.as_cuda_slice::<f32>()?, v.as_cuda_slice::<f32>()?)),
                _ => return Ok(None),
            },
            _ => None,
        };

        let stream = device.cuda_stream();
        let chunks = (past + 1).div_ceil(CHUNK);
        let chunks_i = chunks as i32;
        // SAFETY: every element of these buffers is written by the kernels below before it is read.
        let (mut qkv, mut partial, mut k_out, mut v_out, mut mixed, mut out) = unsafe {
            (
                device.alloc::<f32>(3 * width)?,
                device.alloc::<f32>(heads * chunks * (head_dim + 2))?,
                device.alloc::<f32>(width)?,
                device.alloc::<f32>(width)?,
                device.alloc::<f32>(width)?,
                device.alloc::<f32>(hidden)?,
            )
        };
        let (hidden_i, width_i, heads_i, rope_dim_i) = (hidden as i32, width as i32, heads as i32, rope_dim as i32);
        let (three, one, past_i, capacity_i) = (3i32, 1i32, past as i32, capacity as i32);
        let inv_scale = (1.0 / (head_dim as f64).sqrt()) as f32;

        let gemv = device.get_or_load_custom_func("gemv_bf16", MODULE, ATTN_DECODE)?;
        let mut launch = stream.launch_builder(&gemv);
        launch.arg(&x_in).arg(&hidden_i).arg(&table.qkv).arg(&width_i).arg(&three).arg(&mut qkv);
        let config = LaunchConfig {
            grid_dim: (((3 * width) as u32).div_ceil(WARPS), 1, 1),
            block_dim: (THREADS, 1, 1),
            shared_mem_bytes: (hidden * 4) as u32,
        };
        profile::kernel("kernel.attn_qkv", x.device(), || {
            // SAFETY: arguments match `gemv_bf16`; `x_in` holds `hidden` floats, `table.qkv` holds
            // three addresses of `width × hidden` bf16 weights owned by `weights`, `qkv` holds
            // `3 × width` floats, and the shared memory fits.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;

        let partial_fn = device.get_or_load_custom_func("attn_partial", MODULE, ATTN_DECODE)?;
        let mut launch = stream.launch_builder(&partial_fn);
        launch.arg(&qkv).arg(&cos_in).arg(&sin_in).arg(&rope_dim_i);
        match cache_slices {
            Some((k, v)) => launch.arg(k).arg(v),
            None => launch.arg(&qkv).arg(&qkv),
        };
        launch.arg(&past_i).arg(&capacity_i).arg(&heads_i).arg(&inv_scale).arg(&mut partial).arg(&mut k_out).arg(&mut v_out);
        let config = LaunchConfig {
            grid_dim: (heads as u32, chunks as u32, 1),
            block_dim: (head_dim as u32, 1, 1),
            shared_mem_bytes: ((2 * head_dim + CHUNK) * 4) as u32,
        };
        profile::kernel("kernel.attn_partial", x.device(), || {
            // SAFETY: arguments match `attn_partial`; the cache buffers are `heads × capacity ×
            // head_dim` f32 with `past` rows written (with no cache `past` is 0 and they are never
            // read), `cos_in`/`sin_in` hold `rope_dim` floats, `partial` holds `heads × chunks ×
            // (head_dim + 2)` floats, `k_out`/`v_out` hold `width`, and the shared memory fits.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;

        let combine = device.get_or_load_custom_func("attn_combine", MODULE, ATTN_DECODE)?;
        let mut launch = stream.launch_builder(&combine);
        launch.arg(&partial).arg(&chunks_i).arg(&mut mixed);
        let config = LaunchConfig { grid_dim: (heads as u32, 1, 1), block_dim: (head_dim as u32, 1, 1), shared_mem_bytes: 0 };
        profile::kernel("kernel.attn_combine", x.device(), || {
            // SAFETY: arguments match `attn_combine`; `partial` was filled for every chunk of every
            // head above, and `mixed` holds `width` floats.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;

        let mut launch = stream.launch_builder(&gemv);
        launch.arg(&mixed).arg(&width_i).arg(&table.o).arg(&hidden_i).arg(&one).arg(&mut out);
        let config =
            LaunchConfig { grid_dim: ((hidden as u32).div_ceil(WARPS), 1, 1), block_dim: (THREADS, 1, 1), shared_mem_bytes: (width * 4) as u32 };
        profile::kernel("kernel.attn_o", x.device(), || {
            // SAFETY: arguments match `gemv_bf16`; `mixed` holds `width` floats, `table.o` holds the
            // address of the `hidden × width` bf16 output weight, and `out` holds `hidden` floats.
            unsafe { launch.launch(config) }?;
            Ok(())
        })?;
        drop(cache_guards);

        let wrap = |slice: CudaSlice<f32>, shape: &[usize]| {
            Tensor::from_storage(Storage::Cuda(CudaStorage::wrap_cuda_slice(slice, device.clone())), shape, BackpropOp::none(), false)
        };
        let out = wrap(out, x.dims());
        let key_t = wrap(k_out, &[1, heads, 1, head_dim]).transpose(2, 3)?;
        let value = wrap(v_out, &[1, heads, 1, head_dim]);
        Ok(Some((out, KvCacheChunk::new(key_t, value)?)))
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use crate::transformer::{block::AttentionForwardOptions, rope::RopeCache, weights::LinearWeights};
    use candle_core::{DType, Device};

    fn linear(rows: usize, cols: usize, device: &Device) -> Result<LinearWeights> {
        let weight = (Tensor::randn(0f32, 1.0, (rows, cols), device)? * (1.0 / (cols as f64).sqrt()))?.to_dtype(DType::BF16)?;
        Ok(LinearWeights { weight: Some(weight), bias: None, out_dim: rows, in_dim: cols, label: String::new() })
    }

    /// The kernels agree with the tensor path at the model's real sizes, after a cache that has
    /// grown past its first buffer, and they hand back the same new cache row.
    #[test]
    fn the_fused_attention_matches_the_tensor_path() -> Result<()> {
        // Built only with the `cuda` feature, which needs an NVIDIA GPU to run.
        let device = Device::new_cuda(0)?;
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/unlimited-svg-config.json");
        let cfg = crate::config::load_ocr_config(Some(&path))?.resolved_language_config()?;
        let (hidden, heads) = (cfg.hidden_size, cfg.num_attention_heads);
        let head_dim = hidden / heads;
        let weights = AttentionWeights {
            q_proj: linear(hidden, hidden, &device)?,
            k_proj: linear(hidden, hidden, &device)?,
            v_proj: linear(hidden, hidden, &device)?,
            o_proj: linear(hidden, hidden, &device)?,
            fused: FusedAttention::default(),
        };
        let past = 300;
        let mut entry = KvCacheEntry::from_chunk(KvCacheChunk::new(
            Tensor::zeros((1, heads, head_dim, 0), DType::F32, &device)?,
            Tensor::zeros((1, heads, 0, head_dim), DType::F32, &device)?,
        )?)?;
        for _ in 0..past {
            let key_t = Tensor::randn(0f32, 1.0, (1, heads, head_dim, 1), &device)?;
            let value = Tensor::randn(0f32, 1.0, (1, heads, 1, head_dim), &device)?;
            entry.append(&KvCacheChunk::new(key_t, value)?)?;
        }
        let mut rope = RopeCache::new(&device, DType::BF16, head_dim)?;
        rope.ensure_len(&cfg, past + 1)?;
        let (cos, sin) = rope.select_range(1, past, 1)?;
        let x = Tensor::randn(0f32, 1.0, (1, 1, hidden), &device)?;

        let step = Step { rope: Some((&cos, &sin)), past: Some(&entry), bias: None };
        let (fused, chunk) = attention(&x, &weights, &cfg, step)?.expect("the real layer sizes fit the kernels");
        let options = AttentionForwardOptions { additive_attn_bias: None, rope: Some((&cos, &sin)), past_key_value: Some(&entry), use_cache: true };
        let (reference, reference_chunk) = crate::transformer::block::attention_forward_tensors(&x, &weights, &cfg, options)?;
        let reference_chunk = reference_chunk.expect("a cache row");

        let close = |a: &Tensor, b: &Tensor| -> Result<bool> {
            let gap = (a.to_dtype(DType::F32)? - b.to_dtype(DType::F32)?)?.abs()?.max_all()?.to_scalar::<f32>()?;
            let scale = b.to_dtype(DType::F32)?.abs()?.max_all()?.to_scalar::<f32>()?;
            Ok(gap <= scale * 1e-4 + 1e-6)
        };
        assert!(close(&fused, &reference)?, "attention output drifted from the tensor path");
        assert!(close(&chunk.key_t, &reference_chunk.key_t)?, "new key drifted");
        assert!(close(&chunk.value, &reference_chunk.value)?, "new value drifted");
        Ok(())
    }
}
