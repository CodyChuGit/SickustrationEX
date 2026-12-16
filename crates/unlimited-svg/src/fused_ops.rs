//! Our own CUDA kernels for the small steps of decoding around the layers: RMSNorm with its
//! residual add, the vocabulary projection and the greedy pick of the next token; and for the
//! SAM image encoder's attention softmax (`kernels/sam_softmax.cu`).
//!
//! Each RMSNorm was a weight cast and six tensor launches, three times a layer, which made the
//! norms the largest stage of a token once attention and the experts ran fused. The greedy pick
//! copied every logit to the CPU to find the largest. The kernels in `kernels/ops_decode.cu` do
//! a norm and its residual add in one launch and pick the token on the GPU.
//!
//! Without the `cuda` feature, or for inputs the kernels do not handle, these answer `None` and
//! the caller runs the tensor path. `UNLIMITED_SVG_FUSED=0` forces the tensor path.

use anyhow::Result;
use candle_core::Tensor;

/// `x + delta` (or `x` without `delta`) and its RMSNorm scaled by `weight`, for f32 `x` on the
/// GPU and a bf16 `weight`; `None` when the kernel does not apply.
pub fn rms_norm(x: &Tensor, delta: Option<&Tensor>, weight: &Tensor, eps: f32) -> Result<Option<(Tensor, Tensor)>> {
    if !crate::fused_moe::wanted() {
        return Ok(None);
    }
    #[cfg(feature = "cuda")]
    {
        cuda::rms_norm(x, delta, weight, eps)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, delta, weight, eps);
        Ok(None)
    }
}

/// `x · weightᵀ` for one f32 row `x` on the GPU and a bf16 `weight`, shaped `(1, rows)`; `None`
/// when the kernel does not apply.
pub fn linear_row(x: &Tensor, weight: &Tensor) -> Result<Option<Tensor>> {
    if !crate::fused_moe::wanted() {
        return Ok(None);
    }
    #[cfg(feature = "cuda")]
    {
        cuda::linear_row(x, weight)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (x, weight);
        Ok(None)
    }
}

/// The index of the largest finite logit, the first on a tie, for f32 logits on the GPU.
/// `Some(None)` when no logit is finite; `None` when the kernel does not apply.
pub fn greedy(logits: &Tensor) -> Result<Option<Option<usize>>> {
    if !crate::fused_moe::wanted() {
        return Ok(None);
    }
    #[cfg(feature = "cuda")]
    {
        cuda::greedy(logits)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = logits;
        Ok(None)
    }
}

/// Whether to keep every result bit for bit as the tensor path gives it: `UNLIMITED_SVG_EXACT=1`
/// turns off the kernels that round differently (the one-pass SAM attention), at some cost in
/// speed.
pub fn exact() -> bool {
    static EXACT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *EXACT.get_or_init(|| std::env::var_os("UNLIMITED_SVG_EXACT").is_some_and(|value| value != "0"))
}

/// The SAM encoder's whole attention in one pass, `softmax(q · kᵀ × scale + bias) · v`, for f32
/// `q`, `k`, `v` (heads, seq, 64) on the GPU, with the relative-position halves of
/// [`sam_bias_softmax`]. The products run in TF32, so the result is close to but not the same bits
/// as the tensor path; `None` when the kernel does not apply or [`exact`] is set.
pub fn sam_flash_attention(q: &Tensor, k: &Tensor, v: &Tensor, bias: Option<(&Tensor, &Tensor)>, scale: f32) -> Result<Option<Tensor>> {
    if !crate::fused_moe::wanted() || exact() {
        return Ok(None);
    }
    #[cfg(feature = "cuda")]
    {
        cuda::sam_flash_attention(q, k, v, bias, scale)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (q, k, v, bias, scale);
        Ok(None)
    }
}

/// The SAM encoder's attention probabilities: `softmax(scores × scale + bias)` over the last
/// dimension of f32 `scores` (heads, rows, keys) on the GPU, where `bias` gives the relative
/// position halves (heads, rows, kh) and (heads, rows, kw) with keys = kh × kw. Bit for bit what
/// the tensor path gives; `None` when the kernel does not apply.
pub fn sam_bias_softmax(scores: &Tensor, bias: Option<(&Tensor, &Tensor)>, scale: f32) -> Result<Option<Tensor>> {
    if !crate::fused_moe::wanted() {
        return Ok(None);
    }
    #[cfg(feature = "cuda")]
    {
        cuda::sam_bias_softmax(scores, bias, scale)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (scores, bias, scale);
        Ok(None)
    }
}

#[cfg(feature = "cuda")]
#[allow(unsafe_code)]
mod cuda {
    use super::{Result, Tensor};
    use crate::core::profile;
    use crate::fused_moe::cuda::{
        address,
        ptx::{OPS_DECODE, SAM_FLASH, SAM_SOFTMAX},
    };
    use candle_core::cuda_backend::cudarc::driver::{CudaSlice, CudaView, LaunchConfig, PushKernelArg, sys::CUfunction_attribute_enum};
    use candle_core::{CudaDevice, CudaStorage, DType, Device, Shape, Storage, op::BackpropOp};

    const MODULE: &str = "unlimited_svg_ops_decode";
    const THREADS: u32 = 256;
    const WARPS: u32 = THREADS / 32;
    const SHARED_LIMIT: usize = 48 * 1024;
    /// Threads of each argmax block; matches `ARGMAX_THREADS` in the kernel.
    const PICK_THREADS: u32 = 256;
    /// Logits each first-pass argmax block looks at.
    const PICK_PER_BLOCK: usize = 4096;

    /// The f32 elements of a contiguous CUDA tensor, run through `work` with its device.
    fn with_f32<T>(x: &Tensor, work: impl FnOnce(&CudaDevice, CudaView<'_, f32>) -> Result<Option<T>>) -> Result<Option<T>> {
        if x.dtype() != DType::F32 {
            return Ok(None);
        }
        let (storage, layout) = x.storage_and_layout();
        let Storage::Cuda(storage) = &*storage else { return Ok(None) };
        if !layout.is_contiguous() {
            return Ok(None);
        }
        let start = layout.start_offset();
        let view = storage.as_cuda_slice::<f32>()?.slice(start..start + x.elem_count());
        work(&storage.device, view)
    }

    fn wrap(out: CudaSlice<f32>, device: &CudaDevice, shape: impl Into<Shape>) -> Tensor {
        let out = CudaStorage::wrap_cuda_slice(out, device.clone());
        Tensor::from_storage(Storage::Cuda(out), shape, BackpropOp::none(), false)
    }

    pub(super) fn rms_norm(x: &Tensor, delta: Option<&Tensor>, weight: &Tensor, eps: f32) -> Result<Option<(Tensor, Tensor)>> {
        if !matches!(x.device(), Device::Cuda(_)) {
            return Ok(None);
        }
        let n = x.dims().last().copied().unwrap_or(0);
        if n == 0 || weight.dims() != [n] || delta.is_some_and(|delta| delta.shape() != x.shape()) {
            return Ok(None);
        }
        let Some(w) = address(Some(&weight.reshape((1, n))?), 1, n)? else { return Ok(None) };
        let x = x.contiguous()?;
        let delta = delta.map(Tensor::contiguous).transpose()?;
        let rows = x.elem_count() / n;
        let (n_i, eps) = (n as i32, eps);
        // The tensor path scales the sum of squares by 1/n in f64, applied as an f32.
        let inv_n = (1.0 / n as f64) as f32;
        let config = LaunchConfig { grid_dim: (rows as u32, 1, 1), block_dim: (THREADS, 1, 1), shared_mem_bytes: 0 };
        with_f32(&x, |device, x_in| {
            let stream = device.cuda_stream();
            // SAFETY: every element is written by the kernel below before it is read.
            let mut norm = unsafe { device.alloc::<f32>(rows * n)? };
            let sum = match &delta {
                None => {
                    let func = device.get_or_load_custom_func("rms_norm_f32", MODULE, OPS_DECODE)?;
                    let mut launch = stream.launch_builder(&func);
                    launch.arg(&x_in).arg(&w).arg(&n_i).arg(&inv_n).arg(&eps).arg(&mut norm);
                    profile::kernel("kernel.norm", &Device::Cuda(device.clone()), || {
                        // SAFETY: the arguments match `rms_norm_f32`; `x_in` and `norm` hold
                        // `rows × n` floats, one block per row, and `w` addresses `n` bf16 values
                        // owned by `weight`.
                        unsafe { launch.launch(config) }?;
                        Ok(())
                    })?;
                    None
                }
                Some(delta) => {
                    let found = with_f32(delta, |_, delta_in| {
                        // SAFETY: every element is written by the kernel below before it is read.
                        let mut sum = unsafe { device.alloc::<f32>(rows * n)? };
                        let func = device.get_or_load_custom_func("add_rms_norm_f32", MODULE, OPS_DECODE)?;
                        let mut launch = stream.launch_builder(&func);
                        launch.arg(&x_in).arg(&delta_in).arg(&w).arg(&n_i).arg(&inv_n).arg(&eps).arg(&mut sum).arg(&mut norm);
                        profile::kernel("kernel.add_norm", &Device::Cuda(device.clone()), || {
                            // SAFETY: the arguments match `add_rms_norm_f32`; `x_in`, `delta_in`,
                            // `sum` and `norm` hold `rows × n` floats, one block per row, and `w`
                            // addresses `n` bf16 values owned by `weight`.
                            unsafe { launch.launch(config) }?;
                            Ok(())
                        })?;
                        Ok(Some(sum))
                    })?;
                    let Some(sum) = found else { return Ok(None) };
                    Some(sum)
                }
            };
            let norm = wrap(norm, device, x.shape().clone());
            let sum = match sum {
                Some(sum) => wrap(sum, device, x.shape().clone()),
                None => x.clone(),
            };
            Ok(Some((sum, norm)))
        })
    }

    pub(super) fn linear_row(x: &Tensor, weight: &Tensor) -> Result<Option<Tensor>> {
        let Device::Cuda(_) = x.device() else { return Ok(None) };
        let (rows, in_dim) = weight.dims2()?;
        if x.elem_count() != in_dim || !in_dim.is_multiple_of(4) || in_dim * 4 > SHARED_LIMIT {
            return Ok(None);
        }
        let Some(w) = address(Some(weight), rows, in_dim)? else { return Ok(None) };
        let x = x.contiguous()?;
        let (in_i, rows_i) = (in_dim as i32, rows as i32);
        with_f32(&x, |device, x_in| {
            // SAFETY: every element is written by the kernel below before it is read.
            let mut out = unsafe { device.alloc::<f32>(rows)? };
            let func = device.get_or_load_custom_func("gemv_rows_bf16", MODULE, OPS_DECODE)?;
            let stream = device.cuda_stream();
            let mut launch = stream.launch_builder(&func);
            launch.arg(&x_in).arg(&in_i).arg(&w).arg(&rows_i).arg(&mut out);
            let config =
                LaunchConfig { grid_dim: ((rows as u32).div_ceil(WARPS), 1, 1), block_dim: (THREADS, 1, 1), shared_mem_bytes: (in_dim * 4) as u32 };
            profile::kernel("kernel.gemv_row", &Device::Cuda(device.clone()), || {
                // SAFETY: the arguments match `gemv_rows_bf16`; `x_in` holds `in_dim` floats, `w`
                // addresses a `rows × in_dim` bf16 weight owned by `weight` (8-byte aligned, `in_dim`
                // a multiple of 4, as `row_dot` needs), `out` holds `rows` floats and the shared
                // memory fits.
                unsafe { launch.launch(config) }?;
                Ok(())
            })?;
            Ok(Some(wrap(out, device, (1, rows))))
        })
    }

    /// Values the kernel keeps per thread; matches `MAX_PER_THREAD` in `sam_softmax.cu`.
    const SOFTMAX_PER_THREAD: usize = 16;

    pub(super) fn sam_bias_softmax(scores: &Tensor, bias: Option<(&Tensor, &Tensor)>, scale: f32) -> Result<Option<Tensor>> {
        let Device::Cuda(_) = scores.device() else { return Ok(None) };
        let (heads, rows, keys) = scores.dims3()?;
        // Candle's sum runs on the smallest power of two at least min(1024, keys) threads.
        let threads = keys.min(1024).next_power_of_two();
        if keys == 0 || keys > threads * SOFTMAX_PER_THREAD {
            return Ok(None);
        }
        let (rh, rw, kh, kw) = match bias {
            Some((rh, rw)) => {
                let (bh, br, kh) = rh.dims3()?;
                let (wh, wr, kw) = rw.dims3()?;
                if (bh, br, wh, wr) != (heads, rows, heads, rows) || kh * kw != keys || rh.dtype() != rw.dtype() {
                    return Ok(None);
                }
                (Some(rh.contiguous()?), Some(rw.contiguous()?), kh, kw)
            }
            None => (None, None, 1, keys),
        };
        let scores = scores.contiguous()?;
        let total_rows = heads * rows;
        let (keys_i, kh_i, kw_i, has_bias) = (keys as i32, kh as i32, kw as i32, i32::from(rh.is_some()));
        let config = LaunchConfig { grid_dim: (total_rows as u32, 1, 1), block_dim: (threads as u32, 1, 1), shared_mem_bytes: 0 };
        with_f32(&scores, |device, scores_in| {
            // Without a bias the kernel never reads `rh` or `rw`; the scores stand in for them.
            let rh = rh.as_ref().unwrap_or(&scores);
            let rw = rw.as_ref().unwrap_or(&scores);
            let found = with_f32(rh, |_, rh_in| {
                with_f32(rw, |_, rw_in| {
                    // SAFETY: every element is written by the kernel below before it is read.
                    let mut out = unsafe { device.alloc::<f32>(total_rows * keys)? };
                    let func = device.get_or_load_custom_func("sam_bias_softmax", "unlimited_svg_sam_softmax", SAM_SOFTMAX)?;
                    let stream = device.cuda_stream();
                    let mut launch = stream.launch_builder(&func);
                    launch.arg(&scores_in).arg(&rh_in).arg(&rw_in).arg(&keys_i).arg(&kh_i).arg(&kw_i).arg(&scale).arg(&has_bias).arg(&mut out);
                    profile::kernel("kernel.sam_softmax", &Device::Cuda(device.clone()), || {
                        // SAFETY: the arguments match `sam_bias_softmax`; `scores_in` and `out` hold
                        // `total_rows × keys` floats, one block per row; with a bias, `rh_in` holds
                        // `total_rows × kh` and `rw_in` `total_rows × kw` floats; each thread keeps at
                        // most 16 values, as checked above, and the block fits its 1024 shared floats.
                        unsafe { launch.launch(config) }?;
                        Ok(())
                    })?;
                    Ok(Some(out))
                })
            })?;
            Ok(found.map(|out| wrap(out, device, (heads, rows, keys))))
        })
    }

    /// Head size the one-pass attention kernel is built for, its query rows and threads per block
    /// and its dynamic shared memory: two padded 64-key tiles and the block's padded query rows
    /// (`SHARED_FLOATS` in the kernel).
    const FLASH_HEAD_DIM: usize = 64;
    const FLASH_QUERY_ROWS: usize = 128;
    const FLASH_THREADS: u32 = 256;
    const FLASH_SHARED_BYTES: u32 = ((2 * 64 + 128) * 68 * 4) as u32;

    pub(super) fn sam_flash_attention(q: &Tensor, k: &Tensor, v: &Tensor, bias: Option<(&Tensor, &Tensor)>, scale: f32) -> Result<Option<Tensor>> {
        let Device::Cuda(_) = q.device() else { return Ok(None) };
        let (heads, seq, dim) = q.dims3()?;
        if dim != FLASH_HEAD_DIM || seq == 0 || k.dims() != q.dims() || v.dims() != q.dims() {
            return Ok(None);
        }
        let (rh, rw, kh, kw) = match bias {
            Some((rh, rw)) => {
                let (bh, br, kh) = rh.dims3()?;
                let (wh, wr, kw) = rw.dims3()?;
                if (bh, br, wh, wr) != (heads, seq, heads, seq) || kh * kw != seq {
                    return Ok(None);
                }
                (Some(rh.contiguous()?), Some(rw.contiguous()?), kh, kw)
            }
            None => (None, None, 1, seq),
        };
        let (q, k, v) = (q.contiguous()?, k.contiguous()?, v.contiguous()?);
        let (seq_i, kh_i, kw_i, has_bias) = (seq as i32, kh as i32, kw as i32, i32::from(rh.is_some()));
        let config = LaunchConfig {
            grid_dim: (seq.div_ceil(FLASH_QUERY_ROWS) as u32, heads as u32, 1),
            block_dim: (FLASH_THREADS, 1, 1),
            shared_mem_bytes: FLASH_SHARED_BYTES,
        };
        with_f32(&q, |device, q_in| {
            // Without a bias the kernel never reads `rh` or `rw`; the queries stand in for them.
            let rh = rh.as_ref().unwrap_or(&q);
            let rw = rw.as_ref().unwrap_or(&q);
            let found = with_f32(&k, |_, k_in| {
                with_f32(&v, |_, v_in| {
                    with_f32(rh, |_, rh_in| {
                        with_f32(rw, |_, rw_in| {
                            // SAFETY: every element is written by the kernel below before it is read.
                            let mut out = unsafe { device.alloc::<f32>(heads * seq * dim)? };
                            let func = device.get_or_load_custom_func("sam_flash_attention", "unlimited_svg_sam_flash", SAM_FLASH)?;
                            // More than the default 48 KB of shared memory has to be asked for.
                            func.set_attribute(
                                CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                FLASH_SHARED_BYTES as i32,
                            )?;
                            let stream = device.cuda_stream();
                            let mut launch = stream.launch_builder(&func);
                            launch
                                .arg(&q_in)
                                .arg(&k_in)
                                .arg(&v_in)
                                .arg(&rh_in)
                                .arg(&rw_in)
                                .arg(&seq_i)
                                .arg(&kh_i)
                                .arg(&kw_i)
                                .arg(&scale)
                                .arg(&has_bias)
                                .arg(&mut out);
                            profile::kernel("kernel.sam_flash", &Device::Cuda(device.clone()), || {
                                // SAFETY: the arguments match `sam_flash_attention`; `q_in`, `k_in`,
                                // `v_in` and `out` hold `heads × seq × 64` floats, the block has the
                                // threads and shared memory the kernel is built for, the grid covers
                                // every query row once and the kernel skips rows and keys past
                                // `seq`; with a bias, `rh_in` holds `heads × seq × kh` and `rw_in`
                                // `heads × seq × kw` floats with kh × kw = seq.
                                unsafe { launch.launch(config) }?;
                                Ok(())
                            })?;
                            Ok(Some(out))
                        })
                    })
                })
            })?;
            Ok(found.map(|out| wrap(out, device, (heads, seq, dim))))
        })
    }

    pub(super) fn greedy(logits: &Tensor) -> Result<Option<Option<usize>>> {
        let Device::Cuda(_) = logits.device() else { return Ok(None) };
        let n = logits.elem_count();
        let Ok(n_i) = i32::try_from(n) else { return Ok(None) };
        let blocks = n.div_ceil(PICK_PER_BLOCK).max(1);
        let (per_block_i, blocks_i) = (PICK_PER_BLOCK as i32, blocks as i32);
        let logits = logits.contiguous()?;
        with_f32(&logits, |device, values| {
            // SAFETY: every element is written by the kernels below before it is read.
            let (mut block_value, mut block_index, mut out) =
                unsafe { (device.alloc::<f32>(blocks)?, device.alloc::<i32>(blocks)?, device.alloc::<i32>(1)?) };
            let stream = device.cuda_stream();
            let candle_device = Device::Cuda(device.clone());

            let func = device.get_or_load_custom_func("argmax_blocks", MODULE, OPS_DECODE)?;
            let mut launch = stream.launch_builder(&func);
            launch.arg(&values).arg(&n_i).arg(&per_block_i).arg(&mut block_value).arg(&mut block_index);
            let config = LaunchConfig { grid_dim: (blocks as u32, 1, 1), block_dim: (PICK_THREADS, 1, 1), shared_mem_bytes: 0 };
            profile::kernel("kernel.argmax", &candle_device, || {
                // SAFETY: the arguments match `argmax_blocks`; `values` holds `n` floats, each of
                // the `blocks` blocks reads its own `PICK_PER_BLOCK` of them and writes its slot of
                // `block_value` and `block_index`, and each block has the threads its shared
                // arrays are sized for.
                unsafe { launch.launch(config) }?;
                Ok(())
            })?;

            let func = device.get_or_load_custom_func("argmax_final", MODULE, OPS_DECODE)?;
            let mut launch = stream.launch_builder(&func);
            launch.arg(&block_value).arg(&block_index).arg(&blocks_i).arg(&mut out);
            let config = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (PICK_THREADS, 1, 1), shared_mem_bytes: 0 };
            profile::kernel("kernel.argmax", &candle_device, || {
                // SAFETY: the arguments match `argmax_final`; `block_value` and `block_index` hold
                // `blocks` entries written above, `out` one int, and the block has the threads its
                // shared arrays are sized for.
                unsafe { launch.launch(config) }?;
                Ok(())
            })?;
            let picked = stream.clone_dtoh(&out)?;
            Ok(Some(picked.first().and_then(|&index| usize::try_from(index).ok())))
        })
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use candle_core::{DType, Device, IndexOp};
    use candle_nn::ops::rms_norm_slow;

    fn gap(a: &Tensor, b: &Tensor) -> Result<f32> {
        Ok((a - b)?.abs()?.max_all()?.to_scalar::<f32>()?)
    }

    /// The norm, with and without its residual add, agrees with the tensor path.
    #[test]
    fn the_fused_norm_matches_the_tensor_path() -> Result<()> {
        // Built only with the `cuda` feature, which needs an NVIDIA GPU to run.
        let device = Device::new_cuda(0)?;
        let x = Tensor::randn(0f32, 1.0, (1, 3, 1280), &device)?;
        let delta = Tensor::randn(0f32, 1.0, (1, 3, 1280), &device)?;
        let weight = Tensor::randn(0f32, 1.0, 1280, &device)?.to_dtype(DType::BF16)?;
        let weight_f32 = weight.to_dtype(DType::F32)?;

        let (_, norm) = rms_norm(&x, None, &weight, 1e-6)?.expect("f32 rows on the GPU fit the kernel");
        assert!(gap(&norm, &rms_norm_slow(&x, &weight_f32, 1e-6)?)? < 1e-4);

        let (sum, norm) = rms_norm(&x, Some(&delta), &weight, 1e-6)?.expect("f32 rows on the GPU fit the kernel");
        let reference = (&x + &delta)?;
        assert!(gap(&sum, &reference)? == 0.0, "the residual add is exact");
        assert!(gap(&norm, &rms_norm_slow(&reference, &weight_f32, 1e-6)?)? < 1e-4);
        Ok(())
    }

    /// The vocabulary projection agrees with an f32 matmul and the pick finds the largest logit.
    #[test]
    fn the_head_and_the_pick_match_the_tensor_path() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let x = Tensor::randn(0f32, 1.0, (1, 1280), &device)?;
        let weight = (Tensor::randn(0f32, 1.0, (5000, 1280), &device)? * (1.0 / 1280f64.sqrt()))?.to_dtype(DType::BF16)?;
        let logits = linear_row(&x, &weight)?.expect("an f32 row on the GPU fits the kernel");
        let reference = x.matmul(&weight.to_dtype(DType::F32)?.t()?)?;
        let scale = reference.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(gap(&logits, &reference)? <= scale * 1e-4);

        let row = logits.i(0)?;
        let best = row.argmax(0)?.to_scalar::<u32>()? as usize;
        assert_eq!(greedy(&row)?, Some(Some(best)));

        // A tie goes to the first index, and non-finite values are passed over.
        let tied = Tensor::new(&[f32::NAN, 1.0, 3.0, f32::INFINITY, 3.0, -2.0], &device)?;
        assert_eq!(greedy(&tied)?, Some(Some(2)));
        let none = Tensor::new(&[f32::NAN, f32::NEG_INFINITY], &device)?;
        assert_eq!(greedy(&none)?, Some(None));
        Ok(())
    }

    /// The SAM softmax gives exactly the tensor path's bits, on a window and on a global grid.
    #[test]
    fn the_sam_softmax_matches_the_tensor_path_bit_for_bit() -> Result<()> {
        let device = Device::new_cuda(0)?;
        for (heads, rows, kh, kw) in [(3, 196, 14, 14), (2, 5, 128, 128)] {
            let keys = kh * kw;
            let raw = (Tensor::randn(0f32, 1.0, (heads, rows, keys), &device)? * 8.0)?;
            let rh = Tensor::randn(0f32, 1.0, (heads, rows, kh), &device)?;
            let rw = Tensor::randn(0f32, 1.0, (heads, rows, kw), &device)?;
            let fused = sam_bias_softmax(&raw, Some((&rh, &rw)), 0.125)?.expect("these grids fit the kernel");
            let bias = rh.unsqueeze(3)?.broadcast_add(&rw.unsqueeze(2)?)?.reshape((heads, rows, keys))?;
            let reference = candle_nn::ops::softmax(&raw.affine(0.125, 0.0)?.add(&bias)?, candle_core::D::Minus1)?;
            assert_eq!(fused.flatten_all()?.to_vec1::<f32>()?, reference.flatten_all()?.to_vec1::<f32>()?);
        }
        Ok(())
    }

    /// The one-pass SAM attention lands within TF32 rounding of the tensor path, part tiles too.
    #[test]
    fn the_one_pass_sam_attention_stays_close_to_the_tensor_path() -> Result<()> {
        let device = Device::new_cuda(0)?;
        // Windowed, a grid that leaves part of a tile, and a global-sized grid.
        for (heads, kh, kw, with_bias) in [(3, 14, 14, true), (2, 15, 20, false), (1, 64, 64, true)] {
            let seq = kh * kw;
            let q = Tensor::randn(0f32, 1.0, (heads, seq, 64), &device)?;
            let k = Tensor::randn(0f32, 1.0, (heads, seq, 64), &device)?;
            let v = Tensor::randn(0f32, 1.0, (heads, seq, 64), &device)?;
            let rh = Tensor::randn(0f32, 1.0, (heads, seq, kh), &device)?;
            let rw = Tensor::randn(0f32, 1.0, (heads, seq, kw), &device)?;
            let bias = with_bias.then_some((&rh, &rw));
            let fused = sam_flash_attention(&q, &k, &v, bias, 0.125)?.expect("these grids fit the kernel");
            let mut scores = q.matmul(&k.t()?)?.affine(0.125, 0.0)?;
            if with_bias {
                scores = scores.add(&rh.unsqueeze(3)?.broadcast_add(&rw.unsqueeze(2)?)?.reshape((heads, seq, seq))?)?;
            }
            let reference = candle_nn::ops::softmax(&scores, candle_core::D::Minus1)?.matmul(&v)?;
            let worst = gap(&fused, &reference)?;
            let scale = reference.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(worst < scale * 1e-2, "worst difference {worst} against values up to {scale}");
        }
        Ok(())
    }
}
