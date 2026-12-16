// Adapted from deepseek-ocr.rs (Apache-2.0); changed for SickustrationEX, see NOTICE.md.
use anyhow::{Context, Result, ensure};
use candle_core::Tensor;
use std::boxed::Box;

use crate::core::benchmark::Timer;

/// Newly computed K/V tensors to append to the cache.
///
/// Keys are stored transposed as `[batch, heads, dim, seq]` so we can reuse them directly in
/// attention matmuls without an extra transpose per decode step.
#[derive(Debug, Clone)]
pub struct KvCacheChunk {
    pub key_t: Tensor,
    pub value: Tensor,
}

impl KvCacheChunk {
    pub fn new(key_t: Tensor, value: Tensor) -> Result<Self> {
        ensure!(key_t.rank() == 4, "expected key chunk tensor with rank 4 [batch, heads, dim, seq], got rank {}", key_t.rank());
        ensure!(value.rank() == 4, "expected value chunk tensor with rank 4 [batch, heads, seq, dim], got rank {}", value.rank());
        let (key_batch, key_heads, _key_dim, key_seq) = key_t.shape().dims4().context("key chunk must be 4D")?;
        let (val_batch, val_heads, val_seq, _) = value.shape().dims4().context("value chunk must be 4D")?;
        ensure!(key_batch == val_batch, "chunk batch mismatch between key ({key_batch}) and value ({val_batch})");
        ensure!(key_heads == val_heads, "chunk heads mismatch between key ({key_heads}) and value ({val_heads})");
        ensure!(key_seq == val_seq, "chunk sequence mismatch between key ({key_seq}) and value ({val_seq})");
        Ok(Self { key_t, value })
    }

    pub fn seq_len(&self) -> usize {
        self.key_t.dims().get(3).copied().unwrap_or(0)
    }
}

/// Growable key/value cache for a single transformer layer.
///
/// Keys and values live in one preallocated buffer each, `[batch, heads, capacity, dim]`, that
/// doubles when it fills. Appending a decode step writes one row in place, and the views are
/// strided narrows of the buffer, so reading the cache costs no copy however long the answer
/// grows. Entries are not `Clone`: appends write in place, so two must never share a buffer.
/// (Keeping one tensor per step and joining them on every read made each new token cost
/// two copies per cached token per layer, which is what slowed long answers down.)
#[derive(Debug)]
pub struct KvCacheEntry {
    key: Tensor,
    value: Tensor,
    len: usize,
}

/// Rows a buffer starts with, so short answers never regrow it.
const MIN_CAPACITY: usize = 256;

impl KvCacheEntry {
    pub fn from_chunk(chunk: KvCacheChunk) -> Result<Self> {
        let len = chunk.seq_len();
        let key = chunk.key_t.transpose(2, 3)?.contiguous()?;
        let value = chunk.value.contiguous()?;
        Ok(Self { key, value, len })
    }

    fn capacity(&self) -> usize {
        self.key.dims().get(2).copied().unwrap_or(0)
    }

    fn validate_chunk(&self, chunk: &KvCacheChunk) -> Result<()> {
        let (batch, heads, _, key_dim) = self.key.shape().dims4().context("cache key tensor must be 4D")?;
        let (chunk_batch, chunk_heads, chunk_key_dim, chunk_len) = chunk.key_t.shape().dims4().context("key chunk must be 4D")?;
        ensure!(chunk_batch == batch, "chunk batch {} does not match cache batch {}", chunk_batch, batch);
        ensure!(chunk_heads == heads, "chunk heads {} does not match cache heads {}", chunk_heads, heads);
        ensure!(chunk_key_dim == key_dim, "chunk key dim {} does not match cache key dim {}", chunk_key_dim, key_dim);
        ensure!(
            chunk.key_t.device().location() == self.key.device().location(),
            "chunk device {:?} does not match cache device {:?}",
            chunk.key_t.device(),
            self.key.device()
        );
        let (_, _, _, value_dim) = self.value.shape().dims4().context("value tensor must be 4D")?;
        let (chunk_val_batch, chunk_val_heads, chunk_val_seq, chunk_val_dim) = chunk.value.shape().dims4().context("chunk value must be 4D")?;
        ensure!(chunk_val_batch == batch, "chunk value batch {} does not match cache batch {}", chunk_val_batch, batch);
        ensure!(chunk_val_heads == heads, "chunk value heads {} does not match cache heads {}", chunk_val_heads, heads);
        ensure!(chunk_val_seq == chunk_len, "chunk value seq {} does not match key seq {}", chunk_val_seq, chunk_len);
        ensure!(chunk_val_dim == value_dim, "chunk value dim {} does not match cache value dim {}", chunk_val_dim, value_dim);
        ensure!(
            chunk.value.device().location() == self.value.device().location(),
            "chunk value device {:?} does not match cache value device {:?}",
            chunk.value.device(),
            self.value.device()
        );
        Ok(())
    }

    /// Grows both buffers so `needed` rows fit, keeping the rows already written.
    fn reserve(&mut self, needed: usize) -> Result<()> {
        let capacity = self.capacity();
        if needed <= capacity {
            return Ok(());
        }
        let new_capacity = needed.max(capacity * 2).max(MIN_CAPACITY);
        let grow = |buffer: &Tensor, len: usize| -> Result<Tensor> {
            let (batch, heads, _, dim) = buffer.shape().dims4()?;
            let grown = Tensor::zeros((batch, heads, new_capacity, dim), buffer.dtype(), buffer.device())?;
            if len > 0 {
                grown.slice_set(&buffer.narrow(2, 0, len)?.contiguous()?, 2, 0)?;
            }
            Ok(grown)
        };
        self.key = grow(&self.key, self.len)?;
        self.value = grow(&self.value, self.len)?;
        Ok(())
    }

    pub fn append(&mut self, chunk: &KvCacheChunk) -> Result<()> {
        let append_total_timer = Timer::new("cache.entry.append.total");
        self.validate_chunk(chunk)?;
        let chunk_len = chunk.seq_len();
        if chunk_len == 0 {
            return Ok(());
        }
        let key = chunk.key_t.to_dtype(self.key.dtype())?.transpose(2, 3)?.contiguous()?;
        let value = chunk.value.to_dtype(self.value.dtype())?.contiguous()?;
        self.reserve(self.len + chunk_len)?;
        self.key.slice_set(&key, 2, self.len)?;
        self.value.slice_set(&value, 2, self.len)?;
        self.len += chunk_len;
        append_total_timer.finish(|_| {});
        Ok(())
    }

    /// Cached keys as `[batch, heads, dim, seq]`: a strided view of the buffer, not a copy.
    pub fn key_view(&self) -> Result<Tensor> {
        Ok(self.key.narrow(2, 0, self.len)?.transpose(2, 3)?)
    }

    /// Cached values as `[batch, heads, seq, dim]`: a strided view of the buffer, not a copy.
    pub fn value_view(&self) -> Result<Tensor> {
        Ok(self.value.narrow(2, 0, self.len)?)
    }

    pub fn seq_len(&self) -> usize {
        self.len
    }

    /// Makes room for one more row, keeping the rows already written.
    #[cfg(feature = "cuda")]
    pub(crate) fn reserve_next(&mut self) -> Result<()> {
        self.reserve(self.len + 1)
    }

    /// Counts one more row as written: a kernel wrote it straight into the buffers, which
    /// [`Self::reserve_next`] made room for.
    #[cfg(feature = "cuda")]
    pub(crate) fn advance(&mut self) -> Result<()> {
        ensure!(self.len < self.capacity(), "cache row {} written past its capacity {}", self.len, self.capacity());
        self.len += 1;
        Ok(())
    }

    /// The whole key and value buffers, `[batch, heads, capacity, dim]`; rows past
    /// [`Self::seq_len`] are unused.
    #[cfg(feature = "cuda")]
    pub(crate) fn buffers(&self) -> (&Tensor, &Tensor) {
        (&self.key, &self.value)
    }
}

/// Collection of per-layer KV cache entries.
#[derive(Debug, Default)]
pub struct LayerKvCache {
    entries: Vec<Option<KvCacheEntry>>,
}

impl LayerKvCache {
    /// Create an empty cache with no preallocated layers.
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a cache with the given number of layers preallocated.
    pub fn with_num_layers(num_layers: usize) -> Self {
        Self { entries: std::iter::repeat_with(|| None).take(num_layers).collect() }
    }

    /// Current number of layer slots tracked by this cache (including empty ones).
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no layer has cached values yet.
    pub fn is_empty(&self) -> bool {
        self.entries.iter().all(|entry| entry.is_none())
    }

    /// Return the cached entry for `layer_idx`, if any.
    pub fn get(&self, layer_idx: usize) -> Option<&KvCacheEntry> {
        self.entries.get(layer_idx).and_then(|entry| entry.as_ref())
    }

    /// Append the provided chunk to the cache entry for `layer_idx`, creating it if needed.
    pub fn append_chunk(&mut self, layer_idx: usize, chunk: KvCacheChunk) -> Result<()> {
        if layer_idx >= self.entries.len() {
            self.entries.resize_with(layer_idx + 1, || None);
        }
        if let Some(existing) = self.entries[layer_idx].as_mut() {
            existing.append(&chunk)
        } else {
            let entry = KvCacheEntry::from_chunk(chunk)?;
            self.entries[layer_idx] = Some(entry);
            Ok(())
        }
    }

    /// Clears all cached layers but retains the allocated capacity.
    pub fn clear(&mut self) {
        for entry in &mut self.entries {
            *entry = None;
        }
    }

    /// Ensure the cache tracks at least `total_layers` layers.
    pub fn ensure_layers(&mut self, total_layers: usize) {
        if self.entries.len() < total_layers {
            self.entries.resize_with(total_layers, || None);
        }
    }

    /// Iterate over layer entries.
    pub fn iter(&self) -> impl Iterator<Item = Option<&KvCacheEntry>> {
        self.entries.iter().map(|entry| entry.as_ref())
    }

    /// Borrow the raw entries vector.
    pub fn entries(&self) -> &[Option<KvCacheEntry>] {
        &self.entries
    }

    /// Mutable access to the raw entries vector.
    pub fn entries_mut(&mut self) -> &mut [Option<KvCacheEntry>] {
        &mut self.entries
    }

    /// Consume the cache and return the underlying entries vector.
    pub fn into_entries(self) -> Vec<Option<KvCacheEntry>> {
        self.entries
    }

    /// Best-effort sequence length derived from the first populated layer.
    pub fn seq_len(&self) -> Option<usize> {
        self.entries.iter().filter_map(|entry| entry.as_ref().map(|kv| kv.seq_len())).max()
    }
}

/// Dynamic cache that can grow across decoding steps.
#[derive(Debug, Default)]
pub struct DynamicCache {
    layers: LayerKvCache,
    seq_len: Option<usize>,
}

/// Clears a [`DynamicCache`] when dropped, ensuring prompt-scoped state cannot leak. Optionally
/// runs a caller-provided reset hook (e.g., to drop RoPE tables) after the cache has been cleared.
pub struct PromptCacheGuard<'a> {
    cache: &'a mut DynamicCache,
    rope_reset: Option<Box<dyn FnOnce() + 'a>>,
}

impl<'a> PromptCacheGuard<'a> {
    pub fn new(cache: &'a mut DynamicCache) -> Self {
        Self { cache, rope_reset: None }
    }

    pub fn with_rope_reset<F>(cache: &'a mut DynamicCache, reset: F) -> Self
    where
        F: FnOnce() + 'a,
    {
        Self { cache, rope_reset: Some(Box::new(reset)) }
    }

    pub fn cache(&mut self) -> &mut DynamicCache {
        self.cache
    }
}

impl Drop for PromptCacheGuard<'_> {
    fn drop(&mut self) {
        self.cache.clear();
        if let Some(reset) = self.rope_reset.take() {
            reset();
        }
    }
}

impl DynamicCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_num_layers(num_layers: usize) -> Self {
        Self { layers: LayerKvCache::with_num_layers(num_layers), seq_len: None }
    }

    /// Returns the cached entry for `layer_idx`, if present.
    pub fn get(&self, layer_idx: usize) -> Option<&KvCacheEntry> {
        self.layers.get(layer_idx)
    }

    /// Append key/value tensors for `layer_idx`, updating tracked sequence length.
    pub fn append(&mut self, layer_idx: usize, chunk: KvCacheChunk) -> Result<()> {
        let chunk_len = chunk.seq_len();
        let current_len = self.layers.get(layer_idx).map(|kv| kv.seq_len()).unwrap_or(0);
        let new_len = current_len + chunk_len;
        match self.seq_len {
            None => {
                self.seq_len = Some(new_len);
            }
            Some(prev) => {
                ensure!(new_len >= prev, "cache seq_len decreased for layer {layer_idx}: {new_len} < {prev}");
                if new_len > prev {
                    self.seq_len = Some(new_len);
                }
            }
        }
        self.layers.append_chunk(layer_idx, chunk)?;
        Ok(())
    }

    /// Returns the total number of layers being tracked (including empty ones).
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Report the most recent total sequence length cached, if any.
    pub fn seq_len(&self) -> Option<usize> {
        self.seq_len
    }

    /// Clears all cached state.
    pub fn clear(&mut self) {
        self.layers.clear();
        self.seq_len = None;
    }

    /// Ensure the underlying cache tracks at least `total_layers` entries.
    pub fn ensure_layers(&mut self, total_layers: usize) {
        self.layers.ensure_layers(total_layers);
    }

    /// The rows every one of the first `layers` layers holds, when they all hold the same.
    #[cfg(feature = "cuda")]
    pub(crate) fn uniform_len(&self, layers: usize) -> Option<usize> {
        let first = self.layers.get(0)?.seq_len();
        (0..layers).all(|layer| self.layers.get(layer).is_some_and(|entry| entry.seq_len() == first)).then_some(first)
    }

    /// Makes room for one more row in each of the first `layers` layers.
    #[cfg(feature = "cuda")]
    pub(crate) fn reserve_next(&mut self, layers: usize) -> Result<()> {
        for entry in self.layers.entries_mut().iter_mut().take(layers).flatten() {
            entry.reserve_next()?;
        }
        Ok(())
    }

    /// Counts the row a kernel wrote into each of the first `layers` layers.
    #[cfg(feature = "cuda")]
    pub(crate) fn advance(&mut self, layers: usize) -> Result<()> {
        for entry in self.layers.entries_mut().iter_mut().take(layers).flatten() {
            entry.advance()?;
        }
        self.seq_len = self.layers.seq_len();
        Ok(())
    }

    /// Borrow the underlying layer cache (e.g., for read-only access).
    pub fn layers(&self) -> &LayerKvCache {
        &self.layers
    }

    /// Mutable reference to the underlying layer cache.
    pub fn layers_mut(&mut self) -> &mut LayerKvCache {
        &mut self.layers
    }

    /// Returns a guard that automatically clears the cache when it falls out of scope.
    pub fn prompt_guard(&mut self) -> PromptCacheGuard<'_> {
        PromptCacheGuard::new(self)
    }

    /// Returns a guard that clears the cache and executes the provided reset hook when dropped.
    pub fn prompt_guard_with_reset<'a, F>(&'a mut self, reset: F) -> PromptCacheGuard<'a>
    where
        F: FnOnce() + 'a,
    {
        PromptCacheGuard::with_rope_reset(self, reset)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};

    fn step(index: usize, len: usize) -> Result<KvCacheChunk> {
        let device = Device::Cpu;
        let key = Tensor::arange(0f32, (2 * 3 * len) as f32, &device)?.affine(1.0, index as f64 * 1000.0)?.reshape((1, 2, len, 3))?;
        let value = (key.clone() * -1.0)?;
        KvCacheChunk::new(key.transpose(2, 3)?.contiguous()?, value)
    }

    #[test]
    fn the_cache_reads_back_every_step_in_order_after_growing() -> Result<()> {
        let mut entry = KvCacheEntry::from_chunk(KvCacheChunk::new(
            Tensor::zeros((1, 2, 3, 0), DType::F32, &Device::Cpu)?,
            Tensor::zeros((1, 2, 0, 3), DType::F32, &Device::Cpu)?,
        )?)?;
        let mut keys = Vec::new();
        let mut values = Vec::new();
        // A prompt-sized chunk, then single decode steps well past the first capacity.
        for index in 0..(MIN_CAPACITY + 40) {
            let chunk = step(index, if index == 0 { 7 } else { 1 })?;
            entry.append(&chunk)?;
            keys.push(chunk.key_t);
            values.push(chunk.value);
        }
        let expected_keys = Tensor::cat(&keys, 3)?;
        let expected_values = Tensor::cat(&values, 2)?;
        assert_eq!(entry.seq_len(), expected_keys.dims()[3]);
        let key_gap = (entry.key_view()? - &expected_keys)?.abs()?.max_all()?.to_scalar::<f32>()?;
        let value_gap = (entry.value_view()? - &expected_values)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(key_gap == 0.0 && value_gap == 0.0, "cache drifted from the appended steps");
        // Attention reads the views without copying them first.
        let query = Tensor::ones((1, 2, 1, 3), DType::F32, &Device::Cpu)?;
        let from_view = query.matmul(&entry.key_view()?)?.matmul(&entry.value_view()?)?;
        let from_copy = query.matmul(&expected_keys)?.matmul(&expected_values)?;
        assert!((from_view - from_copy)?.abs()?.max_all()?.to_scalar::<f32>()? < 1e-3);
        Ok(())
    }
}
