// Adapted from deepseek-ocr.rs (Apache-2.0); changed for SickustrationEX, see NOTICE.md.
use std::sync::Arc;

use crate::core::tensor::gather_token_embeddings;
use anyhow::{Context, Result, ensure};
use candle_core::{DType, IndexOp, Tensor};
use candle_nn::ops::{rms_norm, rms_norm_slow};

use crate::{
    config::DeepseekV2Config,
    transformer::{
        cache::{DynamicCache, PromptCacheGuard},
        decoder::TransformerDecoder,
        weights::{DeepseekLanguageModelWeights, TransformerWeights},
    },
};

/// Output of a language-model forward pass.
#[derive(Debug)]
pub struct LanguageModelOutput {
    pub hidden_states: Tensor,
    pub pre_logits: Tensor,
    pub logits: Tensor,
    pub aux_loss: Option<Tensor>,
}

/// Candle-backed implementation of the DeepSeek text decoder stack.
///
/// Responsibilities covered here:
/// - token embedding lookup (or accepting caller-provided embeddings)
/// - rotary-position-aware transformer decoding with optional KV caching
/// - final RMSNorm + vocab projection to produce logits
pub struct DeepseekLanguageModel {
    cfg: Arc<DeepseekV2Config>,
    decoder: TransformerDecoder,
    transformer_weights: Arc<TransformerWeights>,
    token_embedding: Tensor,
    final_layernorm: Tensor,
    final_layernorm_f32: Option<Tensor>,
    lm_head_weight: Option<Tensor>,
    lm_head_weight_f32: Option<Tensor>,
    lm_out_dim: usize,
    lm_in_dim: usize,
}

impl DeepseekLanguageModel {
    /// Load language-model weights from a [`VarBuilder`]-compatible source.
    pub fn load(cfg: Arc<DeepseekV2Config>, vb: &candle_nn::VarBuilder) -> Result<Self> {
        let weights = DeepseekLanguageModelWeights::load(&cfg, vb)?;
        Ok(Self::from_weights(cfg, weights))
    }

    /// Construct the language model from pre-loaded weight tensors.
    pub fn from_weights(cfg: Arc<DeepseekV2Config>, weights: DeepseekLanguageModelWeights) -> Self {
        let transformer = Arc::new(weights.transformer);
        let decoder = TransformerDecoder::new(Arc::clone(&cfg), Arc::clone(&transformer));
        Self {
            cfg,
            decoder,
            transformer_weights: transformer,
            token_embedding: weights.token_embedding,
            final_layernorm: weights.final_layernorm.weight,
            final_layernorm_f32: None,
            lm_head_weight: weights.lm_head_weight,
            lm_head_weight_f32: None,
            lm_out_dim: weights.lm_out_dim,
            lm_in_dim: weights.lm_in_dim,
        }
    }

    pub fn config(&self) -> &DeepseekV2Config {
        self.cfg.as_ref()
    }

    pub fn transformer_weights(&self) -> &TransformerWeights {
        self.transformer_weights.as_ref()
    }

    pub fn set_output_weights_f32(&mut self, norm: Tensor, lm_head: Tensor) {
        self.final_layernorm_f32 = Some(norm);
        self.lm_head_weight_f32 = Some(lm_head);
    }

    #[doc(hidden)]
    pub fn transformer_weights_arc(&self) -> Arc<TransformerWeights> {
        Arc::clone(&self.transformer_weights)
    }

    /// Lookup token embeddings for the provided input ids.
    pub fn embed_tokens(&self, input_ids: &Tensor) -> Result<Tensor> {
        let ids = if input_ids.dtype() == DType::I64 { input_ids.clone() } else { input_ids.to_dtype(DType::I64)? };
        let mut embeds = gather_token_embeddings(&self.token_embedding, &ids)?;
        if matches!(embeds.dtype(), DType::F16 | DType::BF16) {
            embeds = embeds.to_dtype(DType::F32)?;
        }
        Ok(embeds)
    }

    pub fn token_embedding_for_id(&self, token_id: usize) -> Result<Tensor> {
        let (vocab, _) = self.token_embedding.shape().dims2()?;
        ensure!(token_id < vocab, "token id {token_id} out of bounds for vocab size {vocab}");
        let mut embedding = self.token_embedding.i(token_id)?;
        if matches!(embedding.dtype(), DType::F16 | DType::BF16) {
            embedding = embedding.to_dtype(DType::F32)?;
        }
        Ok(embedding)
    }

    pub fn prompt_guard<'a>(&'a self, cache: &'a mut DynamicCache) -> PromptCacheGuard<'a> {
        self.decoder.prompt_guard(cache)
    }

    /// Forward pass through the language stack.
    ///
    /// Provide either `input_ids` **or** `inputs_embeds`. When `input_ids` are supplied, token
    /// embeddings are gathered using the stored embedding matrix. If `position_ids` are omitted,
    /// monotonically increasing positions are synthesized based on the current cache length.
    pub fn forward(
        &self,
        input_ids: Option<&Tensor>,
        inputs_embeds: Option<&Tensor>,
        attention_mask: Option<&Tensor>,
        position_ids: Option<&Tensor>,
        cache: Option<&mut DynamicCache>,
        use_cache: bool,
    ) -> Result<LanguageModelOutput> {
        ensure!(input_ids.is_some() ^ inputs_embeds.is_some(), "provide exactly one of input_ids or inputs_embeds");
        ensure!(!use_cache || cache.is_some(), "use_cache=true requires a mutable DynamicCache");

        let embeds = match inputs_embeds {
            Some(t) => t.clone(),
            None => {
                let ids = input_ids.context("input_ids missing")?;
                let ids = if ids.dtype() == DType::I64 { ids.clone() } else { ids.to_dtype(DType::I64)? };
                gather_token_embeddings(&self.token_embedding, &ids)?
            }
        };

        let decoder_out = self.decoder.forward(&embeds, attention_mask, position_ids, cache, use_cache)?;

        let hs = &decoder_out.hidden_states;
        let (b, s, h) = hs.shape().dims3()?;

        // Final RMSNorm + logits are sensitive for greedy argmax; keep
        // low-precision activations on a stable f32 accumulation path.
        let device = hs.device().clone();
        let (normed, normed_f32_for_logits) = crate::core::profile::stage("final.norm", &device, || {
            Ok(if let Some((_, normed_f32)) = crate::fused_ops::rms_norm(hs, None, &self.final_layernorm, self.cfg.rms_norm_eps)? {
                (normed_f32.clone(), Some(normed_f32))
            } else if hs.dtype() == DType::F32 {
                let ln_w_f32 = if let Some(w) = &self.final_layernorm_f32 {
                    w.clone()
                } else if self.final_layernorm.dtype() == DType::F32 {
                    self.final_layernorm.contiguous()?
                } else {
                    self.final_layernorm.to_dtype(DType::F32)?.contiguous()?
                };
                let normed_f32 = rms_norm_slow(hs, &ln_w_f32, self.cfg.rms_norm_eps)?;
                (normed_f32.clone(), Some(normed_f32))
            } else if matches!(hs.dtype(), DType::F16 | DType::BF16) {
                let hs_f32 = hs.to_dtype(DType::F32)?;
                let ln_w_f32 =
                    if let Some(w) = &self.final_layernorm_f32 { w.clone() } else { self.final_layernorm.to_dtype(DType::F32)?.contiguous()? };
                let normed_f32 = rms_norm_slow(&hs_f32, &ln_w_f32, self.cfg.rms_norm_eps)?;
                (normed_f32.to_dtype(hs.dtype())?, Some(normed_f32))
            } else {
                let normed = rms_norm(hs, &self.final_layernorm, self.cfg.rms_norm_eps)?;
                (normed, None)
            })
        })?;

        let pre_logits = normed.clone();
        ensure!(h == self.lm_in_dim, "lm_head expects hidden {}, got {}", self.lm_in_dim, h);
        let flat = normed.reshape((b * s, h))?.contiguous()?;
        let logits = crate::core::profile::stage("final.lm_head", &device, || {
            let w = self.lm_head_weight.as_ref().context("lm_head float weight missing")?;
            let use_f32_logits = normed_f32_for_logits.is_some() || matches!(hs.dtype(), DType::F16 | DType::BF16) || hs.dtype() != w.dtype();
            if use_f32_logits {
                let flat_f32 = if let Some(normed_f32) = normed_f32_for_logits.as_ref() {
                    normed_f32.reshape((b * s, h))?.contiguous()?
                } else {
                    flat.to_dtype(DType::F32)?.contiguous()?
                };
                // One token at a time: our kernel reads the bf16 weight, half the bytes.
                if b * s == 1
                    && let Some(logits) = crate::fused_ops::linear_row(&flat_f32, w)?
                {
                    return Ok(logits);
                }
                let w_f32 = if let Some(w) = &self.lm_head_weight_f32 { w.clone() } else { w.to_dtype(DType::F32)? };
                Ok(flat_f32.matmul(&w_f32.transpose(0, 1)?)?)
            } else {
                Ok(flat.matmul(&w.transpose(0, 1)?)?)
            }
        })?;
        let logits = logits.reshape((b, s, self.lm_out_dim))?;

        Ok(LanguageModelOutput { hidden_states: normed, pre_logits, logits, aux_loss: decoder_out.aux_loss })
    }
}
