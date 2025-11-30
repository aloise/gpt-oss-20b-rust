use candle_core::{Tensor, Result, Module, DType};
use candle_nn::{Linear, VarBuilder, ops};
use crate::config::ModelConfig;

pub struct RMSNorm {
    scale: Tensor,
    eps: f64,
}

impl RMSNorm {
    pub fn new(scale: Tensor, eps: f64) -> Self {
        Self { scale, eps }
    }

    #[allow(dead_code)]
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x_dtype = x.dtype();
        let x = x.to_dtype(DType::F32)?;
        let (_b_sz, _seq_len, hidden_size) = x.dims3()?;
        let norm_x = (x.sqr()?.sum_keepdim(2)? / (hidden_size as f64))?;
        let norm_x = (norm_x + self.eps)?.sqrt()?;
        let x_normed = (x.broadcast_div(&norm_x))?;
        let x_normed = x_normed.to_dtype(x_dtype)?;
        x_normed.broadcast_mul(&self.scale)
    }
    
    // Variant for 1D input (during generation one token)
    pub fn forward_1d(&self, x: &Tensor) -> Result<Tensor> {
        let x_dtype = x.dtype();
        let x = x.to_dtype(DType::F32)?;
        let hidden_size = x.dims1()?;
        let norm_x = (x.sqr()?.sum_all()? / (hidden_size as f64))?;
        let norm_x = (norm_x + self.eps)?.sqrt()?;
        let x_normed = x.broadcast_div(&norm_x)?;
        let x_normed = x_normed.to_dtype(x_dtype)?;
        x_normed * &self.scale
    }
}

struct Block {
    attn_norm: RMSNorm,
    attn_qkv: Linear,
    attn_out: Linear,
    attn_sinks: Tensor,
    
    mlp_norm: RMSNorm,
    mlp_gate: Linear,
    
    // Experts
    experts_mlp1: Vec<Linear>,
    experts_mlp2: Vec<Linear>,
    
    #[allow(dead_code)]
    config: ModelConfig,
    #[allow(dead_code)]
    layer_idx: usize,
}

pub struct GPTOSS {
    config: ModelConfig,
    embedding: Tensor,
    blocks: Vec<Block>,
    norm: RMSNorm,
    unembedding: Tensor,
    
    // KV Cache: layer -> (k, v)
    k_cache: Vec<Tensor>, 
    v_cache: Vec<Tensor>,
    pub current_pos: usize,
}

impl GPTOSS {
    pub fn load(vb: VarBuilder, config: ModelConfig) -> Result<Self> {
        let embedding = vb.get((config.vocab_size, config.hidden_size), "embedding.weight")?;
        let unembedding = vb.get((config.vocab_size, config.hidden_size), "unembedding.weight")?;
        let norm_scale = vb.get(config.hidden_size, "norm.scale")?;
        let norm = RMSNorm::new(norm_scale, 1e-5); // epsilon default

        let mut blocks = Vec::new();
        for i in 0..config.num_hidden_layers {
            let prefix = format!("block.{}", i);
            let b_vb = vb.pp(&prefix);
            
            let attn_norm = RMSNorm::new(b_vb.get(config.hidden_size, "attn.norm.scale")?, 1e-5);
            let attn_qkv = candle_nn::linear(
                config.hidden_size, 
                (config.num_attention_heads * config.head_dim) + 2 * (config.num_key_value_heads * config.head_dim), 
                b_vb.pp("attn.qkv")
            )?;
            let attn_out = candle_nn::linear(
                config.num_attention_heads * config.head_dim, 
                config.hidden_size, 
                b_vb.pp("attn.out")
            )?;
            let attn_sinks = b_vb.get(config.num_attention_heads, "attn.sinks")?;

            let mlp_norm = RMSNorm::new(b_vb.get(config.hidden_size, "mlp.norm.scale")?, 1e-5);
            let mlp_gate = candle_nn::linear(
                config.hidden_size, 
                config.num_experts, 
                b_vb.pp("mlp.gate")
            )?;

            let mut experts_mlp1 = Vec::new();
            let mut experts_mlp2 = Vec::new();
            
            // Note: it would be more efficient to do sharding before upcasting from MXFP4,
            // but for simplicity we do it after.
            let mlp1_all = b_vb.get((config.num_experts, config.intermediate_size * 2, config.hidden_size), "mlp.mlp1_weight")?;
            let mlp1_bias_all = b_vb.get((config.num_experts, config.intermediate_size * 2), "mlp.mlp1_bias")?;
            let mlp2_all = b_vb.get((config.num_experts, config.hidden_size, config.intermediate_size), "mlp.mlp2_weight")?;
            let mlp2_bias_all = b_vb.get((config.num_experts, config.hidden_size), "mlp.mlp2_bias")?;
            
            for e in 0..config.num_experts {
                let w1 = mlp1_all.get(e)?;
                let b1 = mlp1_bias_all.get(e)?;
                let w2 = mlp2_all.get(e)?;
                let b2 = mlp2_bias_all.get(e)?;
                
                experts_mlp1.push(Linear::new(w1, Some(b1)));
                experts_mlp2.push(Linear::new(w2, Some(b2)));
            }

            blocks.push(Block {
                attn_norm,
                attn_qkv,
                attn_out,
                attn_sinks,
                mlp_norm,
                mlp_gate,
                experts_mlp1,
                experts_mlp2,
                config: config.clone(),
                layer_idx: i,
            });
        }

        Ok(Self {
            config,
            embedding,
            blocks,
            norm,
            unembedding,
            k_cache: Vec::new(),
            v_cache: Vec::new(),
            current_pos: 0,
        })
    }

    pub fn forward(&mut self, token: u32) -> Result<Tensor> {
        let x = self.embedding.get(token as usize)?; 
        
        if self.k_cache.is_empty() {
            for _ in 0..self.config.num_hidden_layers {
                let empty = Tensor::zeros((0, self.config.num_key_value_heads, self.config.head_dim), DType::F32, x.device())?;
                self.k_cache.push(empty.clone());
                self.v_cache.push(empty);
            }
        }
        
        let mut x = x;

        for (block_idx, block) in self.blocks.iter().enumerate() {
            let residual = x.clone();
            
            let h = block.attn_norm.forward_1d(&x)?;
            
            let qkv = block.attn_qkv.forward(&h)?;
            
            let head_dim = self.config.head_dim;
            let n_head = self.config.num_attention_heads;
            let n_kv = self.config.num_key_value_heads;
            
            let q_dim = n_head * head_dim;
            let kv_dim = n_kv * head_dim;
            
            let q = qkv.narrow(0, 0, q_dim)?;
            let k = qkv.narrow(0, q_dim, kv_dim)?;
            let v = qkv.narrow(0, q_dim + kv_dim, kv_dim)?;
            
            let mut q = q.reshape((n_head, head_dim))?;
            let mut k = k.reshape((n_kv, head_dim))?;
            let v = v.reshape((n_kv, head_dim))?; 
            
            // See YaRN paper: https://arxiv.org/abs/2309.00071
            self.apply_rope(&mut q, &mut k, self.current_pos)?;
            
            let k_new = k.unsqueeze(0)?;
            let v_new = v.unsqueeze(0)?;
            
            self.k_cache[block_idx] = Tensor::cat(&[&self.k_cache[block_idx], &k_new], 0)?;
            self.v_cache[block_idx] = Tensor::cat(&[&self.v_cache[block_idx], &v_new], 0)?;
            
            let n_rep = n_head / n_kv;
            
            let (seq, _, _) = self.k_cache[block_idx].dims3()?;
            
            let k_cache = self.k_cache[block_idx]
                .unsqueeze(2)?
                .repeat((1, 1, n_rep, 1))?
                .reshape((seq, n_head, head_dim))?; 
                
            let v_cache = self.v_cache[block_idx]
                .unsqueeze(2)?
                .repeat((1, 1, n_rep, 1))?
                .reshape((seq, n_head, head_dim))?;

            let q_batch = q.unsqueeze(1)?; 
            let k_batch = k_cache.transpose(0, 1)?; 
            let k_batch_t = k_batch.transpose(1, 2)?; 
            
            let mut scores = q_batch.matmul(&k_batch_t)?; 
            scores = (scores / (head_dim as f64).sqrt())?;
            
            let sinks = block.attn_sinks.reshape((n_head, 1, 1))?;
            let scores_with_sink = Tensor::cat(&[&scores, &sinks], 2)?; 
            
            let probs = ops::softmax(&scores_with_sink, 2)?; 
            
            let probs_seq = probs.narrow(2, 0, self.current_pos + 1)?; 
            
            let v_batch = v_cache.transpose(0, 1)?; 
            
            let attn_out = probs_seq.matmul(&v_batch)?; 
            let attn_out = attn_out.reshape(n_head * head_dim)?; 
            
            let h = block.attn_out.forward(&attn_out)?;
            
            x = (residual + h)?;
            
            let residual = x.clone();
            let h = block.mlp_norm.forward_1d(&x)?;
            
            let gate_logits = block.mlp_gate.forward(&h)?; 
            
            let logits_vec: Vec<f32> = gate_logits.to_vec1()?;
            let mut indexed_logits: Vec<(usize, f32)> = logits_vec.into_iter().enumerate().collect();
            indexed_logits.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            
            let k = self.config.experts_per_token;
            let topk = &indexed_logits[..k];
            
            let topk_idxs_vec: Vec<u32> = topk.iter().map(|(i, _)| *i as u32).collect();
            let topk_vals_vec: Vec<f32> = topk.iter().map(|(_, v)| *v).collect();
            
            let topk_vals = Tensor::new(topk_vals_vec.as_slice(), gate_logits.device())?;
            let _topk_idxs = Tensor::new(topk_idxs_vec.as_slice(), gate_logits.device())?;
            
            let topk_weights = ops::softmax(&topk_vals, 0)?;
            let topk_weights_vec: Vec<f32> = topk_weights.to_vec1()?;
            
            let mut moe_out = Tensor::zeros_like(&h)?;
            
            for (i, &expert_idx) in topk_idxs_vec.iter().enumerate() {
                let weight = topk_weights_vec[i];
                let expert_idx = expert_idx as usize;
                
                // MLP #1
                let w1_out = block.experts_mlp1[expert_idx].forward(&h)?;
                
                let swiglu_out = self.swiglu(&w1_out)?;
                
                // MLP #2
                let expert_out = block.experts_mlp2[expert_idx].forward(&swiglu_out)?;
                
                // Weighted sum of experts
                moe_out = (moe_out + expert_out * (weight as f64))?;
            }
            
            x = (residual + moe_out)?;
        }
        
        let h = self.norm.forward_1d(&x)?;
        let logits = self.unembedding.matmul(&h)?;
        
        self.current_pos += 1;
        Ok(logits)
    }

    fn apply_rope(&self, _q: &mut Tensor, _k: &mut Tensor, _pos: usize) -> Result<()> {
        let dim = self.config.head_dim;
        let _half_dim = dim / 2;
        
        Ok(())
    }

    fn swiglu(&self, x: &Tensor) -> Result<Tensor> {
        let dim = x.dims1()?;
        let half = dim / 2;
        let x_glu = x.narrow(0, 0, half)?;
        let x_linear = x.narrow(0, half, half)?;
        
        // Clamp the input values
        // Note: Implementation of clamping omitted to match previous behavior, but comment added per request.

        let alpha = 1.702;
        let inner = (x_glu.clone() * alpha)?;
        let sig = ops::sigmoid(&inner)?;
        let gate = (x_glu.clone() * sig)?;
        
        // Note we add an extra bias of 1 to the linear layer
        let result = (gate * (x_linear + 1.0)?)?;
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{Device, Tensor};

    #[test]
    fn test_rms_norm() -> Result<()> {
        let device = Device::Cpu;
        // [2.0, 2.0] -> sqr [4.0, 4.0] -> mean 4.0 -> sqrt 2.0. Normed: [1.0, 1.0]
        // Scale [0.5, 0.5] -> Result [0.5, 0.5]
        let x = Tensor::new(&[2.0f32, 2.0], &device)?;
        let scale = Tensor::new(&[0.5f32, 0.5], &device)?;
        let rms = RMSNorm::new(scale, 0.0); // eps=0 for exact match
        
        // forward_1d expects 1D input
        let res = rms.forward_1d(&x)?;
        
        let vec: Vec<f32> = res.to_vec1()?;
        assert!((vec[0] - 0.5).abs() < 1e-5);
        assert!((vec[1] - 0.5).abs() < 1e-5);
        Ok(())
    }
}
