use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct ModelConfig {
    #[serde(default = "default_num_hidden_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_num_experts")]
    pub num_experts: usize,
    #[serde(default = "default_experts_per_token")]
    pub experts_per_token: usize,
    #[serde(default = "default_vocab_size")]
    pub vocab_size: usize,
    #[serde(default = "default_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_intermediate_size")]
    pub intermediate_size: usize,
    #[serde(default = "default_swiglu_limit")]
    #[allow(dead_code)]
    pub swiglu_limit: f64,
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    #[serde(default = "default_num_attention_heads")]
    pub num_attention_heads: usize,
    #[serde(default = "default_num_key_value_heads")]
    pub num_key_value_heads: usize,
    #[serde(default = "default_sliding_window")]
    #[allow(dead_code)]
    pub sliding_window: usize,
    #[serde(default = "default_initial_context_length")]
    #[allow(dead_code)]
    pub initial_context_length: usize,
    #[serde(default = "default_rope_theta")]
    #[allow(dead_code)]
    pub rope_theta: f64,
    #[serde(default = "default_rope_scaling_factor")]
    #[allow(dead_code)]
    pub rope_scaling_factor: f64,
    #[serde(default = "default_rope_ntk_alpha")]
    #[allow(dead_code)]
    pub rope_ntk_alpha: f64,
    #[serde(default = "default_rope_ntk_beta")]
    #[allow(dead_code)]
    pub rope_ntk_beta: f64,
}

fn default_num_hidden_layers() -> usize { 24 }
fn default_num_experts() -> usize { 32 }
fn default_experts_per_token() -> usize { 4 }
fn default_vocab_size() -> usize { 201088 }
fn default_hidden_size() -> usize { 2880 }
fn default_intermediate_size() -> usize { 2880 }
fn default_swiglu_limit() -> f64 { 7.0 }
fn default_head_dim() -> usize { 64 }
fn default_num_attention_heads() -> usize { 64 }
fn default_num_key_value_heads() -> usize { 8 }
fn default_sliding_window() -> usize { 128 }
fn default_initial_context_length() -> usize { 4096 }
fn default_rope_theta() -> f64 { 150000.0 }
fn default_rope_scaling_factor() -> f64 { 32.0 }
fn default_rope_ntk_alpha() -> f64 { 1.0 }
fn default_rope_ntk_beta() -> f64 { 32.0 }

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            num_hidden_layers: default_num_hidden_layers(),
            num_experts: default_num_experts(),
            experts_per_token: default_experts_per_token(),
            vocab_size: default_vocab_size(),
            hidden_size: default_hidden_size(),
            intermediate_size: default_intermediate_size(),
            swiglu_limit: default_swiglu_limit(),
            head_dim: default_head_dim(),
            num_attention_heads: default_num_attention_heads(),
            num_key_value_heads: default_num_key_value_heads(),
            sliding_window: default_sliding_window(),
            initial_context_length: default_initial_context_length(),
            rope_theta: default_rope_theta(),
            rope_scaling_factor: default_rope_scaling_factor(),
            rope_ntk_alpha: default_rope_ntk_alpha(),
            rope_ntk_beta: default_rope_ntk_beta(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_config() {
        let config = ModelConfig::default();
        assert_eq!(config.num_hidden_layers, 24);
        assert_eq!(config.num_experts, 32);
        assert_eq!(config.experts_per_token, 4);
        assert_eq!(config.vocab_size, 201088);
        assert_eq!(config.hidden_size, 2880);
        assert_eq!(config.intermediate_size, 2880);
        assert!((config.swiglu_limit - 7.0).abs() < 1e-6);
        assert_eq!(config.head_dim, 64);
    }
}
