# Processing Steps for GPT-OSS-20B

This document details the data processing and inference pipeline for the GPT-OSS-20B model implementation. It serves as a reference for the processing steps described in the original GPT-OSS-20B documentation.

## 1. Input Processing

### Chat Template
The model utilizes a specific control token structure to delineate user and assistant turns. The input prompt is formatted as follows:

```text
<|start|>user<|message|>{USER_PROMPT}<|end|><|start|>assistant
```

- **`<|start|>`**: Control token marking the beginning of a segment.
- **`user` / `assistant`**: Role identifiers.
- **`<|message|>`**: Separator between role and content.
- **`<|end|>`**: Control token marking the end of a turn.

This format must be strictly followed to ensure correct role handling by the model.

### Tokenization
Input text is processed using the configuration provided in `tokenizer.json`. The pipeline uses the standard Byte-Pair Encoding (BPE) or Unigram model as defined in the tokenizer file.

## 2. Weight Processing (Dequantization)

To optimize storage and memory bandwidth, GPT-OSS-20B uses the **MXFP4 (Microscaling Formats)** quantization scheme for weights.

### MXFP4 Format
- **Blocks**: Weights are stored as 4-bit values packed into `u8` containers (two values per byte).
- **Scales**: Associated with blocks are **32-bit integer scales** (read as `i32` from the checkpoint).
- **Dequantization**:
  - Values are unpacked from 4-bit nibbles.
  - Mapped using a standard FP4 value table: `[0, 0.5, 1.0, ..., -6.0]`.
  - Scaled by `2^(scale - 127)`.

This step is handled transparently in `src/loader.rs` during the model loading phase.

## 3. Model Architecture Processing

The forward pass involves several specialized processing steps characteristic of the GPT-OSS architecture:

### Mixture of Experts (MoE)
The model implements a sparse MoE layer:
- **Total Experts**: 32
- **Active Experts**: 4 per token
- **Routing**: A gating network calculates logits for all experts. The top-4 experts are selected based on these logits.
- **Weighting**: Softmax is applied to the top-k logits to determine the contribution of each selected expert.

### Attention Mechanism
The attention layer includes specific enhancements for stability:
- **Positional Embeddings (YaRN)**: 
  - The codebase includes a structure for YaRN (`apply_rope`), but it is currently implemented as a **no-op (pass-through)** in `src/model.rs`. No positional embeddings are applied in the current version.
- **Attention Sinks**: 
  - Learned "sink" logits (`attn_sinks`) are concatenated to the **attention scores** (not the token sequence) before the softmax operation.
  - This allows the model to assign probability mass to a "sink" bucket which contributes a zero-vector to the value aggregation, preventing attention collapse.

### MLP Layer
- **Custom SwiGLU**: The MLP implementation uses a variant of SwiGLU with a scaling factor (`alpha = 1.702`) inside the sigmoid and an additional bias of `1.0` applied to the linear component.

## 4. Inference Loop

The generation follows a standard autoregressive process:
1. **Prefill**: The entire prompt is processed to generate the initial KV cache.
2. **Generation**:
   - The model predicts the next token based on the last token and the cached state.
   - **Greedy Decoding**: Currently, the implementation uses `argmax` to select the most probable next token.
   - **Stopping Condition**: Generation terminates upon predicting the `EOS_TOKEN` (ID 200002) or reaching the generation limit.
