# NemoChonk-Nano-95B-A7B: architecture as implemented here

Source of truth for the maths: vLLM PR #75326, merge commit `ca8a384c`
(`vllm/models/mistral/mistral_large5/nvidia/`). Tensor names and shapes are
from the published checkpoint (`mistralai/NemoChonk-Nano-95B-A7B-Preview`,
revision `8b1fcd46`). `tests/ref/refmodel.py` implements exactly what this file
describes, and is the oracle the kernels are checked against.

Scope: the text trunk, decode only. Vision encoder, MTP head and the sparse
indexer (contexts above 2048 tokens) are described where known but not built.

## Shape

- `dim` 3072, vocabulary 262,144, untied `tok_embeddings.weight` / `output.weight`.
- `hybrid_layer_pattern` has 72 characters, one per *sublayer*. They form 40
  *blocks*: a mixer (`M` = GDP linear attention, `*` = sparse multi-query
  attention) followed by at most one feed-forward (`-` dense, `E` MoE).
- Block counts: 20 GDP+MoE, 8 DSA+MoE, 8 GDP only, 4 GDP+dense (blocks 0, 1, 38, 39).
- Tensor prefix `layers.N`: N is the sublayer index of the mixer. A block's MoE
  tensors (`gate`, `experts`, `shared_experts`, `ffn_connection`, `ffn_norm`,
  `shortcut_moe_*`, `routed_expert_*`) sit under the mixer's N. A dense FFN's
  tensors sit under the FFN's own N (`layers.1.ffn.ffn.w1`, `layers.1.ffn_norm`).

## Wide residual (3 streams)

State `S[3, 3072]` in BF16, initialised to the token embedding repeated 3 times.

- read(logit, norm): `x = Σ_s bf16(sigmoid(logit_s)) · S_s`, rounded to BF16, then
  `RMSNorm`: `x · rsqrt(mean(x²) + 1e-5) · w`, rounded to BF16. Gain is `w`, not `1 + w`.
- write(update): `S_s ← bf16(S_s · (1 − 0.1·sigmoid(−retention_logit_s)) + update · 2·sigmoid(write_logit_s))`.

Block order:

1. `x = read(attention_connection.reader.read_logit, attention_norm)`; MoE blocks
   also take `sc = read(shortcut_moe_reader.read_logit, shortcut_moe_pre_norm)`
   from the same streams, before the mixer runs.
2. `S = write(mixer(x))` through `attention_connection.writer`.
3. If the block has an FFN: `f = read(ffn_connection.reader.read_logit, ffn_norm)`
   from the updated streams; `S = write(ffn_update)` through `ffn_connection.writer`,
   where `ffn_update = dense(f)` or `routed(sc) + shared(f)`.

Output: `read(wide_residual_readout.read_logit, norm)` then `output.weight`, logits in F32.

Because the router and the routed experts read `sc`, a block's expert selection
is known before its mixer runs. Expert work can overlap the mixer.

## GDP mixer (`M`)

24 heads, key dim 128, value dim 64, 3 Householder updates per token.

- `[wq | wk | wv | wo_gate] · x` → q 3072, k 9216, v 4608, gate 1536 (BF16, unquantised).
- `w_decay · x` → 24 logits, `w_beta · x` → 72 logits viewed `[head, householder]`.
- Depthwise causal conv, kernel 4, over `[q | k | v]` with weights
  `{q,k,v}_conv1d.weight [dim, 4]`, newest input on tap 3, then SiLU. State: the
  last 3 pre-conv inputs (16,896 values each).
- Views after the conv: `q [24, 128]`, `k [24, 3, 128]`, `v [24, 3, 64]`.
- `g = −exp(A_log) · softplus(decay + dt_bias)`, `beta = sigmoid(beta_logits)` in F32.
- State `h [24, 64, 128]` in F32. For Householder step j = 0, 1, 2:
  `k̂ = k_j / sqrt(Σk_j² + 1e-6)`; on j = 0 only, `h ← h · exp(g)`;
  `v' = (v_j − h·k̂) · beta_j`; `h ← h + v' ⊗ k̂`.
- Read after the last step: `o = h · (q / sqrt(Σq² + 1e-6) · 128^-0.5)`.
- `o ← o · silu(gate)`, then RMSNorm per head (groups of 64) with `o_norm.weight`,
  then `wo [3072, 1536]`.

## DSA mixer (`*`)

16 query heads × 256, one shared K/V head of 256, no positional encoding.

- Input is MXFP8-quantised (see below); `wq`, `wk`, `wv`, `wo` are FP8 linears.
- The K/V cache row of the reference is FP8 with one power-of-two scale per 128 values.
- `p = softmax(q · Kᵀ · 256^-0.5)` over all cached tokens including the current
  one, `o = p · V` per head, concatenated to 4096, quantised, then `wo [3072, 4096]`.
- Each of the 8 DSA layers has its own indexer that selects the top 2048 tokens.
  Up to 2048 tokens of context every token is attended, which is the only regime
  built so far.

## Feed-forward

Activation everywhere: `act(x) = relu(16 · tanh(x / 16))²`.

- Dense (`ffn.ffn`): `w2 · act(w1 · f)`, hidden 12,288, FP8 linears.
- Shared expert (`shared_experts`): same form, hidden 4096.
- Router: `logits = gate · sc` in F32; pick the 10 largest of
  `sigmoid(logits) + router_biases`; weights `sigmoid(logit)` of the chosen,
  normalised to sum 1, times 3.16.
- Routed path: `lat = routed_expert_down_proj · sc` (768), per chosen expert
  `w2 · act(w1 · lat)` with `w1 [4096, 768]`, `w2 [768, 4096]`, weighted sum,
  RMSNorm with `routed_expert_norm`, then `routed_expert_up_proj`.

## Quantisation in the checkpoint

- Routed experts are packed MXFP4: one byte holds two FP4 E2M1 values, low nibble
  first; `weight_scale` is one E8M0 code per output row per 32 inputs, value
  `2^(code − 127)`. `w1.weight [4096, 384]`, `w2.weight [768, 2048]` as U8.
  One expert is 3,342,336 bytes; 28 layers × 512 experts are 44.63 GiB.
- Dense layers that ship a `qscale_weight` (F32, power of two, one per row per 32
  inputs) are stored as plain BF16. They are **not** FP8-exact: about 6% of
  values survive `clamp(W / scale)` → E4M3 unchanged. The reference quantises
  them at load, so FP8 is what the reference serves and BF16 is a slightly
  different (higher-precision) model. Measured effect: see `results/`.
- Activations entering an FP8 linear or a routed expert are quantised dynamically
  to MXFP8: per 32 values, scale = smallest power of two ≥ max|x| / 448.

## Verified by running the oracle

- "The capital of France is" → " Paris", ".", " It" (greedy).
- Open items, by how they would show up: MXFP4 nibble order and conv tap order
  (probe flags in `refmodel.py`), the sparse indexer, MTP wiring, chat template.
