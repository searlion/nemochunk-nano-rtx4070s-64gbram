# What was changed to get the speed-up

Each change, what it does, and what it bought. Numbers are reading speed on the
same 3,622-token prompt ([speedup.md](speedup.md) explains the terms and the
measurement).

## The constraint

The model is 59 GiB; the GPU has 12 GiB. About 48 GiB of the model is "routed
experts": 512 small networks per layer, of which each token uses 10. The other
8.5 GiB (attention, shared layers) is used by every token and fits in VRAM.

So the experts live in RAM, and the question for every design is who evaluates
them and how the weights get there.

## Nothing about the model was changed

This section is about every profile except `agent_q8`, which is described
under "Second round" below.

No weight was altered, pruned, re-quantised or approximated. The experts are
read in the checkpoint's own 4-bit format, one copy, in place. Every change
below moves work to a different processor, groups it differently, or reorders
it. That is why quality is expected to hold; [quality.md](quality.md) has the
checks.

## The changes, in order

| # | Change | Reading (tokens/s) |
| ---: | :--- | ---: |
| 0 | Baseline: one token at a time, experts on the CPU, read through the file cache | 25-35 |
| 1 | Lock the experts in RAM | 35 |
| 2 | Read the prompt in chunks; GPU evaluates the experts | 96 |
| 3 | Larger chunks (256 to 1,024 tokens) | 125 |
| 4 | Restructure three GPU kernels | 204 |
| 5 | Decode each expert's weights once for eight tokens | 303 |
| 6 | Copy experts and run attention at the same time | 360 |
| 7 | Optional: 2,048-token chunks (`agent_2k`) | 464 |

**1. Lock the experts in RAM.** The baseline mapped the weight file and let the
operating system page it in. Locking the 48 GiB removes page faults from the hot
path and lets the GPU read that memory directly. This is the only change that
sped up writing (30-31 to 34-35 tokens/s). Cost: 47 GiB of RAM is no longer
available to other programs.

**2. Read the prompt in chunks, with the experts on the GPU.** When writing,
one token needs 10 experts per layer and the CPU handles that well. When
reading, a chunk of several hundred tokens needs most of a layer's 512 experts
anyway, so the GPU copies exactly the experts that chunk uses into a scratch
area of VRAM and evaluates them itself, then reuses the area for the next
layer. The CPU path stays in use for writing.

**3. Larger chunks.** The copy is paid per chunk, not per token: a 1,024-token
chunk needs 320-370 of the 512 experts in each layer, barely more than a
256-token chunk does. Fewer, larger chunks spread that cost over more tokens.

**4. Restructure three GPU kernels.** The first chunked versions were direct
ports of the single-token kernels. Rewritten for many tokens at once, per layer
on a 1,024-token chunk: recurrent mixer 57 ms to 9 ms, sparse attention 80 ms to
19 ms, second half of the experts 111 ms to 67 ms.

**5. Decode each expert's weights once for eight tokens.** Expert weights are
stored as 4-bit codes that must be expanded before use. Tokens in a chunk are
now sorted by expert, and up to eight tokens that share an expert are evaluated
together against one expansion. Expert time per layer: 103 ms to 29 ms.

**6. Overlap the copy with attention.** Which experts a chunk needs is known
before the layer's attention runs. The copy from RAM now proceeds on a second
GPU work queue while attention runs on the first. The same step sped up the
scoring that picks which earlier tokens to attend to at long context (28 ms to
3.7 ms per layer).

**7. 2,048-token chunks.** Same idea as step 3. It needs about 480 MiB more
VRAM and leaves about 500 MiB free, so it is a separate profile rather than the
default.

## Second round

**A VRAM cache of hot experts (all `agent` profiles).** Writing one token
evaluates 280 routed experts. They used to run on the CPU, and the GPU waited
for them 28 times a token. Now the most used experts are also kept in VRAM
(512 on `agent`, 1,280 on `agent_q8`) and the GPU evaluates those itself; the
CPU gets the rest. A per-expert use count, halved every 64 tokens, decides
what is kept; at most two experts per layer are swapped in per token. With 512
slots 43% of evaluations stay on the GPU; the use counts put 1,280 slots at
about two thirds (the CPU's share of a token fell from 18 ms to 6 ms).

For this to be safe, an expert must give the same bits on either processor:
otherwise the output would depend on what happens to be cached. The GPU
kernels were rewritten to add in exactly the CPU kernel's order (16 partial
sums a row, four accumulators each, fused multiply-adds, a fixed reduction),
and the activation uses the same operations and constants. A test compares
them bit for bit; `kern-edge`'s forced-eviction check confirms the logits do
not move when the cache is emptied.

**One-byte dense weights (`agent_q8` only).** Every token reads all 7.8 GiB of
dense weights, which is 20 ms at this GPU's memory speed. `agent_q8` stores
them as one byte a value plus one exponent byte per 32:

- the 84 matrices the reference serves in FP8 keep their FP8 codes. This is
  exact, and checked value by value when the file is written;
- the 189 matrices the reference keeps in BF16 become 8-bit integers with a
  power-of-two scale per 32 values. This rounds: 0.83% relative error.

A new kernel multiplies a token's vector with the bytes directly. Prompt
chunks expand each matrix to BF16 (exactly) just before cuBLASLt uses it. The
3.6 GiB this frees holds 768 more cached experts and the working memory of
4,096-token chunks.

## Third round

Measured in [results/2026-12-21-speculation-and-tensor-cores.md](../results/2026-12-21-speculation-and-tensor-cores.md).

| Change | Profiles | Effect |
| :--- | :--- | :--- |
| Speculative decoding with the model's MTP layer | `agent_q8*` | Greedy writing 56 to 64-69 tokens/s |
| Expert second matrices stored by columns | `agent_q8*` | CPU expert time 29 to 13 µs a pair |
| Promoted experts used in the step that copies them | all `agent*` | More of each token's experts on the GPU |
| Tensor cores for a prompt chunk's experts | all `agent*` | Expert time on a 100k prompt 24.3 to 11.2 s |
| Tensor cores for the attention index | all `agent*` | Index time on a 100k prompt 18.0 to 2.2 s |
| Attention and index caches as bytes | all `agent*` | 128k context in VRAM; 36 more cached experts at 32k |

**Speculation.** The checkpoint ships a small extra layer (MTP) trained to
predict the token after next. Each decode step now runs the real next token
plus up to two of the MTP layer's guesses through the model at once; guesses the
model agrees with are kept, and the recurrent layers roll back to a saved state
for the rest. Two things make the output exactly that of plain decoding: every
kernel on this path gives a row the same bits whatever rows go along with it
(the four wide dense layers that used cuBLASLt moved to the one-byte kernel for
that reason), and a guess is only sent when the MTP layer is confident (above
0.5 for the first, 0.7 for the second), since a rejected guess still costs
time. Greedy requests only.

**Columns.** An expert's hidden vector is about 85% zeros after its
activation. With the second matrix stored by columns, the CPU and GPU read only
the columns of nonzero inputs. Same 4-bit codes, other order; the sum order is
fixed so both processors still agree bit for bit.

**Promote and use.** The expert cache picks up to two missed experts per layer
and token; their records are now copied on a second GPU lane during the same
step and used by it, instead of from the next step on.

**Tensor cores in prompt chunks.** The chunk kernels for the experts and for the
attention index multiply on the tensor cores (BF16 and FP16 inputs, F32 sums).
The inputs are exact in those formats (FP4 or FP8 values times powers of two),
so only the order of the sums changes. Prompt chunks were already not bit-exact
with one-token decoding; one-token decoding still uses the exact kernels.

**Byte caches.** The reference stores attention keys, values and index keys as
FP8 with a power-of-two scale per 128 values. They were kept here as BF16; they
are now kept as those bytes, half the size, and read back to the same BF16
values bit for bit. The MTP layer's cache, which is not FP8, stays BF16.

## Changes that matter for agents but are not in the table

- **Prompt cache across turns.** The server already reuses the part of a
  prompt it has seen. Agent clients broke that by sending back a re-formatted
  copy of the model's earlier turns. A small proxy now replays those turns
  exactly as the model wrote them, so only new text is read: a follow-up turn
  on an 18.5k-token conversation takes 1.4 s instead of about 50 s (estimated:
  18.5k tokens at 360 tokens/s).
- **Context from 2,048 to 32,768 tokens.** The model's long-context mechanism
  (a per-layer index that picks the 2,048 most relevant earlier tokens) was not
  built in the baseline. It is now, on the GPU.
- **Tool calls.** The chat template and proxy translate between the OpenAI
  tool format and the model's own. Without this the model cannot be used by an
  agent at all.

## Where the time goes now

- Reading (`agent_q8`): the copy from RAM to VRAM. A 4,096-token chunk needs
  nearly every expert of every layer, 48 GB, over a link that moves 27 GB/s;
  the GPU's own work is shorter and runs beside it.
- Writing: a speculative round takes about 26.5 ms for 2.1-2.3 tokens. About
  12 ms of it is the dense matrix products, the rest experts (GPU and CPU in
  parallel) and the copies that keep the expert cache current.

## Where to find each change

| Change | Code |
| :--- | :--- |
| 1 | `topology = "uva"` in `model.toml`; `pin_experts` in `scripts/nemo_manifest.py` |
| 2, 3, 6, 7 | the `prefill` program in `scripts/nemo_manifest.py`; `max_tokens` in `model.toml` |
| 4, 5 | `kernels/cuda/nemo_core.cu` (`nemo_gdp_recur`, `nemo_dsa_attend`, `nemo_exp_group`, `nemo_exp_w1`, `nemo_exp_w2`) |
| Prompt cache, tool calls | `scripts/agent_proxy.py`, `scripts/convert_tokenizer.py` |
| Long context | `nemo_idx_score`, `nemo_idx_score_tc`, `nemo_idx_select` in `kernels/cuda/nemo_core.cu` |
| Speculation | the `spec` program in `scripts/nemo_manifest.py`; `nemo_spec_*`, `nemo_mtp_input`, `nemo_*_keep` |
| Columns | `expert_cols` in `model.toml`; `nemo_task_w2_cols` (CPU), `nemo_exp_w2_cols*` (GPU); `scripts/quantise_dense.py` |
| Tensor cores | `exp_tile`, `nemo_idx_score_tc` in `kernels/cuda/nemo_core.cu` |
| Byte caches | `KvRow`, `nemo_dsa_append8`, `nemo_dsa_*8`, `nemo_idx_append` |
