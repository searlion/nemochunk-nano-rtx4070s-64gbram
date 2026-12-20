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

- Reading: about half of each chunk is still the copy from RAM to VRAM (about
  31 GiB per 1,024-token chunk over a link that moves 24 GB/s).
- Writing: 18 ms of each 29 ms step is the CPU fetching expert weights from
  RAM. Keeping the most-used experts in VRAM would help; there is under 1 GiB
  of VRAM left to do it with.

## Where to find each change

| Change | Code |
| :--- | :--- |
| 1 | `topology = "uva"` in `model.toml`; `pin_experts` in `scripts/nemo_manifest.py` |
| 2, 3, 6, 7 | the `prefill` program in `scripts/nemo_manifest.py`; `max_tokens` in `model.toml` |
| 4, 5 | `kernels/cuda/nemo_core.cu` (`nemo_gdp_recur`, `nemo_dsa_attend`, `nemo_exp_group`, `nemo_exp_w1`, `nemo_exp_w2`) |
| Prompt cache, tool calls | `scripts/agent_proxy.py`, `scripts/convert_tokenizer.py` |
| Long context | `nemo_idx_score`, `nemo_idx_select` in `kernels/cuda/nemo_core.cu` |
