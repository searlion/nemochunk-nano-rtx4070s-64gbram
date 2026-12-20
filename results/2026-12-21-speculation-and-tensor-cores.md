# Speculation, tensor-core prompt reading and 128k context: measurements, 2026-12-21

Machine and method as in [the earlier measurements](2026-12-20-cache-and-q8.md):
RTX 4070 SUPER (12,282 MiB), Ryzen 5 7600, 61.9 GiB RAM, greedy decoding, 5 CPU
expert workers. Commit `bae29c0` unless a row says otherwise. "Before" is
`agent_q8` as measured on 2026-12-20.

## Speed

| | Before | `agent_q8` | `agent_q8_128k` |
| :--- | ---: | ---: | ---: |
| Reading a 3,622-token prompt (warm) | 417 tok/s | 1,829 tok/s | 1,828 tok/s |
| Writing, plain decode, median step | 19.6 ms (51 tok/s) | 17.9 ms (56 tok/s) | 17.9 ms (56 tok/s) |
| Writing through the server, 600 tokens, with speculation | | 64.2 / 69.2 tok/s | 60.1 / 67.9 tok/s |
| 25,713-token log question (server, whole request) | 54.5 s | 15.0 s | 15.1 s |
| 100,071-token log question (server, whole request) | over the limit | over the limit | 50.0 s |
| Agent task, 5 turns, 19k tokens | 50.0 s | 18.8 / 18.7 s | 18.9 / 18.8 s |
| VRAM in use, whole card | 11,720 MiB | 11,538 MiB | 11,446 MiB |
| Context | 32,768 | 32,768 | 131,072 |
| Expert cache slots | 1,280 | 1,436 | 1,210 |

Two figures in a cell are two runs; the first request after a load is the
slower one (the expert cache is still filling). The `agent` profile (exact
weights) reads the same prompt at 499 tok/s (was 334) and writes at 25.6 ms a
token (was 25.6).

"Warm" reading is the second prompt of one process
(`kern-edge run --tokens <ids> --second-tokens <ids>`). The first prompt of a
process also pays 0.2-1.0 s of one-time host setup before its first chunk, which
is why `prefill_tok_s` of a single run alternates between about 1,190 and 1,670.

## The full context: `agent_q8_256k`

262,144 tokens of context, 1,024 cached experts (the least the profile can have:
prompt chunks borrow that many slots). Same server tests:

| | `agent_q8_256k` |
| :--- | ---: |
| Writing through the server, 600 tokens, with speculation | 63.2 / 66.9 tok/s |
| 25,713-token log question | 15.0 s |
| 251,486-token log question (the `FATAL` line 37 lines from the end) | 139.4 s, correct |
| 251,456-token log, the `FATAL` line at 10% / at 50% of it | 139.3 s / 139.3 s, both correct |
| Agent task | 19.1 / 19.0 s, correct |
| VRAM in use, whole card | 11,694 MiB |

## Where the time of a 100,071-token prompt goes

`agent_q8_128k`, `kern-edge run`, GPU kernel time summed by kernel:

| | Before tensor cores | After |
| :--- | ---: | ---: |
| Whole prompt | 70.4 s | 48.7 s |
| Index scoring (`nemo_idx_score`, `_tc`) | 18.0 s | 2.2 s |
| Expert products (`nemo_exp_w1`, `nemo_exp_w2_cols`) | 24.3 s | 11.2 s |
| Attention over the selected rows (`nemo_dsa_chunk8`) | 7.8 s | 7.9 s |
| Expert records copied from RAM | 1,202 GB in 44.8 s (26.8 GB/s) | the same |

The copy runs beside the kernels. With 40 s of kernels left it is now the
limit: every 4,096-token chunk needs nearly all 512 experts of all 28 layers
(48 GB), and the PCIe link is full.

## Speculation

Plain and speculative decoding give the same tokens: 300 of 300 on the check
prompt (`kern-edge run --speculative` against plain), on this commit and the
two before it. A round takes about 26.5 ms and keeps 2.1-2.3 tokens on average,
depending on the text (the MTP layer's guesses are accepted 54-65% of the time).

## Against nemochonk-engine

[nemochonk-engine](https://github.com/dseif0x/nemochonk-engine) run on the same
machine, MXFP4/BF16 GGUF, its default settings, speculation on. Same prompts
and client.

| | nemochonk-engine | `agent_q8` / `agent_q8_128k` |
| :--- | ---: | ---: |
| Reading, 3,622 tokens | 885-900 tok/s | 1,829 tok/s |
| Writing, 600 tokens, whole request | 57.2 tok/s | 64-69 tok/s |
| 25,713-token log question | 17.7 s | 15.0 s |
| 100,071-token log question (`--ctx 131072` / `agent_q8_128k`) | 65.0 s (reading 62.0 s) | 50.0 s (reading 48.7 s in `kern-edge run`) |
| 251,486-token log question (`--ctx 262144` / `agent_q8_256k`) | 184.1 s (reading 180.2 s) | 139.4 s |
| 251,456-token log, answer at 10% / 50% | 227.0 s (first request) / 183.0 s, both correct | 139.3 s / 139.3 s, both correct |
| Agent task | 25.1 s | 18.7-18.9 s |
| GSM8K, first 200, zero-shot, 2,048-token cap | 195/200, 1,004 s, 64.3 tok/s | `agent_q8`: 193/200, 980 s, 68.3 tok/s (194/200 at `1bfd4c7`); `agent` (exact weights): 195/200, 1,920 s, 34.7 tok/s |
| Longest context | 262,144 | 262,144 (`agent_q8_256k`) |
| Images | yes | no |

On GSM8K the two give the same final answer on 196 of 200 questions; each gets
some right that the other misses (1 only ours, 3 only theirs). Three of our seven
misses and one of theirs ran into the 2,048-token cap, the model still reasoning.
Our two builds agree on 198 of 200 answers. The exact-weights `agent` profile
scores 195/200 like nemochonk-engine (196 answers the same as either); against
`agent_q8` it is right on three questions `agent_q8` misses and wrong on one it
gets. So the 8-bit dense weights may cost about one question in a hundred here;
200 questions cannot tell that from noise.

nemochonk-engine's first request after a start (the 25,713-token question)
took 59 s at 32.9 tok/s writing in both runs with long contexts, against 17.7 s
when measured warm; the table uses the warm figure. nemochonk-engine writes
faster once it has started (74.8 tok/s decode alone over those 200 answers)
but spends 140 s reading the 200 short prompts.

## Quality checks on this commit

| Check | Result |
| :--- | :--- |
| Kernel tests (`test_nemo_core.py`, `test_nemo_moe_cpu.py`, `test_expert_parity.py`) | pass |
| Byte K/V cache against the BF16 one: append, prompt attention, decode attention | bit-identical, including zero rows and scales below the normal range |
| Byte index cache, decode scoring kernel | identical scores (error against FP64 unchanged, 1.5e-7) |
| Tensor-core index scores against FP64 | max relative error 1.3e-7; selection exact against its own scores |
| Tensor-core expert products against FP64 | max relative error 2.2e-6 (bound 5e-6; was 2e-6 for the FP32 loop) |
| 5 blocks against the oracle, `block0_agent` | max KL 0.0030, mean 0.0016, top token 15/16: unchanged |
| 5 blocks against the oracle, `block0_agent_q8` | max KL 0.0105, mean 0.0024, top token 16/16: unchanged to 1e-7 |
| Plain against speculative decoding | 300/300 tokens identical |
| `check.py --strict-lint`, 54 script tests | pass |
| Needle at 25.7k and 100k, agent task | correct |
| GSM8K, first 200 (server) | `agent_q8` 193/200 (194/200 at `1bfd4c7`), `agent` 195/200; nemochonk-engine 195/200 |
