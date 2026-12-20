# Against nemochonk-engine

[nemochonk-engine](https://github.com/dseif0x/nemochonk-engine) is another
engine for this model on the same class of machine (a 12 GiB GPU and 64 GB of
RAM): its own CUDA code, the model as an MXFP4/BF16 GGUF. Both were run on the
same RTX 4070 SUPER, one after the other, with the same prompts and client.
Full figures: [results/2026-12-21-speculation-and-tensor-cores.md](../results/2026-12-21-speculation-and-tensor-cores.md).

## Results

| | nemochonk-engine | this package (`agent_q8`, `agent_q8_128k`) |
| :--- | ---: | ---: |
| Reading, 3,622-token prompt | 885-900 tokens/s | 1,829 tokens/s |
| Writing 600 tokens, greedy, whole request | 57.2 tokens/s | 64-69 tokens/s |
| Question about a 25,713-token log | 17.7 s | 15.0 s |
| Question about a 100,071-token log | 65.0 s | 50.0 s |
| Question about a 251,486-token log | 184.1 s | 139.4 s (`agent_q8_256k`) |
| The same length, answer at 10% and at 50% of the log | 227.0 s (first request) and 183.0 s | 139.3 s and 139.3 s |
| Five-turn agent task with tool calls | 25.1 s | 18.7 s |
| GSM8K, first 200 questions | 195/200 in 1,004 s | 193/200 in 980 s (exact-weights `agent`: 195/200 in 1,920 s) |
| Longest context | 262,144 tokens | 262,144 tokens (`agent_q8_256k`) |
| Images | yes | no |
| Weights | MXFP4 experts, BF16 dense | MXFP4 experts; dense one byte a value (exact for the FP8 layers, 8-bit integers for the rest) |

Both answered every long-context question correctly and passed the agent task.

## Reading the table

- **Accuracy is close; 200 questions cannot separate the two.** They gave the
  same final answer on 196 of 200; of the four others, one is right only here
  and three only there, two of those three because our answer ran into the
  2,048-token cap while still reasoning. nemochonk-engine serves the
  reference's dense weights; `agent_q8` rounds some of them (0.83%). This
  package's exact-weights profile, `agent`, scores 195/200 like
  nemochonk-engine, at half the writing speed.
- **Writing.** nemochonk-engine generates slightly faster once it has started
  (74.8 tokens/s over those 200 answers), but takes longer to read prompts, so
  whole requests finish sooner here. Our figure is for greedy requests; with
  sampling, speculation is off and writing drops to 56 tokens/s.
- **Long prompts.** Here, a 100k-token prompt is limited by copying expert
  weights from pinned RAM to the GPU (27 GB/s, the PCIe link's limit); the GPU
  work runs beside the copy and takes 40 of the 49 s. nemochonk-engine was not
  profiled.
- **Images** are what nemochonk-engine offers that this package does not.

## Wording to use and to avoid

- Fine: "On the same RTX 4070 SUPER, it read prompts about twice as fast as
  nemochonk-engine and finished the agent task 25% sooner; on 200 GSM8K
  questions it scored 193 against 195."
- Avoid: "as accurate" or "more accurate" without the numbers. 193 against 195
  on 200 questions does not settle either.
- Avoid comparing a sampled-request writing speed with nemochonk-engine's greedy
  figure.
