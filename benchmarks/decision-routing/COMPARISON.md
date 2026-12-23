# Eighteen decision models and formats on one routing job

The first round of [decision-routing](README.md): every model LocalDeploy can serve, on the CPU and the GPU of one laptop.
[docs/MODELS.md](../../docs/MODELS.md#decision-models) has the short version.

**Method.** 98 hand-labeled, synthetic messages (`examples/decision/routing_eval.json`) plus 12 steering and answer
cases, asked as one 15-option question. A second set with the same messages and much shorter route descriptions
(`routing_eval_compact.json`, 47% of the characters) shows what a shorter prompt buys. Hardware: Ryzen 9 5900HS (8 cores,
16 threads) and RTX 3080 Laptop (8 GB), Windows. Runtime: llama.cpp b11976 with GGUF files (CPU build at 8 threads, CUDA
12.4 build with every layer on the GPU), except where a row says PyTorch. Timings are the median and 95th percentile of
the 98 requests after two warm-up requests. Files marked `*` are not published: they were made from the published BF16
file with `scripts/make_decision_gguf.py`. "Dropped" counts real tasks answered as chat (the costly mistake) and
"Spurious" counts chat turned into a task. "Settled at 95%" is the share of messages a confidence cut-off could answer
while staying at 95% accuracy or better. ECE is how far stated confidence is from actual accuracy (lower is better).
VRAM includes about 1 GB the desktop was already using.

**What the run supports**

- **For a CPU, `d3-lite` (0.85B, Apache-2.0) at Q4_K_M is the pick.** With the short route wording it scored 93% on the
  exact route and 97% on chat versus task, mistook no real task for chat, and answered in 0.61 s at 8 threads (0.51 s at
  16, 0.82 s at 4). Through LocalDeploy's `llamacpp` adapter the same run took 0.69 s (p95 0.76 s).
- **Quantization is the biggest speed lever on a CPU, and it cost no accuracy here.** `d3-lite` went from 1.9 s (Q8_0) to
  1.05 s (Q4_K_M) with the same 92%; `d3-nano` from 5.2 s to 2.3 s at 93%; `d1-3B` from 6.1 s to 2.8 s. llama.cpp also
  beat PyTorch: `d1-3B` took 6.8 s in PyTorch fp32 against 2.8 s at Q4_K_M, with the same accuracy.
- **A shorter prompt is the second lever, and it depends on the model.** The short wording took `d3-lite` Q4_K_M from
  1.05 s to 0.61 s and its accuracy from 92% to 93%; `d3-nano` fell from 93% to 87%, so it keeps the long wording.
- **The 4B-class models are the most accurate and too slow for a CPU.** `d3-mini` (the "d3 4b", 4.5B) scored 95% with a
  confident answer for 99% of messages, in 0.17 s on the GPU, but took 7.8 s per message on the CPU (long wording, full
  run; about 4.6 s with the short wording on a 15-message sample). `Kev-4B` scored 94% but took 7.9 s on the CPU and its confidence is unreliable (ECE 0.41); `lev` scored 91% at
  15.7 s.
- **Small models that do not work zero-shot on this task:** `Julia-1` (144M) 8%, `Laya` (421M) 28%, `d1-omni-600M` 56% with
  37 real tasks answered as chat, and `d3-edge` (0.59B) 78%. Laya's card says it is a base to fine-tune. `Kev-0.8B` reached
  86% but is poorly calibrated (ECE 0.37) and slower than `d3-lite`.
- **Against a generative LLM** (qwen3-vl 8B asked the same question through YBM's classifier): the LLM scored 92% on the
  exact route and `d3-lite` 93%, the same within the noise (each got 4 or 5 messages right that the other missed). The LLM
  answered 2 real tasks as chat and `d3-lite` none, and the LLM's confidence was 0.95 to 1.00 whether it was right or
  wrong. The LLM took 15 s per message. (A first scoring of the LLM run read its status answers as chat and reported 88%;
  see the validation below.)

### Validation

A second round checked the leaders before relying on them; the data, scripts and full results are in
[README.md](README.md).

- **Repeats** gave the same route for every message (d3-lite 3 runs, d3-nano and d3-mini 2), medians within 2%.
- **Held-out messages**: 43 messages from YBM's end-to-end tests, labeled by a fixed rule before any model saw them.
  d3-lite 84%, d3-nano 86%, d3-mini 93% (CPU) and 95% (GPU), d1-3B 72%, the LLM 88%. All of d3-lite's misses there had a
  probability of 0.87 or less.
- **Routing modes replayed** at a 0.9 cut-off: letting d3-lite decide what it is sure of and the LLM the rest kept the
  LLM's accuracy on both sets while d3-lite settled 69 of 141 messages alone (2 wrongly), so the median time on the 98
  messages fell from 15 s to 0.6 s.
- **Costs** (d3-lite, CPU): about 1 GB of RAM and 2% of one core while loaded; first answer 1.6 s after a LocalDeploy
  restart; with the 8B LLM generating at the same time, 1.1 s instead of 0.7 s, and the LLM 21% slower.

### CPU (8 threads), long route wording, fastest first

| Model | Params | Format | File | License | Route acc. | Chat vs task | Dropped | Spurious | ECE | Settled at 95% | Median | p95 | Steering |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Julia-1 | 144M | Q8_0 | 0.2 GB | Apache-2.0 | 8% | 86% | 0 | 14 | 0.869 | 0% | 139 ms | 164 ms | 25% |
| Laya (English) | 421M | Q8_0 | 0.4 GB | Apache-2.0 | 28% | 86% | 0 | 14 | 0.463 | 0% | 586 ms | 677 ms | 33% |
| d3-edge | 0.59B | Q8_0 | 0.8 GB | Apache-2.0 | 78% | 91% | 5 | 4 | 0.067 | 45% | 921 ms | 1,046 ms | 25% |
| d3-lite | 0.85B | Q4_K_M * | 0.6 GB | Apache-2.0 | 92% | 97% | 0 | 3 | 0.051 | 90% | 1,054 ms | 1,149 ms | 75% |
| d3-lite | 0.85B | Q5_K_M * | 0.7 GB | Apache-2.0 | 92% | 97% | 0 | 3 | 0.037 | 87% | 1,080 ms | 1,223 ms | 83% |
| d1-omni-600M | 587M | Q8_0 | 0.4 GB | LFM Open 1.0 | 56% | 61% | 37 | 1 | 0.145 | 0% | 1,099 ms | 1,283 ms | 50% |
| d3-lite | 0.85B | Q6_K * | 0.8 GB | Apache-2.0 | 93% | 98% | 0 | 2 | 0.039 | 92% | 1,121 ms | 1,195 ms | 83% |
| d3-lite | 0.85B | Q8_0 | 1.0 GB | Apache-2.0 | 92% | 97% | 0 | 3 | 0.038 | 93% | 1,912 ms | 2,126 ms | 83% |
| Kev-0.8B | 0.8B | Q8_0 | 0.8 GB | Apache-2.0 | 86% | 94% | 1 | 5 | 0.374 | 65% | 2,178 ms | 2,389 ms | 42% |
| d3-nano | 2.2B | Q5_K_M * | 1.6 GB | Apache-2.0 | 93% | 97% | 0 | 3 | 0.055 | 92% | 2,187 ms | 2,296 ms | 92% |
| d3-nano | 2.2B | Q4_K_M * | 1.5 GB | Apache-2.0 | 93% | 97% | 0 | 3 | 0.067 | 94% | 2,288 ms | 2,435 ms | 92% |
| d1-3B | 3.1B | Q4_K_M | 1.6 GB | LFM Open 1.0 | 83% | 96% | 3 | 1 | 0.018 | 55% | 2,825 ms | 3,188 ms | 83% |
| d3-nano | 2.2B | Q8_0 | 2.4 GB | Apache-2.0 | 93% | 97% | 0 | 3 | 0.036 | 93% | 5,163 ms | 5,941 ms | 92% |
| d1-3B | 3.1B | Q8_0 | 2.7 GB | LFM Open 1.0 | 84% | 96% | 3 | 1 | 0.050 | 61% | 6,066 ms | 7,283 ms | 92% |
| Kev-4B | 4B | Q4_K_M | 2.8 GB | Apache-2.0 | 94% | 97% | 2 | 1 | 0.406 | 83% | 7,880 ms | 8,804 ms | 83% |
| lev | 4B | Q4_K_M | 2.8 GB | Apache-2.0 | 91% | 96% | 1 | 3 | 0.032 | 92% | 15,732 ms | 17,262 ms | 83% |

### CPU, short route wording (and thread scaling)

| Model | Params | Format | File | License | Threads | Route acc. | Chat vs task | Dropped | Spurious | ECE | Settled at 95% | Median | p95 | Steering |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| d3-lite | 0.85B | Q4_K_M * | 0.6 GB | Apache-2.0 | 4 | 93% | 97% | 0 | 3 | 0.071 | 95% | 821 ms | 884 ms | 75% |
| d3-lite | 0.85B | Q4_K_M * | 0.6 GB | Apache-2.0 | 6 | 93% | 97% | 0 | 3 | 0.071 | 95% | 622 ms | 714 ms | 75% |
| d3-lite | 0.85B | Q4_K_M * | 0.6 GB | Apache-2.0 | 8 | 93% | 97% | 0 | 3 | 0.071 | 95% | 608 ms | 766 ms | 75% |
| d3-lite | 0.85B | Q4_K_M * | 0.6 GB | Apache-2.0 | 12 | 93% | 97% | 0 | 3 | 0.071 | 95% | 538 ms | 592 ms | 75% |
| d3-lite | 0.85B | Q4_K_M * | 0.6 GB | Apache-2.0 | 16 | 93% | 97% | 0 | 3 | 0.071 | 95% | 507 ms | 754 ms | 75% |
| d3-lite | 0.85B | Q6_K * | 0.8 GB | Apache-2.0 | 8 | 92% | 97% | 0 | 3 | 0.060 | 90% | 638 ms | 702 ms | 83% |
| d3-nano | 2.2B | Q4_K_M * | 1.5 GB | Apache-2.0 | 8 | 87% | 93% | 0 | 7 | 0.054 | 80% | 1,302 ms | 1,479 ms | 92% |

### GPU (RTX 3080 Laptop, all layers offloaded), accuracy order

| Model | Params | Format | File | License | VRAM in use* | Route acc. | Chat vs task | Dropped | Spurious | ECE | Settled at 95% | Median | p95 | Steering |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| d3-mini ("d3 4b") | 4.5B | Q4_K_M | 3.5 GB | Apache-2.0 | 5.0 GB | 95% | 97% | 0 | 3 | 0.057 | 99% | 180 ms | 188 ms | 83% |
| d3-mini ("d3 4b") | 4.5B | Q8_0 | 4.8 GB | Apache-2.0 | 6.1 GB | 95% | 97% | 0 | 3 | 0.060 | 99% | 196 ms | 212 ms | 100% |
| Kev-4B | 4B | Q4_K_M | 2.8 GB | Apache-2.0 | 7.8 GB | 94% | 97% | 2 | 1 | 0.406 | 83% | 4,576 ms | 5,064 ms | 83% |
| d3-lite | 0.85B | Q6_K * | 0.8 GB | Apache-2.0 | 2.1 GB | 93% | 98% | 0 | 2 | 0.036 | 92% | 52 ms | 64 ms | 83% |
| d3-nano | 2.2B | Q4_K_M * | 1.5 GB | Apache-2.0 | 2.8 GB | 93% | 97% | 0 | 3 | 0.059 | 93% | 81 ms | 94 ms | 92% |
| d3-nano | 2.2B | Q8_0 | 2.4 GB | Apache-2.0 | 3.8 GB | 93% | 97% | 0 | 3 | 0.036 | 93% | 85 ms | 94 ms | 92% |
| d3-nano | 2.2B | Q5_K_M * | 1.6 GB | Apache-2.0 | 3.0 GB | 93% | 97% | 0 | 3 | 0.046 | 92% | 87 ms | 94 ms | 92% |
| d3-lite | 0.85B | Q4_K_M * | 0.6 GB | Apache-2.0 | 2.0 GB | 92% | 97% | 0 | 3 | 0.057 | 90% | 50 ms | 61 ms | 75% |
| d3-lite | 0.85B | Q8_0 | 1.0 GB | Apache-2.0 | 2.5 GB | 92% | 97% | 0 | 3 | 0.043 | 93% | 50 ms | 62 ms | 83% |
| d3-lite | 0.85B | Q5_K_M * | 0.7 GB | Apache-2.0 | 2.0 GB | 92% | 97% | 0 | 3 | 0.035 | 89% | 52 ms | 64 ms | 83% |
| lev | 4B | Q4_K_M | 2.8 GB | Apache-2.0 | 4.7 GB | 91% | 96% | 1 | 3 | 0.047 | 94% | 355 ms | 375 ms | 75% |
| Kev-0.8B | 0.8B | Q8_0 | 0.8 GB | Apache-2.0 | 6.1 GB | 86% | 94% | 1 | 5 | 0.373 | 65% | 110 ms | 217 ms | 42% |
| d1-3B | 3.1B | Q8_0 | 2.7 GB | LFM Open 1.0 | 4.8 GB | 84% | 96% | 3 | 1 | 0.057 | 56% | 90 ms | 101 ms | 92% |
| d1-3B | 3.1B | Q4_K_M | 1.6 GB | LFM Open 1.0 | 3.7 GB | 83% | 96% | 3 | 1 | 0.044 | 58% | 89 ms | 96 ms | 75% |
| d3-edge | 0.59B | Q8_0 | 0.8 GB | Apache-2.0 | 2.3 GB | 77% | 90% | 6 | 4 | 0.073 | 44% | 30 ms | 40 ms | 25% |
| d1-omni-600M | 587M | Q8_0 | 0.4 GB | LFM Open 1.0 | 2.1 GB | 55% | 60% | 37 | 2 | 0.168 | 0% | 30 ms | 42 ms | 50% |
| Laya (English) | 421M | Q8_0 | 0.4 GB | Apache-2.0 | 2.1 GB | 28% | 86% | 0 | 14 | 0.465 | 0% | 21 ms | 41 ms | 33% |
| Julia-1 | 144M | Q8_0 | 0.2 GB | Apache-2.0 | 1.6 GB | 7% | 86% | 0 | 14 | 0.882 | 0% | 15 ms | 35 ms | 33% |

### Reference: earlier PyTorch runs of d1-3B

| Model | Params | Format | File | License | Route acc. | Chat vs task | Dropped | Spurious | ECE | Settled at 95% | Median | p95 | Steering |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| d1-3B | 3.1B | PyTorch bf16 | 5.8 GB | LFM Open 1.0 | 84% | 96% | 3 | 1 | 0.031 | 62% | 108 ms | 111 ms | 92% |
| d1-3B | 3.1B | PyTorch fp32 | 5.8 GB | LFM Open 1.0 | 84% | 96% | 3 | 1 | 0.031 | 62% | 6,831 ms | 7,413 ms | 92% |

### Reference: today's LLM concierge (qwen3-vl 8B through LocalDeploy)

route accuracy 92%, chat vs task 97%, dropped tasks 2, spurious 1, confidence 0.95 to 1.00 whether right or wrong, median 15.3 s, p95 17.3 s (rerun with corrected scoring; the first run, scored without the status task type, reported 88%).

\* made locally from the published BF16 GGUF with `llama-quantize`. VRAM in use includes about 1 GB the desktop was already using.
`d3-mini` on a CPU was first timed on a 15-message sample (8.1 s with the long wording, 4.6 s with the short one); the
validation runs below added a full CPU run (95%, 7.8 s). Kev-4B is slow on the GPU because it filled the card (7.8 GB in use).

**Cautions.** One author labeled the 98 messages, a few labels are arguable (for example "open youtube.com" as a browser or
an app action), the set is small, and everything ran on one laptop that was otherwise lightly used. The 12-message steering set
is too small for more than a hint. Licenses: `d3-*`, Kev, Julia and Laya are Apache-2.0; `d1-*` use the LFM Open License v1.0
(free for commercial use below US$10 million annual revenue). A GGUF runs no model code, so these profiles need no
`trust_remote_code`. Reproduce with `python scripts/decision_bench.py --profile NAME` against a running LocalDeploy (or
`--url` of a llama-server), and add your own messages before relying on any of this.
