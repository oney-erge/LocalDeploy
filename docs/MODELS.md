# Models

Which model is best depends on your hardware and your questions. On Home, **Pick the best model for me** ranks the current ones for
your computer, and **Is there something better?** compares two of them on questions of your own. This page keeps what LocalDeploy's own
benchmarks found, for two jobs where a general ranking says little: running an agent, and sorting messages.

## Models for an agent

The benchmark replays decisions of a real agent, [YBM](https://github.com/oney-erge/YBM). The strict score counts a step as right when the
model picks the tool and operation that was recorded; the other score also accepts any that succeeded somewhere in the same task. 72 steps,
RTX 3080 Laptop (8 GB), Q4_K_M files in `llama-server`, 16K context, autumn 2026.

| Model | Strict score | Other sensible choices too | Median time per step |
|---|---:|---:|---:|
| Qwen3.5-9B | 49% | 60% | 7.8 s |
| Qwen3-VL 8B | 44% | 46% | 6.8 s |

These are not the models' accuracy: 40% of the steps were chosen because they had gone wrong before. The strict scores are within the
noise of each other. More models, Ollama against `llama-server`, and a mixture-of-experts model with its experts in RAM were compared on prompts
that had been stored cut to half their length, so those results are a rough guide only. All of it, with the method, is in
[benchmarks/agent-operator](../benchmarks/agent-operator/README.md).

## Decision models

Decision models answer typed questions at `POST /v1/systemone` instead of writing text; see
[Decision models](API_OPTIONS.md#decision-models). The job here is to route a message sent to an agent to one of 15 routes (chat,
status, files, browser and so on). All on 8 CPU threads of a Ryzen 9 5900HS or an RTX 3080 Laptop, Q4_K_M files in llama.cpp. `d3-lite` was asked
with short route descriptions, which halve its prompt.

| Model | Runs on | 98 messages | 43 held-out messages | Median time | Memory in use |
|---|---|---:|---:|---:|---:|
| d3-lite 0.85B | CPU | 93% | 84% | 0.53 s | 1.0 GB |
| d3-nano 2.2B | CPU | 93% | 86% | 2.0 s | 2.2 GB |
| d3-mini 4.5B | CPU | 95% | 93% | 7.8 s | 4.9 GB |
| d3-mini 4.5B | GPU | 95% | 95% | 0.17 s | 4.0 GB |
| d1-3B | CPU | 83% | 72% | 2.6 s | 2.9 GB |
| Qwen3-VL 8B, a language model | GPU and CPU | 92% | 88% | 15.3 s | 8.1 GB |

- **On a CPU, take `d3-lite`.** It was as accurate as the language model on the 98 messages, never took a real task for chat, and answered in
  about half a second.
- **On a GPU, take `d3-mini`.**
- **Q4_K_M kept the accuracy of Q8_0** within a point and was 1.8 to 2.3 times faster on the CPU.
- **Some models do not work on this job without training**: `Julia-1` (8%), `Laya` (28%), `d1-omni-600M` (56%) and `d3-edge` (78%).

98 and 43 messages are few: a difference of 5 points between two models is within the noise. One author labeled them, and everything ran on
one laptop. The method, the intervals and the raw runs are in [benchmarks/decision-routing](../benchmarks/decision-routing/README.md), and
all eighteen models and formats in [COMPARISON.md](../benchmarks/decision-routing/COMPARISON.md). Test your own messages with
`python scripts/decision_bench.py --profile NAME` before relying on it.

### Decision profiles

Nine disabled recipes use `"backend": "decision"`. Four run a GGUF file in a `llama-server` that LocalDeploy starts
(`llamacpp` adapter, no Python packages): `d3_lite_decision` (the CPU pick), `d3_nano_decision`, `d3_mini_decision` (for a
GPU) and `d1_3b_gguf_decision`. `d3_lite_decision` and `d3_nano_decision` carry `"quantize": "Q4_K_M"`: their first
request makes the Q4_K_M file from the published BF16 one and later requests reuse it (for d3-lite, 25 s on first use
here, including the download; the file matched the benchmarked one byte for byte). Four use PyTorch and need `requirements-decision.txt`: `d1_omni_600m_decision`,
`d1_3b_decision`, `laya_decision` and `laya_typed_decision`; they pin the Hugging Face commit that was tested, and the d1 ones
run code that ships with the model, so they need `"trust_remote_code": true`. `systemone_http_decision` forwards to another
`/v1/systemone` server on this machine. Models under the LFM Open License v1.0 also need `"license_accepted": true`. See
[Decision models](API_OPTIONS.md#decision-models).

## Quantization notes

Quantization trades model size and memory for output quality. The right choice depends on model family, context length, and available memory. LocalDeploy's quant advisor checks the published Ollama tags for a model family and estimates each available option against the current fit budget.

| Quantization | Approximate effective bits per weight | Typical use |
|---|---:|---|
| `Q8_0` | 8.5 | Small models when quality matters more than memory |
| `Q6_K` | 6.5 | Extra quality when there is comfortable headroom |
| `Q5_K_M` | 5.5 | A middle ground for 7B and 8B models |
| `Q4_K_M` | 4.9 | Common default for 7B and 8B models on 8 GB cards |
| `IQ4_XS` | 4.5 | Fitting a larger model or longer context |
| `Q3_K_M` | 3.9 | A last resort when higher quants do not fit |

For llama.cpp, quantizing the KV cache can save substantial memory at long context lengths. `q8_0` uses roughly half the cache memory of `f16`; `q4_0` uses roughly one quarter. Quality can drop as cache precision is reduced. Check the current llama.cpp documentation because supported combinations change.
