# Recommended models

LocalDeploy's curated list (reviewed 2026-12-03), generated from `localdeploy/hub/catalog/curated.json` by `python scripts/gen_docs.py`. The recommender (`localdeploy recommend <use case>`, or Discover in the UI) ranks these together with the models on your disk and popular models from the Ollama library, and checks each one against your GPU and RAM before suggesting it.

## Coding agent

| # | Model | Size | Needs | Get it | Measured with LocalDeploy |
| --- | --- | --- | --- | --- | --- |
| 1 | Qwen3.8-Flash-Next IQ3_S (Strata) | 176.9B (6B active) | 12 GB VRAM, 60 GB RAM | `strata:qwen/IQ3_S` (strata, 83.6 GB) | RTX 5090 32 GB, 64 GB RAM: 165-207 tok/s on coding prompts; 128K context; needle found at 122K |
| 2 | Qwen3.8 27B | 27.3B | 20 GB VRAM | `ollama:qwen3.8:27b` (llamacpp, 17.7 GB)<br>`qwen3.8:27b` (ollama, 17.7 GB) | RTX 5090 32 GB: 184-192 tok/s on llama.cpp with MTP drafting (78-81 without); 3,500 tok/s prompt reading |
| 3 | Qwen3.6 35B-A3B (MoE) | 35.5B (3B active) | 8 GB VRAM, 32 GB RAM | `qwen3.6:35b` (ollama, 22.6 GB)<br>`ollama:qwen3.6:35b` (llamacpp, 22.6 GB) |  |
| 4 | Qwen3-Coder 30B-A3B (MoE) | 30.5B (3.3B active) | 8 GB VRAM, 32 GB RAM | `qwen3-coder:30b` (ollama, 19 GB) |  |
| 5 | Devstral 24B | 24B | 16 GB VRAM | `devstral:24b` (ollama, 14 GB) |  |
| 6 | gpt-oss 20B (MoE) | 21B (3.6B active) | 16 GB VRAM | `gpt-oss:20b` (ollama, 14 GB) |  |
| 7 | Qwen3.5 9B | 9B | 8 GB VRAM | `qwen3.5:9b` (ollama, 6.6 GB)<br>`hf:unsloth/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf` (llamacpp, 5.68 GB) | RTX 5090 32 GB: 184 tok/s streaming on Ollama; 5 of 5 agent checks through local/fast |
| 8 | Qwen3.5 4B | 4B | 4 GB VRAM | `qwen3.5:4b` (ollama, 3.3 GB)<br>`hf:unsloth/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf` (llamacpp, 2.74 GB) |  |

## Chat

| # | Model | Size | Needs | Get it | Measured with LocalDeploy |
| --- | --- | --- | --- | --- | --- |
| 1 | Qwen3.8 27B | 27.3B | 20 GB VRAM | `ollama:qwen3.8:27b` (llamacpp, 17.7 GB)<br>`qwen3.8:27b` (ollama, 17.7 GB) | RTX 5090 32 GB: 184-192 tok/s on llama.cpp with MTP drafting (78-81 without); 3,500 tok/s prompt reading |
| 2 | Qwen3.8-Flash-Next IQ3_S (Strata) | 176.9B (6B active) | 12 GB VRAM, 60 GB RAM | `strata:qwen/IQ3_S` (strata, 83.6 GB) | RTX 5090 32 GB, 64 GB RAM: 165-207 tok/s on coding prompts; 128K context; needle found at 122K |
| 2 | gpt-oss 20B (MoE) | 21B (3.6B active) | 16 GB VRAM | `gpt-oss:20b` (ollama, 14 GB) |  |
| 3 | Qwen3.6 35B-A3B (MoE) | 35.5B (3B active) | 8 GB VRAM, 32 GB RAM | `qwen3.6:35b` (ollama, 22.6 GB)<br>`ollama:qwen3.6:35b` (llamacpp, 22.6 GB) |  |
| 4 | Qwen3.5 9B | 9B | 8 GB VRAM | `qwen3.5:9b` (ollama, 6.6 GB)<br>`hf:unsloth/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf` (llamacpp, 5.68 GB) | RTX 5090 32 GB: 184 tok/s streaming on Ollama; 5 of 5 agent checks through local/fast |
| 5 | Gemma 3 12B | 12B | 10 GB VRAM | `gemma3:12b` (ollama, 8.2 GB) |  |
| 6 | Qwen3.5 4B | 4B | 4 GB VRAM | `qwen3.5:4b` (ollama, 3.3 GB)<br>`hf:unsloth/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf` (llamacpp, 2.74 GB) |  |
| 8 | Qwen3.5 2B | 2B | any GPU or CPU | `qwen3.5:2b` (ollama, 2.7 GB)<br>`hf:unsloth/Qwen3.5-2B-GGUF/Qwen3.5-2B-Q4_K_M.gguf` (llamacpp, 1.28 GB) |  |

## Vision

| # | Model | Size | Needs | Get it | Measured with LocalDeploy |
| --- | --- | --- | --- | --- | --- |
| 1 | Qwen3.8 27B | 27.3B | 20 GB VRAM | `ollama:qwen3.8:27b` (llamacpp, 17.7 GB)<br>`qwen3.8:27b` (ollama, 17.7 GB) | RTX 5090 32 GB: 184-192 tok/s on llama.cpp with MTP drafting (78-81 without); 3,500 tok/s prompt reading |
| 2 | Qwen3-VL 8B | 8B | 8 GB VRAM | `qwen3-vl:8b` (ollama, 6.2 GB) |  |
| 3 | Qwen3.5 9B | 9B | 8 GB VRAM | `qwen3.5:9b` (ollama, 6.6 GB)<br>`hf:unsloth/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf` (llamacpp, 5.68 GB) | RTX 5090 32 GB: 184 tok/s streaming on Ollama; 5 of 5 agent checks through local/fast |
| 4 | Gemma 3 12B | 12B | 10 GB VRAM | `gemma3:12b` (ollama, 8.2 GB) |  |
| 5 | Qwen3-VL 4B | 4B | 4 GB VRAM | `qwen3-vl:4b` (ollama, 3.3 GB) |  |

## Long documents

| # | Model | Size | Needs | Get it | Measured with LocalDeploy |
| --- | --- | --- | --- | --- | --- |
| 1 | Qwen3.8-Flash-Next IQ3_S (Strata) | 176.9B (6B active) | 12 GB VRAM, 60 GB RAM | `strata:qwen/IQ3_S` (strata, 83.6 GB) | RTX 5090 32 GB, 64 GB RAM: 165-207 tok/s on coding prompts; 128K context; needle found at 122K |
| 2 | Qwen3.6 35B-A3B (MoE) | 35.5B (3B active) | 8 GB VRAM, 32 GB RAM | `qwen3.6:35b` (ollama, 22.6 GB)<br>`ollama:qwen3.6:35b` (llamacpp, 22.6 GB) |  |
| 3 | Qwen3.8 27B | 27.3B | 20 GB VRAM | `ollama:qwen3.8:27b` (llamacpp, 17.7 GB)<br>`qwen3.8:27b` (ollama, 17.7 GB) | RTX 5090 32 GB: 184-192 tok/s on llama.cpp with MTP drafting (78-81 without); 3,500 tok/s prompt reading |

## Fast helper

| # | Model | Size | Needs | Get it | Measured with LocalDeploy |
| --- | --- | --- | --- | --- | --- |
| 1 | Qwen3.5 9B | 9B | 8 GB VRAM | `qwen3.5:9b` (ollama, 6.6 GB)<br>`hf:unsloth/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf` (llamacpp, 5.68 GB) | RTX 5090 32 GB: 184 tok/s streaming on Ollama; 5 of 5 agent checks through local/fast |
| 2 | Qwen3.5 4B | 4B | 4 GB VRAM | `qwen3.5:4b` (ollama, 3.3 GB)<br>`hf:unsloth/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf` (llamacpp, 2.74 GB) |  |
| 3 | Qwen3.5 2B | 2B | any GPU or CPU | `qwen3.5:2b` (ollama, 2.7 GB)<br>`hf:unsloth/Qwen3.5-2B-GGUF/Qwen3.5-2B-Q4_K_M.gguf` (llamacpp, 1.28 GB) |  |

## Embeddings

| # | Model | Size | Needs | Get it | Measured with LocalDeploy |
| --- | --- | --- | --- | --- | --- |
| 1 | Qwen3-Embedding 0.6B | 0.6B | any GPU or CPU | `hf:Qwen/Qwen3-Embedding-0.6B-GGUF/Qwen3-Embedding-0.6B-Q8_0.gguf` (llamacpp, 0.64 GB)<br>`qwen3-embedding:0.6b` (ollama, 0.6 GB) | RTX 5090 / Ryzen 16-core: 1024-dim; loads in 1.5 s; runs on the CPU next to a full GPU |
| 2 | EmbeddingGemma 300M | 0.3B | any GPU or CPU | `embeddinggemma:300m` (ollama, 0.6 GB) |  |

## Rerank

| # | Model | Size | Needs | Get it | Measured with LocalDeploy |
| --- | --- | --- | --- | --- | --- |
| 1 | Qwen3-Reranker 0.6B | 0.6B | any GPU or CPU | `hf:ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF/qwen3-reranker-0.6b-q8_0.gguf` (llamacpp, 0.64 GB) | RTX 5090 / Ryzen 16-core: put the right document first (0.988) in the live check |
| 2 | BGE Reranker v2 M3 | 0.57B | any GPU or CPU | `hf:gpustack/bge-reranker-v2-m3-GGUF/bge-reranker-v2-m3-Q4_K_M.gguf` (llamacpp, 0.44 GB) |  |

## Decision models

| # | Model | Size | Needs | Get it | Measured with LocalDeploy |
| --- | --- | --- | --- | --- | --- |
| 1 | vLLM d3-mini (decision) | 4.5B | 5 GB VRAM | `hf:ggml-org/vllm-d3-mini-GGUF/vllm-d3-mini-Q4_K_M.gguf` (llamacpp, 3.71 GB) | RTX 3080 Laptop: 180 ms per question at Q4_K_M, 95% exact route |
| 2 | vLLM d3-lite (decision) | 0.85B | any GPU or CPU | `hf:ggml-org/vllm-d3-lite-GGUF/vllm-d3-lite-BF16.gguf` (llamacpp, 2.03 GB)<br>`hf:ggml-org/vllm-d3-lite-GGUF/vllm-d3-lite-Q8_0.gguf` (llamacpp, 1.08 GB) | Ryzen 9 5900HS, 8 CPU threads: 0.61 s per question at Q4_K_M, 93% exact route; GPU (RTX 3080 Laptop): 52 ms; RTX 5090 PC, 8 CPU threads: 0.3-0.5 s per question at Q8_0 |
| 3 | vLLM d3-nano (decision) | 2.2B | any GPU or CPU | `hf:ggml-org/vllm-d3-nano-GGUF/vllm-d3-nano-Q8_0.gguf` (llamacpp, 2.55 GB) | RTX 3080 Laptop: 81-85 ms per question, 93% exact route |
| 4 | vLLM d3 27B (decision) | 27.0B | 22 GB VRAM | `hf:ggml-org/vllm-d3-GGUF/vllm-d3-Q4_K_M.gguf` (llamacpp, 19.4 GB) |  |
| 5 | vLLM d3-edge (decision) | 0.59B | any GPU or CPU | `hf:ggml-org/vllm-d3-edge-GGUF/vllm-d3-edge-Q8_0.gguf` (llamacpp, 0.81 GB) | Ryzen 9 5900HS, 8 CPU threads: 0.9 s per question at Q8_0, 78% exact route |

Get any of them with `localdeploy get <ref> --engine <engine> --use-case <use case>`, or with **Get & run** in Discover.
