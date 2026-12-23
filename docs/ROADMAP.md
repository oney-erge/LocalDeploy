# Roadmap

What is planned, in order. What has shipped is in the [changelog](../CHANGELOG.md); how the program is built is in
[Architecture](ARCHITECTURE.md).

## Next: one model concept

A model can be set up in two ways today: as a deployment with names (`hub` in `config.json`), and as a profile (`profiles`,
the older way). Requests for both now take one path, which was the part where a fix in one could miss the other. What is
left are two ways to write the same thing down, and older routes that do what newer ones do. Deployments stay.

1. **Profiles are written as deployments.** At the first start of the new version each profile becomes a deployment with the
   same id, after a backup of `config.json`, so a program that asks for `qwen3vl_8b_ollama` still gets it. What a request
   would have received must not change:

   | In a profile | In the deployment |
   |---|---|
   | `backend`, `model_id`, `base_url` | `engine`, `model`, and an external server's address |
   | `context_limit` and llama.cpp's settings | `context`, `settings` |
   | `temperature`, `top_p`, `repeat_penalty`, `think` | `request_defaults`, which a client's own choice overrides |
   | `max_prompt_chars`, `max_output_tokens` | the deployment's own limits |
   | `idle_stop_seconds` | `ttl_minutes` |
   | `default_profile` | the default name |
   | a decision profile that runs a GGUF file | a deployment of kind `decision` on llama.cpp |

   Checked by sending the same requests to a set of real configurations before and after, and comparing what the engine
   receives.
2. **One release of overlap.** The profile routes (`/chat`, `/vision`, `/benchmark`, `/profiles`) keep working and say what
   replaces them. The next release removes them, with the second recommender and the second estimator.
3. **`server.py` is split by API family**, and the four root modules move into the package.

## Then

| What | Done when |
|---|---|
| **Better estimates from other computers:** the Estimates page saves a file that anyone can attach to a report | The numbers in `docs/` come from more than one computer, and each correction names the reports it rests on |
| **LocalDeploy is in the MCP registry**, now that changes by agents wait for the user's answer | A client that searches the registry finds and connects it |
| **AMD, Intel and several GPUs** get the same memory budget as one NVIDIA card | Checked on real machines; testers are welcome |
| **Signed installers** for Windows and macOS | There is demand for them; certificates cost money every year |

## Not planned

A new language or engine. The time goes to loading models and answering, which llama.cpp and the other engines already do.
