# Examples

Small clients for the LocalDeploy API. They expect the server at `http://127.0.0.1:8000`. Start it with `.\run.bat` on Windows, `./run.command` on macOS, or `./run.sh` on Linux.

| File | What it shows |
|---|---|
| [curl_chat.sh](curl_chat.sh) | Listing models and `/v1/chat/completions` with `curl`. |
| [python_client.py](python_client.py) | The same from Python, with `requests` and with the OpenAI SDK. |
| [vision_chat.ps1](vision_chat.ps1) | Sending a picture from PowerShell. |

A program that speaks the OpenAI API needs only `http://127.0.0.1:8000/v1` as its base URL and a model's name, such as `local/chat`.

Set `API_TOKEN` in the shell before running an example when the server uses token protection. The shell and Python examples also accept `LOCALDEPLOY_API_TOKEN`.

See [../docs/API_OPTIONS.md](../docs/API_OPTIONS.md) for the full request schema and [../docs/MODELS.md](../docs/MODELS.md) for the model catalog.
