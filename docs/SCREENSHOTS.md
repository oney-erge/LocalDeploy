# Screenshots

These images come from the real UI, captured by the browser tests (`tests/test_ui_playwright.py`) against the real gateway with the example configuration. Answers from models and catalogs are fixed test data, so no private prompts or machine details appear.

## Home

![Home: what is running, memory, setup check and the monitor](screenshots/home.png)

## Discover

![Discover: recommendations for this machine](screenshots/discover.png)

## Library

![Library: models on disk and adding a model file](screenshots/library.png)

## Run

![Run: deployments, names and groups](screenshots/run.png)

## Chat

![Chat: a streamed answer with its reasoning](screenshots/chat.png)

## Benchmark

![Benchmark: a graded suite with its leaderboard](screenshots/benchmark.png)

## Clients

![Clients: addresses and one-click connections](screenshots/clients.png)

## Settings (dark theme)

![Settings in the dark theme](screenshots/settings-dark.png)

## Demo

The README uses [docs/assets/hero.webp](assets/hero.webp), a 12-second animation recorded with `scripts/journey.py --story demo --record` on an RTX 5090 with real models; it links to the 1-minute tour.

## Regenerate the files

```powershell
python -m pip install -e . --group dev
python -m playwright install chromium
$env:UPDATE_SCREENSHOTS = "1"; pytest tests/test_ui_playwright.py
```

The run overwrites the tracked images. Review them before committing.
