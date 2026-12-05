# Screenshots

These images come from the browser tests (`tests/test_ui_playwright.py`) against a local gateway. Model and catalog answers use test data. Review hardware names, paths, and ports before sharing regenerated screenshots.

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

The README uses [a 12-second animation](assets/hero.webp) recorded with `scripts/journey.py --story demo --record` on an RTX 5090 with real models.
The launch video is cut from `--story launch --record`: it types its search, picks a model with `--pick`, follows Get
& run's progress, chats, and compares with `--compare-with`. Each recorded frame comes with the box of every key element,
so captions and highlights can point at them.

## Regenerate the files

```powershell
python -m pip install -e . --group dev
python -m playwright install chromium
$env:UPDATE_SCREENSHOTS = "1"; pytest tests/test_ui_playwright.py
```

The run overwrites the tracked images. Review them before committing.
