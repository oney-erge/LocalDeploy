# AGENTS.md

## Project

LocalDeploy is a local-first Python web UI and set of local APIs (OpenAI-compatible,
native, decision, and the control endpoints the UI uses) for
discovering, selecting, running, monitoring, and benchmarking models on the
user's own hardware. It integrates with loopback runtimes such as Ollama,
llama.cpp, LM Studio, vLLM, and Docker Model Runner; LocalDeploy does not provide
cloud inference.

Use `README.md` for supported operator behavior, `SECURITY.md` before changing
network exposure, and the focused files under `docs/` for API, UI, CLI,
packaging, and deployment details.

See "Lifecycle boundaries" in `docs/ARCHITECTURE.md` for runtime ownership and recovery
boundaries.

## Commands

Development:

```powershell
python -m pip install -e . --group dev
.\scripts\start.ps1 -Foreground
python -m ruff check .
pytest -q
python scripts\egress_selftest.py
```

The stable cross-platform launchers are `run.bat` and `run.ps1` on Windows,
`run.command` on macOS, and `run.sh` on Linux. Keep `scripts/start.ps1` and
`scripts/start.sh` as the lower-level lifecycle implementation. The web UI is a
React app in `ui/` (Vite, TypeScript, Tailwind, assistant-ui). Its build output
in `localdeploy/web/` is committed, so running LocalDeploy needs no Node: after
changing `ui/`, run `npm ci && npm run build` in `ui/` and commit both.

Packaging and release workflows are documented in `docs/PACKAGING.md`; do not
build installers, publish packages/images, or create releases unless explicitly
requested.

## Architecture and Safety Boundaries

- `localdeploy/` contains package behavior and the bundled web frontend.
- Each fact has one owner, listed in "One owner for each fact" in
  `docs/ARCHITECTURE.md`: read GPUs, memory, processes and local ports from
  `localdeploy.machine`, find the gateway through `localdeploy.discovery`, and keep
  files under `app_home()`. Extend the owner instead of probing, guessing port 8000
  or building a path from `__file__` elsewhere; tests fail when a module does.
- When a fix would name one model, card, program or client in a condition, first look
  for the general rule behind it and propose that.
- `api_server.py` is the ASGI application; root companion modules are shipped
  console utilities.
- `scripts/` owns launch, stop, smoke, install, and egress validation workflows.
- `packaging/` owns desktop build specifications and installers.
- Keep OpenAI-compatible routes compatible with their documented request/response
  shapes and keep native lifecycle operations separate.
- Other programs are written against the answers under "Stable for other programs" in
  `docs/API_OPTIONS.md`. Keep them, or keep the old field or path for two releases;
  `tests/test_client_contract.py` checks each one.
- What an agent sends is checked with the agent: record what the installed Claude Code or
  Codex really sends before changing how its requests are passed on.
- Tool calls may be returned to clients but must never be executed by LocalDeploy.
- Backend runtime URLs must remain loopback-only. Do not weaken URL validation,
  bind publicly, or imply that `API_TOKEN` is full internet-grade authentication.
- Preserve `OFFLINE=true`, redaction, and no-telemetry behavior. A request to the
  internet goes through `localdeploy/internet.py`, one to a program on this computer
  through `localdeploy/machine/loopback.py`; `tests/test_requests.py` finds any other.
  Make every new outbound request explicit and cover it in the egress self-test.
- Do not commit `.env`, `config.json`, model data, benchmark state, local runtime
  paths, build outputs (except the web UI's build in `localdeploy/web/`), or
  credentials.

## Change Style

- Inspect hardware/runtime detection and existing adapters before adding a new
  branch or provider.
- Make the smallest coherent change and keep platform-specific behavior isolated.
- Diagnose readiness, ports, logs, subprocess output, and runtime responses before
  retrying or changing orchestration.
- Treat packaging, installers, model deletion, process control, and network
  exposure as high-impact surfaces.

## React UI

- Reuse the semantic theme tokens in `ui/src/styles.css`, the UI components in
  `ui/src/components/`, and Radix for dialogs and tabs. Keep one clear primary
  action per task. Keep model identity, quant, context, and estimated or measured
  memory and speed visible where users make decisions.
- Give loading, empty, offline, unauthorized, and failed requests distinct
  treatments. Offer a next action when the view is empty and a retry where a
  failed operation can be repeated. Keep running jobs reachable through Activity.
- Use TanStack Query for gateway data and `ui/src/lib/api.ts` for HTTP and SSE.
  Keep expensive pages split by route. Add a UI dependency when it replaces
  duplicated behavior or addresses a measured problem.
- Use named native controls and Radix's keyboard interactions. Test keyboard
  focus, long paths and model IDs, 320-pixel widths, light and dark themes, and
  reduced motion. Aim for WCAG 2.2 AA and check important flows with Playwright.

References: [React component and state design](https://react.dev/learn/thinking-in-react),
[Vercel web interface guidelines](https://github.com/vercel-labs/web-interface-guidelines),
[WCAG 2.2](https://www.w3.org/TR/WCAG22/), and
[Playwright accessibility testing](https://playwright.dev/docs/accessibility-testing).
For performance, use the client-side guidance in
[Vercel React best practices](https://github.com/vercel-labs/agent-skills/blob/main/skills/react-best-practices/SKILL.md)
as it applies to this Vite app.

## Verification

- Documentation or guidance only: verify referenced paths and run
  `git diff --check`; application tests are not required.
- Python behavior: run the focused test, then `pytest -q`.
- Python quality: run `python -m ruff check .`.
- Network/offline behavior: run `python scripts\egress_selftest.py`.
- Frontend changes: `npm run build` in `ui/` (it typechecks first), then
  `pytest tests/test_ui_playwright.py`.
- Packaging, Docker, and platform launcher changes: run only the affected smoke
  lane and report unavailable platforms explicitly.

Never claim a check ran unless its output was observed.

## Git and Handoff

- Preserve unrelated changes and keep commits focused.
- Use the configured repository-owner identity.
- The repository owner is the only author and contributor. Never add an
  assistant, AI tool or bot as author, committer or co-author, and never add
  co-author trailers, session links, "Generated with" lines or other tool
  attribution to commits, branches, tags, pull requests (titles, descriptions,
  comments), release notes, code comments or docs. Naming a tool the product
  integrates with is fine; crediting a tool for the work is not.
- Finish with what changed, what was verified, what was skipped, and remaining
  privacy, compatibility, or release risk.


## Install and run contract

- Keep `run.bat`, `run.ps1`, `run.command`, and `run.sh` as the stable
  user entry points. They must keep the same `run`, `doctor`, `repair`,
  `docker`, `logs`, and `stop` actions where the application supports them.
- Keep shared install mechanics in `scripts/install-utils.ps1` and
  `scripts/install-utils.sh`. Preserve idempotent reruns, bounded transient
  retries, install locking, disk checks, user state, and `.setup/install.log`.
- Verify launcher changes with PowerShell parsing, `bash -n` and
  `shellcheck --severity=error run.sh run.command`,
  `powershell -NoProfile -File scripts\test-launcher-helpers.ps1` (the helpers
  under Windows PowerShell 5.1), and `docker compose config`. Do not run the
  full application test suite unless the change affects application behavior.
