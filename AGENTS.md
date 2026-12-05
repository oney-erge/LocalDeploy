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

See `docs/STATE_MACHINES.md` for runtime ownership and recovery boundaries.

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
- `api_server.py` is the ASGI application; root companion modules are shipped
  console utilities.
- `scripts/` owns launch, stop, smoke, install, and egress validation workflows.
- `packaging/` owns desktop build specifications and installers.
- Keep OpenAI-compatible routes compatible with their documented request/response
  shapes and keep native lifecycle operations separate.
- Tool calls may be returned to clients but must never be executed by LocalDeploy.
- Backend runtime URLs must remain loopback-only. Do not weaken URL validation,
  bind publicly, or imply that `API_TOKEN` is full internet-grade authentication.
- Preserve `OFFLINE=true`, redaction, and no-telemetry behavior. Make every new
  outbound request explicit and cover it in the egress self-test.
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

## React UI design and release discipline

Before changing UI, read `docs/UX_RELEASE_AUDIT.md` for launch-critical flows and
regression cases. Consult the upstream [React best practices](https://github.com/vercel-labs/agent-skills/tree/main/skills/react-best-practices),
[Web Interface Guidelines](https://github.com/vercel-labs/agent-skills/tree/main/skills/web-design-guidelines)
and [assistant-ui runtime guidance](https://www.assistant-ui.com/docs/runtimes/custom/local-runtime)
when relevant. They are development references, not runtime dependencies; do not
introduce cloud services or automatically install unreviewed skills.

- Keep the UI a local-first desktop control center, not a marketing landing page.
  Use the existing semantic Tailwind tokens, Radix primitives, shared components,
  and a restrained accent; do not mix competing component systems.
- Make hardware, fit, model state, and the next meaningful action visually clear.
  Distinguish estimated, measured, unknown, and stale values. Never use color alone.
- Design the empty, loading, disconnected, offline, unauthorized, failure, partial
  success, cancellation, and retry states before treating a flow as complete.
- Show download size, destination, likely placement, context and consequences
  before starting a costly operation. Keep advanced options discoverable without
  making them mandatory. Destructive actions require specific confirmation.
- Keep jobs discoverable across navigation and reload; prevent duplicate actions
  while active, expose cancellation errors and allow deliberate retry after failure.
- Use TanStack Query for remote state, local state for ephemeral UI, typed API
  adapters, and abortable streams with explicit completion/error handling.
  Validate against the exact input snapshot before enabling a consequential action.
- Meet WCAG 2.2 AA contrast and keyboard requirements; support reduced motion,
  visible focus, descriptive accessible names, zoom and narrow layouts. Test both
  themes. Use tabular numbers and consistent units for hardware and timings.
- Verify meaningful interactions in Playwright (not just page loads). Cover real
  packaged assets, a clean installation and failure paths. Do not claim GPU/model
  behavior based only on mocked responses. Build from source and commit matching
  assets per the frontend build contract.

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
- Use the `native-app-delivery` Codex skill when changing first-run setup,
  repair, Docker, or launcher behavior. That is an internal workflow name and
  must not appear in product copy or the public README.
- Keep shared install mechanics in `scripts/install-utils.ps1` and
  `scripts/install-utils.sh`. Preserve idempotent reruns, bounded transient
  retries, install locking, disk checks, user state, and `.setup/install.log`.
- Verify launcher changes with PowerShell parsing, `bash -n`, the focused
  delivery audit, and `docker compose config`. Do not run the full application
  test suite unless the change affects application behavior.
