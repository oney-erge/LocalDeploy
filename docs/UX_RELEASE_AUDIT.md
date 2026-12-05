# React UI pre-launch audit

Source snapshot: `0dc5ca1c58cde16b9dfa8e823fb024dd13afbb28` on `agent/react-ui`.
This is a source and committed-screenshot audit, not a live browser test or
release certification. Recheck each finding against the current branch before
editing. The screenshots use fixtures, not actual model performance.

## Release blockers to fix and reproduce

| Priority | Location | Finding and acceptance criterion |
| --- | --- | --- |
| P0 | `ui/src/pages/Home.tsx` Onboarding | Displays only `gpus[0]`. The Home screenshot identifies a 2 GB AMD iGPU while its memory bar reports 31.3 GB VRAM. Display the scheduler-selected inference device or all devices and clearly identify the budget's scope. Test mixed iGPU/discrete GPU, multi-GPU, Apple unified memory and CPU-only. |
| P0 | `ui/src/pages/Run.tsx` Manifests | Editing manifest text does not invalidate a successful compatibility check. Recreate uses the current parsed text with the previous response's approval. Bind validation to the exact payload (including in-flight edits), disable recreate until that snapshot is validated, and preserve server-side revalidation. Test valid A, edit to B, invalid JSON, and late response for A. |
| P0 | `ui/src/pages/Home.tsx` PickBest | Starts a download/deployment directly, without an upfront size/disk/placement review or explicit in-flight job lock. Recommend first; show model/quant, download size, disk, RAM/VRAM, context and engine; then confirm. Prevent duplicate starts and explicitly confirm alias replacement. Test offline, low disk and repeat clicks. |
| P1 | `ui/src/components/common.tsx` JobView | Completion notification uses a boolean that survives changes to jobId on the same component. A second job can finish without calling onDone or invalidating queries. Track by job ID or key the component, call completion once per job, and test two consecutive checks. Cancel currently returns an unhandled promise; surface failure and disable during cancellation. |
| P1 | `ui/src/pages/Discover.tsx` GetAndRun / `ui/src/pages/Run.tsx` wizard | Button remains disabled after a terminal job because it is disabled whenever jobId exists. Offer deliberate retry after failure/cancel and meaningful follow-up actions on success. Do not restart a completed download implicitly. |
| P1 | `ui/src/pages/Home.tsx` Doctor and onboarding | Failed doctor query can also say "No problems found"; failed hardware query can imply no GPU; failed names query can imply first run. Distinguish unavailable/error/empty/loading and provide retry. |
| P1 | `ui/src/lib/api.ts` and `ui/src/pages/Benchmark.tsx` | Duplicate SSE parsing splits only on LF-LF; CRLF, multiple data lines, truncation, UTF-8 chunk boundaries, and completion need explicit handling. Implement a shared tested decoder; chat must differentiate DONE, abort, error and premature EOF, including cleanup of reader. Handle 401 consistently on streams. |
| P1 | `ui/src/lib/api.ts` | When localStorage is blocked, setToken discards the value even though its comment promises a page-only fallback. Add in-memory fallback and account for reload in TokenDialog; never log or persist tokens beyond the documented choice. A malformed 2xx JSON payload must not silently return null as T. |
| P1 | `ui/src/pages/Benchmark.tsx` | History save swallows errors, and partial results can be saved without a run_end marker. Show save failure, label incomplete results accurately and provide retry/export. Define lifecycle on navigation or refresh. |
| P1 | `ui/src/styles.css` | Dark primary white text on #5b8cff is 3.16:1; light success #1f9d55 and warning #c27c0e on white are 3.49:1 and 3.40:1. These fail 4.5:1 for ordinary text. Use contrasting foreground/background pairs, test actual badge composites, all button states and both themes. |
| P1 | `ui/package.json` | Declares npm run lint but no direct ESLint dependency or config in the branch diff. Make lint a reproducible supported command (or remove the misleading script). Add accessibility checks. |
| P1 | Job lifecycle across pages | Docs say users can leave a job and return. Several job IDs live only in page-local state. Check backend job-list API and build a persistent activity surface with recovery after navigation and reload, including progress, logs, cancel and retry. |
| P1 | `ui/src/pages/Home.tsx` / example configuration | Home screenshot shows missing default model, enabled missing profiles and conflicting engine ports on first run. Distinguish example profiles from an actual clean user install. Ensure a clean install starts in a guided setup state, not an alarming error wall; keep genuine Doctor faults actionable. |

P0 denotes a recommended launch gate, not a claim of an exploited security
issue. P1 denotes high-priority correctness and UX. Some backend safeguards
may mitigate UI issues; confirm with actual end-to-end tests.

## Design direction: a local AI control center

Keep React/Vite, TypeScript, Tailwind semantic tokens, Radix, TanStack Query,
Recharts, Lucide and assistant-ui. No wholesale framework migration. Keep
offline assets, loopback-only runtime URLs and existing security boundaries.

- **Home:** lead with hardware (selected GPU, capacity/free budget, RAM,
  disk, engine readiness), then one clear first-run action. Show a concise
  setup stepper; collapse routine Doctor details under status. On success
  expose Chat, Benchmark and Connect actions. For running models show an
  explicit state and measured throughput/first-token latency when available.
- **Discover:** make model fit a first-class comparison table/card, not tiny
  metadata. Expose context, quant, estimated GPU/RAM, download size,
  installed status, engine, evidence source and confidence. Use a single
  responsive grid; avoid a large blank panel when there is only one result.
  Put search and recommendation controls near one another.
- **Library/Run:** clearly distinguish model files, deployments, runtime
  processes and API aliases; explain disk vs RAM vs VRAM. Delete preview
  names dependencies, reclaimable bytes and consequences. Use the shared
  accessible dialog instead of native confirm where practical.
- **Chat:** keep assistant-ui; identify loaded vs cold vs streaming states,
  show generation metrics next to each response, expose Stop and retry,
  make settings collapsible, support narrow viewports. Keep tool calls
  view-only. Verify attachments, invalid settings, model switching and
  history behavior. Do not introduce assistant-cloud.
- **Benchmark:** prioritize comparable metrics, identical prompts/settings,
  measured vs estimated values, sample counts, and a clear incomplete state.
  Use tabular numbers. Export meaningful reports with provenance.
- **Clients:** show verified endpoint/model names and a clear copy/test flow.
  Preview config changes and backup; never imply a client is connected until
  verified.
- **All pages:** compact, coherent type/spacing, restrained blue accent,
  useful empty states with next action, accessible focus/contrast, keyboard
  navigation, reduced motion, no ornamental gradients or gratuitous motion.
  Provide mobile access to connection status and theme, not desktop only.

## Tools and guidance

Existing dependencies already cover the main UI needs. Do not add a second
component library or state manager merely for appearance. Evaluate these only
where they solve a demonstrated gap:

- Vercel [React best practices](https://github.com/vercel-labs/agent-skills/tree/main/skills/react-best-practices)
  and [Web Interface Guidelines](https://github.com/vercel-labs/agent-skills/tree/main/skills/web-design-guidelines):
  use applicable client-side rules, not Next.js-only rules.
- [assistant-ui runtime guidance](https://www.assistant-ui.com/docs/runtimes/custom/local-runtime):
  keep the current adapter local; validate cancellation and streaming.
- [Playwright accessibility testing](https://playwright.dev/docs/accessibility-testing):
  consider axe-core in the existing browser suite; automated checks do not
  substitute for manual keyboard and screen-reader tests.
- [TanStack Virtual](https://tanstack.com/virtual/latest): only if a measured
  large catalog or library renders slowly.
- Use an ESLint/TypeScript lint configuration and JSX accessibility rules;
  keep build and source checks separate from packaged runtime dependencies.
- Consider an SSE parser or a small shared spec-compliant decoder, backed by
  chunked-stream unit tests; avoid redundant streaming adapters.

## Verification and release gate

Existing Playwright tests exercise the real gateway with mocked remote catalogs,
model answers and jobs. Keep them, and add adverse-path tests for the findings.
Do not conflate fixture success with real GPU/inference success.

1. Fresh checkout: `npm ci && npm run build` in `ui/`. Verify generated
   assets, Python package wheel, installed /ui entry point, all lazy routes,
   and absence of unexpected outbound connections.
2. Run `pytest tests/test_ui_playwright.py -v`, full `pytest -q`,
   `python -m ruff check .`, `python scripts/egress_selftest.py`, and
   `git diff --check`. Fail the browser CI lane if Chromium is unavailable
   rather than treating a skipped browser suite as evidence.
3. Browser matrix: 1440x900, 1280x720, 390x844; light/dark, keyboard-only,
   200% zoom, reduced motion, long model names and long code blocks.
4. First run: no engines, no models, no internet; then engine install,
   recommendation review, explicit download, progress, cancel/retry,
   deploy, chat, benchmark, client config, stop, delete preview and deletion.
   Test network interruption, low disk, busy GPU, stale token, port collision,
   failed engine, navigation/reload during jobs.
5. Real supported systems: Windows NVIDIA, AMD/Intel where supported,
   Linux NVIDIA/CPU, macOS Apple Silicon. Use small real models first;
   verify fit, actual placement, streaming, cancellation and unload.
   Record unsupported/unverified combinations rather than promising support.
6. Regenerate screenshots and demo from the final candidate. Use a coherent
   real-world workflow with actual measured values (or label fixtures).
   Update README/installation/architecture descriptions, remove stale
   screenshot references, and check release artifact install instructions.
   Do not publish until the user approves.

The audit did not execute the app or modify its generated frontend assets.
Implementation should be done on a branch with a build/test-capable checkout.
