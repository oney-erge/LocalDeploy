import { useEffect, useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip as ChartTooltip, XAxis, YAxis } from "recharts";
import { Link } from "react-router";
import { Play, Square, Trash2 } from "lucide-react";
import { api, ok, postEventStream, type DeploymentsResponse, type Job } from "../lib/api";
import { ago, tps } from "../lib/format";
import { Badge, Button, Card, CardTitle, Field, Input, Select, Spinner, Tabs, Textarea } from "../components/ui";
import { Empty, ErrorNote, JobView, PageHeader } from "../components/common";
import { Estimates } from "./Estimates";

type Pack = { id: string; label: string; description: string; categories: string[]; test_count: number };

type TestResult = {
  profile: string;
  name: string;
  category: string;
  accuracy: number;
  passed?: boolean;
  elapsed_seconds?: number;  // what /benchmark/run sends for each test
  approx_tokens_per_second?: number | null;
  error?: string | null;
};

type ProfileSummary = { profile: string; tests: number; passed: number; avg_accuracy: number; avg_latency_seconds?: number; mean_tokens_per_second?: number };

type SavedRun = { id: string; label?: string; started_at?: number; pack?: string; tests: TestResult[]; summary?: ProfileSummary[] };

function Suites() {
  const queryClient = useQueryClient();
  const packs = useQuery({ queryKey: ["packs"], queryFn: () => api.get<{ packs: Pack[] }>("/benchmark/packs") });
  const profiles = useQuery({ queryKey: ["profiles"], queryFn: () => api.get<{ profiles: Record<string, { enabled?: boolean; backend?: string }> }>("/profiles") });
  const history = useQuery({ queryKey: ["bench-history"], queryFn: () => api.get<{ runs: SavedRun[] }>("/benchmark/history") });
  // Names from Get & run (local/chat) are models too; a new user has those and no profiles.
  const models = useQuery({ queryKey: ["models"], queryFn: () => api.get<{ data: Array<{ id: string; localdeploy?: { kind?: string } }> }>("/v1/models") });
  const [pack, setPack] = useState("");
  const [selected, setSelected] = useState<string[]>([]);
  const [repetitions, setRepetitions] = useState(1);
  const [results, setResults] = useState<TestResult[]>([]);
  const [summary, setSummary] = useState<ProfileSummary[]>([]);
  const [status, setStatus] = useState<string>("");
  const [error, setError] = useState<unknown>(null);
  const [controller, setController] = useState<AbortController | null>(null);
  useEffect(() => () => controller?.abort(), [controller]);
  const profileNames = Object.entries(profiles.data?.profiles || {}).filter(([, p]) => p.enabled && p.backend !== "decision").map(([name]) => name);
  const chatNames = (models.data?.data || []).filter((m) => m.localdeploy?.kind === "chat" && !(m.id in (profiles.data?.profiles || {}))).map((m) => m.id);
  const enabled = [...profileNames, ...chatNames];
  const removeRun = useMutation({
    mutationFn: (id: string) => api.post<{ success: boolean; error?: string }>("/benchmark/history/delete", { id }).then(ok),
    onSettled: () => queryClient.invalidateQueries({ queryKey: ["bench-history"] }),
  });
  const saveRun = useMutation({
    mutationFn: (run: SavedRun) => api.post<{ success: boolean; error?: string }>("/benchmark/history/save", { run }).then(ok),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ["bench-history"] }),
  });

  async function run() {
    const abort = new AbortController();
    setController(abort);
    setResults([]);
    setSummary([]);
    setError(null);
    setStatus("Starting…");
    const started = Date.now() / 1000;
    const collected: TestResult[] = [];
    const summaries: ProfileSummary[] = [];
    let elapsed: number | undefined;
    let abortedProfile: string | undefined;
    try {
      const body = { profiles: selected.length ? selected : undefined, pack: pack || undefined, repetitions };
      for await (const data of postEventStream("/benchmark/run", body, abort.signal)) {
        if (data.trim() === "[DONE]") break;
        const event = JSON.parse(data);
        if (event.event === "run_start") setStatus(`Running ${event.test_count} tests on ${event.profiles.length} model(s)…`);
        else if (event.event === "profile_start") setStatus(`Testing ${event.profile}…`);
        else if (event.event === "deploy_start") setStatus(`Loading ${event.profile}…`);
        else if (event.event === "test_result") {
          collected.push(event as TestResult);
          setResults([...collected]);
        } else if (event.event === "profile_end") {
          summaries.push({ profile: event.profile, ...event.summary });
          setSummary([...summaries]);
        } else if (event.event === "error") throw new Error(event.error || "The benchmark failed.");
        else if (event.event === "profile_aborted") abortedProfile = event.error || event.reason || "A model did not finish its tests.";
        else if (event.event === "run_end") elapsed = event.elapsed_seconds;
      }
      if (abortedProfile) throw new Error(abortedProfile);
      if (elapsed === undefined) throw new Error("The benchmark ended before all models finished.");
      setStatus(`Done in ${Math.round(elapsed)} s.`);
      if (collected.length) {
        saveRun.mutate({ id: `run-${Date.now()}`, label: pack || "all tests", started_at: started, pack, tests: collected, summary: summaries });
      }
    } catch (e) {
      if (abort.signal.aborted) setStatus("Stopped before completion.");
      else {
        setStatus("Incomplete run. The results below were not saved.");
        setError(e);
      }
    } finally {
      setController(null);
    }
  }

  const board = useMemo(() => [...summary].sort((a, b) => b.avg_accuracy - a.avg_accuracy || (b.mean_tokens_per_second ?? 0) - (a.mean_tokens_per_second ?? 0)), [summary]);
  return (
    <div className="flex flex-col gap-5">
      <Card>
        <CardTitle title="Graded test suites" hint="Each model answers the same questions (planning, classification, code, math, JSON) and every answer is graded. Models load one at a time." />
        <div className="flex flex-wrap items-end gap-3">
          <Field label="Suite">
            <Select value={pack} onChange={(e) => setPack(e.target.value)}>
              <option value="">Every test</option>
              {(packs.data?.packs || []).map((p) => (
                <option key={p.id} value={p.id}>
                  {p.label} ({p.test_count})
                </option>
              ))}
            </Select>
          </Field>
          <Field label="Repeat">
            <Input type="number" min={1} max={10} value={repetitions} onChange={(e) => setRepetitions(Number(e.target.value) || 1)} className="w-20" />
          </Field>
          {controller ? (
            <Button onClick={() => controller.abort()}>
              <Square className="h-4 w-4" aria-hidden /> Stop
            </Button>
          ) : (
            <Button variant="primary" onClick={run}>
              <Play className="h-4 w-4" aria-hidden /> Run
            </Button>
          )}
        </div>
        <fieldset className="mt-3 flex flex-wrap gap-x-4 gap-y-1 text-sm">
          <legend className="mb-1 font-medium">Models (none ticked: all of them)</legend>
          {enabled.length === 0 && !models.isPending && !profiles.isPending && (
            <p className="text-muted">No models yet. <Link className="text-accent underline" to="/discover">Get one on Discover</Link> first.</p>
          )}
          {enabled.map((name) => (
            <label key={name} className="inline-flex items-center gap-1.5">
              <input type="checkbox" checked={selected.includes(name)} onChange={(e) => setSelected(e.target.checked ? [...selected, name] : selected.filter((s) => s !== name))} />
              {name}
            </label>
          ))}
        </fieldset>
        {pack && <p className="mt-2 text-sm text-muted">{packs.data?.packs.find((p) => p.id === pack)?.description}</p>}
        {status && <p className="mt-3 text-sm" role="status">{status}</p>}
        <ErrorNote className="mt-2" error={error} />
      </Card>
      {board.length > 0 && (
        <Card>
          <CardTitle title="Leaderboard" hint="Average grade, then speed." />
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={board.map((b) => ({ name: b.profile, score: Math.round(b.avg_accuracy * 100) }))} margin={{ left: -20, right: 8, top: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--color-line)" />
                <XAxis dataKey="name" tick={{ fontSize: 11, fill: "var(--color-muted)" }} />
                <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 11, fill: "var(--color-muted)" }} />
                <ChartTooltip contentStyle={{ background: "var(--color-panel)", border: "1px solid var(--color-line)", fontSize: 12 }} />
                <Bar dataKey="score" fill="#2f6df6" radius={[4, 4, 0, 0]} isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="mt-3 overflow-x-auto">
          <table className="w-full text-sm tabular-nums" data-testid="leaderboard">
            <caption className="sr-only">Leaderboard</caption>
            <thead className="text-left text-xs text-muted">
              <tr>
                <th className="py-1 font-medium">Model</th>
                <th className="font-medium">Grade</th>
                <th className="font-medium">Passed</th>
                <th className="font-medium">Speed</th>
                <th className="font-medium">Time per test</th>
              </tr>
            </thead>
            <tbody>
              {board.map((b) => (
                <tr key={b.profile} className="border-t border-line">
                  <td className="py-1.5 font-medium">{b.profile}</td>
                  <td>{Math.round(b.avg_accuracy * 100)}%</td>
                  <td>
                    {b.passed}/{b.tests}
                  </td>
                  <td>{tps(b.mean_tokens_per_second)}</td>
                  <td>{b.avg_latency_seconds ? `${b.avg_latency_seconds.toFixed(1)} s` : "–"}</td>
                </tr>
              ))}
            </tbody>
          </table>
          </div>
        </Card>
      )}
      {results.length > 0 && (
        <Card>
          <CardTitle title="Answers" />
          <div className="max-h-96 overflow-y-auto">
            <table className="w-full text-sm">
              <caption className="sr-only">Test results</caption>
              <thead className="sticky top-0 bg-panel text-left text-xs text-muted">
                <tr>
                  <th className="py-1 font-medium">Model</th>
                  <th className="font-medium">Test</th>
                  <th className="font-medium">Grade</th>
                  <th className="font-medium">Time</th>
                </tr>
              </thead>
              <tbody>
                {results.map((r, i) => (
                  <tr key={`${r.profile}-${r.name}-${i}`} className="border-t border-line">
                    <td className="py-1">{r.profile}</td>
                    <td>
                      {r.name} <span className="text-xs text-muted">{r.category}</span>
                    </td>
                    <td>{r.error ? <Badge tone="bad" title={r.error}>error</Badge> : <Badge tone={r.accuracy >= 0.8 ? "good" : r.accuracy >= 0.4 ? "warn" : "bad"}>{Math.round(r.accuracy * 100)}%</Badge>}</td>
                    <td>{r.elapsed_seconds ? `${r.elapsed_seconds.toFixed(1)} s` : "–"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}
      <Card>
        <CardTitle title="History" hint="Earlier runs on this machine (reports/benchmark-history)." />
        <ErrorNote error={removeRun.error || history.error} />
        {saveRun.isError && (
          <div className="mb-2 flex flex-col gap-2">
            <ErrorNote error={`Could not save the latest run. ${saveRun.error.message}`} />
            <Button className="self-start" onClick={() => saveRun.mutate(saveRun.variables!)}>Retry saving run</Button>
          </div>
        )}
        {saveRun.isPending && <Spinner label="Saving run…" />}
        {history.isPending ? <Spinner label="Loading history…" /> : history.isError ? (
          <Button className="mt-2" onClick={() => history.refetch()}>Retry loading history</Button>
        ) : (history.data?.runs || []).length === 0 ? (
          <Empty>No saved runs yet.</Empty>
        ) : (
          <ul className="flex flex-col gap-1.5" data-testid="history">
            {(history.data?.runs || []).map((r) => {
              const best = [...(r.summary || [])].sort((a, b) => b.avg_accuracy - a.avg_accuracy)[0];
              return (
                <li key={r.id} className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-line px-3 py-1.5 text-sm">
                  <span>
                    {r.label || r.id} · {r.tests?.length || 0} answers · {ago(r.started_at)}
                    {best && ` · best: ${best.profile} ${Math.round(best.avg_accuracy * 100)}%`}
                  </span>
                  <Button size="sm" variant="ghost" aria-label={`Delete run ${r.id}`} onClick={() => removeRun.mutate(r.id)}>
                    <Trash2 className="h-3.5 w-3.5" aria-hidden />
                  </Button>
                </li>
              );
            })}
          </ul>
        )}
      </Card>
    </div>
  );
}

/** "local/chat (llamacpp-smollm2-…)": the names people chose first; the deployment id alone means little to them. */
function deploymentLabel(data: DeploymentsResponse | undefined, id: string): string {
  const names = Object.entries(data?.names || {}).filter(([, target]) => target === id).map(([name]) => name);
  return names.length ? `${names.join(", ")} (${id})` : id;
}

function DeploymentPicker({ value, onChange, label, kind = "chat" }: { value: string; onChange: (v: string) => void; label: string; kind?: string }) {
  const deps = useQuery({ queryKey: ["deployments"], queryFn: () => api.get<DeploymentsResponse>("/hub/deployments") });
  return (
    <Field label={label}>
      <Select value={value} onChange={(e) => onChange(e.target.value)} required>
        <option value="">Choose…</option>
        {(deps.data?.deployments || [])
          .filter((d) => d.enabled !== false && (kind === "any" || d.kind === kind))
          .map((d) => (
            <option key={d.id} value={d.id}>
              {deploymentLabel(deps.data, d.id)}
            </option>
          ))}
      </Select>
    </Field>
  );
}

type QuickResult = { decode_tps?: number; prefill_tps?: number; ttft_s?: number; quality?: number; items_per_s?: number };

function QuickCheck() {
  const [dep, setDep] = useState("");
  const [jobId, setJobId] = useState<string | null>(null);
  const [result, setResult] = useState<QuickResult | null>(null);
  const start = useMutation({
    mutationFn: () => api.post<{ success: boolean; error?: string; job: { id: string } }>(`/hub/quickcheck/${encodeURIComponent(dep)}`).then(ok),
    onSuccess: (data) => {
      setResult(null);
      setJobId(data.job.id);
    },
  });
  return (
    <Card>
      <CardTitle title="Quick check" hint="About a minute: generation and prompt-reading speed on a fresh prompt, and five graded questions. The result shows on the model's cards." />
      <div className="flex flex-wrap items-end gap-2">
        <DeploymentPicker value={dep} onChange={setDep} label="Deployment" kind="any" />
        <Button variant="primary" disabled={!dep} busy={start.isPending} onClick={() => start.mutate()}>
          Check
        </Button>
      </div>
      <ErrorNote className="mt-2" error={start.error} />
      {jobId && (
        <div className="mt-3">
          <JobView jobId={jobId} onDone={(job: Job) => setResult((job.result as QuickResult) || null)} />
        </div>
      )}
      {result && (
        <dl className="mt-3 grid grid-cols-2 gap-3 sm:grid-cols-4" data-testid="quickcheck-result">
          {result.items_per_s !== undefined ? (
            <div>
              <dt className="text-xs text-muted">Throughput</dt>
              <dd className="text-lg font-semibold">{result.items_per_s} items/s</dd>
            </div>
          ) : (
            <>
              <div>
                <dt className="text-xs text-muted">Generating</dt>
                <dd className="text-lg font-semibold">{tps(result.decode_tps)}</dd>
              </div>
              <div>
                <dt className="text-xs text-muted">Reading the prompt</dt>
                <dd className="text-lg font-semibold">{tps(result.prefill_tps)}</dd>
              </div>
              <div>
                <dt className="text-xs text-muted">First token</dt>
                <dd className="text-lg font-semibold">{result.ttft_s !== undefined ? `${result.ttft_s} s` : "–"}</dd>
              </div>
              <div>
                <dt className="text-xs text-muted">Quality</dt>
                <dd className="text-lg font-semibold">{result.quality !== undefined ? `${Math.round(result.quality * 100)}%` : "–"}</dd>
              </div>
            </>
          )}
        </dl>
      )}
    </Card>
  );
}

type CompareResult = { summary: Array<{ deployment: string; score: number | null; avg_seconds: number }>; prompts: string[]; results: Record<string, { answers: string[] }> };

function Compare() {
  const deps = useQuery({ queryKey: ["deployments"], queryFn: () => api.get<DeploymentsResponse>("/hub/deployments") });
  const [chosen, setChosen] = useState<string[]>([]);
  const [prompts, setPrompts] = useState("");
  const [jobId, setJobId] = useState<string | null>(null);
  const [result, setResult] = useState<CompareResult | null>(null);
  const start = useMutation({
    mutationFn: () =>
      api
        .post<{ success: boolean; error?: string; job: { id: string } }>("/hub/compare", {
          deployments: chosen,
          prompts: prompts.trim() ? prompts.split("\n").map((p) => p.trim()).filter(Boolean) : undefined,
        })
        .then(ok),
    onSuccess: (data) => {
      setResult(null);
      setJobId(data.job.id);
    },
  });
  return (
    <Card>
      <CardTitle title="Compare" hint="The same prompts on two or more deployments, side by side. Without your own prompts, graded benchmark questions are used and scored." />
      <fieldset className="flex flex-wrap gap-x-4 gap-y-1 text-sm">
        <legend className="mb-1 font-medium">Deployments</legend>
        {(deps.data?.deployments || [])
          .filter((d) => d.kind === "chat" && d.enabled !== false)
          .map((d) => (
            <label key={d.id} className="inline-flex items-center gap-1.5">
              <input type="checkbox" checked={chosen.includes(d.id)} onChange={(e) => setChosen(e.target.checked ? [...chosen, d.id] : chosen.filter((c) => c !== d.id))} />
              {deploymentLabel(deps.data, d.id)}
            </label>
          ))}
      </fieldset>
      <Field label="Your prompts, one per line (optional)" className="mt-3">
        <Textarea rows={3} value={prompts} onChange={(e) => setPrompts(e.target.value)} />
      </Field>
      <Button className="mt-3" variant="primary" disabled={chosen.length < 2} busy={start.isPending} onClick={() => start.mutate()}>
        Compare {chosen.length || ""}
      </Button>
      <ErrorNote className="mt-2" error={start.error} />
      {jobId && (
        <div className="mt-3">
          <JobView jobId={jobId} onDone={(job: Job) => setResult((job.result as CompareResult) || null)} />
        </div>
      )}
      {result && (
        <div className="mt-3 overflow-x-auto" data-testid="compare-result">
          <table className="w-full text-sm">
            <caption className="sr-only">Comparison</caption>
            <thead className="text-left text-xs text-muted">
              <tr>
                <th className="py-1 font-medium">Prompt</th>
                {result.summary.map((s) => (
                  <th key={s.deployment} className="font-medium">
                    {deploymentLabel(deps.data, s.deployment)}
                    <span className="block font-normal">
                      {s.score !== null ? `${Math.round(s.score * 100)}% · ` : ""}
                      {s.avg_seconds} s each
                    </span>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {result.prompts.map((prompt, i) => (
                <tr key={i} className="border-t border-line align-top">
                  <td className="max-w-xs py-2 pr-2 text-xs text-muted">{prompt}</td>
                  {result.summary.map((s) => (
                    <td key={s.deployment} className="max-w-md py-2 pr-2 text-xs whitespace-pre-wrap">
                      {result.results[s.deployment]?.answers[i]}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Card>
  );
}

type QualityReport = { reference_score: number; candidate_score: number; score_delta: number; same_answers: number; tests: number; note: string; report_path?: string };

function Quality() {
  const [reference, setReference] = useState("");
  const [candidate, setCandidate] = useState("");
  const [jobId, setJobId] = useState<string | null>(null);
  const [report, setReport] = useState<QualityReport | null>(null);
  const start = useMutation({
    mutationFn: () => api.post<{ success: boolean; error?: string; job: { id: string } }>("/hub/quality", { reference, candidate }).then(ok),
    onSuccess: (data) => {
      setReport(null);
      setJobId(data.job.id);
    },
  });
  return (
    <Card>
      <CardTitle title="How much does this quant lose?" hint="Runs graded questions on a quantized model and on a reference (the original BF16 weights through Afterimage, or any other deployment) and compares the answers." />
      <div className="flex flex-wrap items-end gap-2">
        <DeploymentPicker value={reference} onChange={setReference} label="Reference" />
        <DeploymentPicker value={candidate} onChange={setCandidate} label="Candidate" />
        <Button variant="primary" disabled={!reference || !candidate} busy={start.isPending} onClick={() => start.mutate()}>
          Compare quality
        </Button>
      </div>
      <ErrorNote className="mt-2" error={start.error} />
      {jobId && (
        <div className="mt-3">
          <JobView jobId={jobId} onDone={(job: Job) => setReport((job.result as QualityReport) || null)} />
        </div>
      )}
      {report && (
        <div className="mt-3 text-sm" data-testid="quality-result">
          <p>
            Reference {Math.round(report.reference_score * 100)}% · candidate {Math.round(report.candidate_score * 100)}% ({report.score_delta >= 0 ? "+" : ""}
            {Math.round(report.score_delta * 100)} points) · same answer on {report.same_answers} of {report.tests}
          </p>
          <p className="mt-1 text-xs text-muted">{report.note}</p>
        </div>
      )}
    </Card>
  );
}

export default function BenchmarkPage() {
  const [tab, setTab] = useState("suites");
  return (
    <>
      <PageHeader title="Benchmark" hint="Measure models on this machine: graded suites, a one-minute check, side-by-side comparison, the quality a quantization costs, and how good LocalDeploy's own estimates are." />
      <Tabs
        label="Benchmark type"
        value={tab}
        onChange={setTab}
        items={[
          { id: "suites", label: "Test suites" },
          { id: "quick", label: "Quick check" },
          { id: "compare", label: "Compare" },
          { id: "quality", label: "Quality vs original" },
          { id: "estimates", label: "Estimates" },
        ]}
      >
        {tab === "suites" && <Suites />}
        {tab === "quick" && <QuickCheck />}
        {tab === "compare" && <Compare />}
        {tab === "quality" && <Quality />}
        {tab === "estimates" && <Estimates />}
      </Tabs>
    </>
  );
}
