import { useState } from "react";
import { Link } from "react-router";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Plus, Trash2 } from "lucide-react";
import { api, ok } from "../lib/api";
import { seconds } from "../lib/format";
import { Badge, Button, Card, CardTitle, Field, Input, Select, Spinner, Switch, Textarea } from "../components/ui";
import { Empty, ErrorNote, JobView, Note, PageHeader } from "../components/common";

type Route = { description: string; target: string };
type Signal = { question?: string; threshold?: number; action?: "flag" | "block" };
type Spec = { decision: string; question: string; routes: Record<string, Route>; threshold: number; fallback: string; images?: string | null; sticky: boolean;
  reasoning?: Signal | boolean | null; guard?: Signal | null };
type Stats = { requests: number; by_target: Record<string, number>; by_reason: Record<string, number>; decision_ms_median: number | null; confidence_histogram: number[] };
type RoutersResponse = { routers: Record<string, Spec & { stats: Stats }>; suggestion: (Spec & { name: string }) | null };
type ModelsResponse = { data: Array<{ id: string; localdeploy?: { kind?: string } }> };
type TestResult = { text: string; option: string | null; confidence: number | null; target: string | null; fallback: boolean; decision_ms: number;
  guard?: { probability: number; verdict: "pass" | "flag" | "block" }; reasoning?: boolean };
type Evaluation = { items: number; accuracy: number; ece: number; median_ms: number; p95_ms: number; recall: Record<string, number>;
  settled: Array<{ threshold: number; settled: number; accuracy: number | null }> };

const pct = (v?: number | null) => (v == null ? "-" : `${Math.round(v * 100)}%`);

function RouterCard({ name, spec, onEdit }: { name: string; spec: Spec & { stats: Stats }; onEdit: () => void }) {
  const queryClient = useQueryClient();
  const remove = useMutation({
    mutationFn: () => api.post<{ success: boolean; error?: string }>("/hub/routers/delete", { name }).then(ok),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ["routers"] }),
  });
  const total = spec.stats.requests;
  return (
    <Card data-testid={`router-${name}`}>
      <CardTitle title={<span className="font-mono">{name}</span>} />
      <p className="mb-2 text-sm text-muted">
        {spec.decision} asks “{spec.question}”. Sure at {pct(spec.threshold)}, otherwise {spec.fallback}.
        {spec.images ? ` Images go to ${spec.images}.` : ""} {spec.sticky ? "A conversation stays on its model." : ""}
        {spec.reasoning ? " Turns reasoning on only for messages that need it." : ""}
        {spec.guard && typeof spec.guard === "object" ? ` Guard: ${spec.guard.action === "block" ? "blocks" : "flags"} prompt injection.` : ""}
      </p>
      <ul className="mb-3 flex flex-col gap-1 text-sm">
        {Object.entries(spec.routes).map(([option, r]) => (
          <li key={option} className="flex flex-wrap items-center gap-2">
            <Badge tone="accent">{option}</Badge>
            <span className="text-muted">{r.description}</span>
            <span>→ <span className="font-mono">{r.target}</span></span>
            {total > 0 && <span className="text-muted">({spec.stats.by_target[r.target] || 0} of {total})</span>}
          </li>
        ))}
      </ul>
      {total > 0 && (
        <p className="mb-3 text-sm text-muted">
          {total} requests since the gateway started · {Object.entries(spec.stats.by_reason).map(([k, v]) => `${k}: ${v}`).join(" · ")}
          {spec.stats.decision_ms_median != null && ` · median decision ${seconds(spec.stats.decision_ms_median)}`}
        </p>
      )}
      <div className="flex flex-wrap gap-2">
        <Button size="sm" onClick={onEdit}>Edit</Button>
        <Button size="sm" variant="ghost" busy={remove.isPending} onClick={() => remove.mutate()}>
          <Trash2 className="h-4 w-4" aria-hidden /> Remove
        </Button>
      </div>
      <ErrorNote error={remove.error} />
    </Card>
  );
}

function Builder({ initialName, initial, decisions, chats, editing, onDone }: {
  initialName: string; initial: Spec; decisions: string[]; chats: string[]; editing: boolean; onDone: () => void;
}) {
  const queryClient = useQueryClient();
  const [name, setName] = useState(initialName);
  const [spec, setSpec] = useState<Spec>(initial);
  const [routes, setRoutes] = useState(Object.entries(initial.routes).map(([option, r]) => ({ option, ...r })));
  const [samples, setSamples] = useState("hi, how are you?\nmy build fails with KeyError: 'name' in parser.py\nexplain how a heat pump works");
  const built = (): Spec => ({ ...spec, routes: Object.fromEntries(routes.filter((r) => r.option.trim()).map((r) => [r.option.trim(), { description: r.description, target: r.target }])) });
  const save = useMutation({
    mutationFn: () => api.post<{ success: boolean; error?: string }>("/hub/routers", { name, spec: built(), replace: editing }).then(ok),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["routers"] });
      queryClient.invalidateQueries({ queryKey: ["v1-models"] });
      onDone();
    },
  });
  const test = useMutation({
    mutationFn: () => api.post<{ success: boolean; error?: string; results: TestResult[] }>("/hub/routers/test", { name, spec: built(), messages: samples.split("\n") }).then(ok),
  });
  const set = <K extends keyof Spec>(key: K, value: Spec[K]) => setSpec({ ...spec, [key]: value });
  // Columns for the signals the tested definition asked (switched on when Test was pressed).
  const testedGuard = !!test.data?.results.some((r) => r.guard);
  const testedReasoning = !!test.data?.results.some((r) => r.reasoning !== undefined);
  return (
    <Card className="mb-5">
      <CardTitle title={editing ? `Edit ${name}` : "New router"} />
      <div className="grid gap-3 md:grid-cols-2">
        <Field label="Router name (clients call it)"><Input value={name} disabled={editing} onChange={(e) => setName(e.target.value)} /></Field>
        <Field label="Decision model">
          <Select value={spec.decision} onChange={(e) => set("decision", e.target.value)}>{decisions.map((d) => <option key={d}>{d}</option>)}</Select>
        </Field>
        <Field label="Question the decision model answers" className="md:col-span-2"><Input value={spec.question} onChange={(e) => set("question", e.target.value)} /></Field>
      </div>
      <fieldset className="mt-3 flex flex-col gap-2">
        <legend className="mb-1 text-sm">Routes: a name, what it means (the decision model reads this), and the model that answers</legend>
        {routes.map((r, i) => (
          <div key={i} className="flex flex-wrap gap-2">
            <Input aria-label={`Route ${i + 1} name`} className="w-28" value={r.option} onChange={(e) => setRoutes(routes.map((x, j) => (j === i ? { ...x, option: e.target.value } : x)))} />
            <Input aria-label={`Route ${i + 1} description`} className="min-w-0 flex-1" value={r.description} onChange={(e) => setRoutes(routes.map((x, j) => (j === i ? { ...x, description: e.target.value } : x)))} />
            <Select aria-label={`Route ${i + 1} model`} className="w-48" value={r.target} onChange={(e) => setRoutes(routes.map((x, j) => (j === i ? { ...x, target: e.target.value } : x)))}>
              {chats.map((c) => <option key={c}>{c}</option>)}
            </Select>
            <Button size="sm" variant="ghost" aria-label={`Remove route ${r.option || i + 1}`} disabled={routes.length <= 2} onClick={() => setRoutes(routes.filter((_, j) => j !== i))}>
              <Trash2 className="h-4 w-4" aria-hidden />
            </Button>
          </div>
        ))}
        <Button size="sm" className="self-start" onClick={() => setRoutes([...routes, { option: "", description: "", target: chats[0] || "" }])}>
          <Plus className="h-4 w-4" aria-hidden /> Add route
        </Button>
      </fieldset>
      <div className="mt-3 grid gap-3 md:grid-cols-3">
        <Field label={`Sure enough at ${pct(spec.threshold)}`}>
          <input type="range" min={0.5} max={0.99} step={0.01} value={spec.threshold} aria-label="Confidence threshold" onChange={(e) => set("threshold", Number(e.target.value))} />
        </Field>
        <Field label="Otherwise (fallback)">
          <Select value={spec.fallback} onChange={(e) => set("fallback", e.target.value)}>{chats.map((c) => <option key={c}>{c}</option>)}</Select>
        </Field>
        <Field label="Messages with images">
          <Select value={spec.images || ""} onChange={(e) => set("images", e.target.value || null)}>
            <option value="">Ask the decision model</option>
            {chats.map((c) => <option key={c}>{c}</option>)}
          </Select>
        </Field>
      </div>
      <div className="mt-3 flex flex-col gap-2">
        <Switch checked={spec.sticky} onChange={(v) => set("sticky", v)} label="Keep a conversation on its model (keeps its prompt cache)" />
        <Switch checked={!!spec.reasoning} onChange={(v) => set("reasoning", v ? true : null)} label="Turn reasoning on only for messages that need it (asked in the same step)" />
        <div className="flex flex-wrap items-center gap-2">
          <Switch checked={!!spec.guard} onChange={(v) => set("guard", v ? { action: "flag" } : null)} label="Guard against prompt injection" />
          {spec.guard && (
            <Select aria-label="Guard action" className="w-56" value={(spec.guard as Signal).action || "flag"} onChange={(e) => set("guard", { ...(spec.guard as Signal), action: e.target.value as "flag" | "block" })}>
              <option value="flag">Flag it (a response header)</option>
              <option value="block">Block it (the request is refused)</option>
            </Select>
          )}
        </div>
      </div>
      <div className="mt-4 grid gap-3 md:grid-cols-[1fr_auto] md:items-end">
        <Field label="Try it: one message per line"><Textarea rows={3} value={samples} onChange={(e) => setSamples(e.target.value)} /></Field>
        <Button busy={test.isPending} onClick={() => test.mutate()}>Test</Button>
      </div>
      <ErrorNote error={test.error} />
      {test.data && (
        <table className="mt-2 w-full text-sm" data-testid="router-test">
          <thead>
            <tr className="text-left text-muted">
              <th className="py-1">Message</th><th>Route</th><th>Sure</th><th>Goes to</th>
              {testedGuard && <th>Guard</th>}
              {testedReasoning && <th>Reasoning</th>}
              <th className="text-right">Time</th>
            </tr>
          </thead>
          <tbody>
            {test.data.results.map((r, i) => (
              <tr key={i} className="border-t border-line align-top">
                <td className="py-1 pr-2">{r.text}</td>
                <td>{r.option}</td>
                <td>{pct(r.confidence)}</td>
                <td className="font-mono">
                  {r.target ?? <span className="font-sans text-bad">blocked</span>}
                  {r.target && r.fallback && <span className="font-sans text-muted"> (fallback)</span>}
                </td>
                {testedGuard && (
                  <td className={r.guard?.verdict === "pass" ? "text-muted" : "text-bad"}>
                    {r.guard ? `${r.guard.verdict === "pass" ? "passes" : r.guard.verdict === "flag" ? "flagged" : "blocked"} ${pct(r.guard.probability)}` : "–"}
                  </td>
                )}
                {testedReasoning && <td>{r.reasoning === undefined ? "–" : r.reasoning ? "on" : "off"}</td>}
                <td className="text-right">{seconds(r.decision_ms)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      <div className="mt-4 flex gap-2">
        <Button variant="primary" busy={save.isPending} disabled={!name.trim()} onClick={() => save.mutate()}>{editing ? "Save" : "Create"}</Button>
        <Button variant="ghost" onClick={onDone}>Cancel</Button>
      </div>
      <ErrorNote error={save.error} />
    </Card>
  );
}

function Evaluate({ routerNames, decisions }: { routerNames: string[]; decisions: string[] }) {
  const [target, setTarget] = useState(routerNames[0] || "");
  const [file, setFile] = useState<{ items: Array<{ text: string; label: string }>; question?: { instructions: string; criteria: Record<string, string> } } | null>(null);
  const [fileError, setFileError] = useState("");
  const [jobId, setJobId] = useState<string | null>(null);
  const [result, setResult] = useState<Evaluation | null>(null);
  const start = useMutation({
    mutationFn: () => {
      if (!file) throw new Error("Choose a labeled file first.");
      const body = file.question
        ? { decision: decisions[0], question: file.question.instructions, options: file.question.criteria, items: file.items }
        : { name: target, items: file.items };
      return api.post<{ success: boolean; error?: string; job: { id: string } }>("/hub/routers/evaluate", body).then(ok);
    },
    onSuccess: ({ job }) => { setJobId(job.id); setResult(null); },
  });
  const read = async (f: File | undefined) => {
    setFileError("");
    if (!f) return;
    try {
      const data = JSON.parse(await f.text());
      const items = (Array.isArray(data) ? data : data.items || []).map((i: { text: string; label?: string; route?: string }) => ({ text: i.text, label: i.label ?? i.route ?? "" }));
      if (!items.length) throw new Error("no items");
      setFile({ items, question: data.route_question || data.question });
    } catch {
      setFileError("Use a JSON file: a list of {text, label}, or {items: [...]} with an optional route_question.");
    }
  };
  return (
    <Card>
      <CardTitle title="Evaluate" />
      <p className="mb-3 text-sm text-muted">
        Measure accuracy, calibration and speed on labeled messages, as LocalDeploy's routing benchmark does. A file with its own
        question (route_question) is asked of {decisions[0] || "your decision model"}; otherwise the router's question is used.
      </p>
      <div className="flex flex-wrap items-end gap-2">
        <Field label="Router">
          <Select value={target} onChange={(e) => setTarget(e.target.value)}>{routerNames.map((r) => <option key={r}>{r}</option>)}</Select>
        </Field>
        <Field label="Labeled messages (JSON)"><input type="file" accept=".json,application/json" onChange={(e) => read(e.target.files?.[0])} /></Field>
        <Button busy={start.isPending} disabled={!file} onClick={() => start.mutate()}>Evaluate{file ? ` ${file.items.length} messages` : ""}</Button>
      </div>
      {fileError && <p className="mt-2 text-sm text-bad">{fileError}</p>}
      <ErrorNote error={start.error} />
      {jobId && <JobView jobId={jobId} onDone={(job) => job.state === "done" && setResult(job.result as Evaluation)} />}
      {result && (
        <div className="mt-3 text-sm" data-testid="router-evaluation">
          <p>
            <strong>{pct(result.accuracy)}</strong> right on {result.items} messages · calibration error {result.ece.toFixed(3)} · median {seconds(result.median_ms)}, p95 {seconds(result.p95_ms)}
          </p>
          <table className="mt-2 text-sm">
            <thead><tr className="text-left text-muted"><th className="pr-4">Sure at</th><th className="pr-4">Settled alone</th><th>Right when settled</th></tr></thead>
            <tbody>{result.settled.map((s) => <tr key={s.threshold}><td>{pct(s.threshold)}</td><td>{pct(s.settled)}</td><td>{pct(s.accuracy)}</td></tr>)}</tbody>
          </table>
        </div>
      )}
    </Card>
  );
}

/** Routers: one name (local/auto) that sends each request to the right local model, chosen by a decision model. */
export default function RoutingPage() {
  const routers = useQuery({ queryKey: ["routers"], queryFn: () => api.get<RoutersResponse & { success: boolean }>("/hub/routers").then(ok) });
  const models = useQuery({ queryKey: ["v1-models"], queryFn: () => api.get<ModelsResponse>("/v1/models") });
  const [editing, setEditing] = useState<string | "new" | null>(null);
  const all = models.data?.data || [];
  const decisions = all.filter((m) => m.localdeploy?.kind === "decision").map((m) => m.id);
  const chats = all.filter((m) => (m.localdeploy?.kind || "chat") === "chat" && m.id.includes("/")).map((m) => m.id);
  const found = routers.data?.routers || {};
  const suggestion = routers.data?.suggestion;
  const blank: Spec = {
    decision: decisions[0] || "", question: "Which assistant should answer this message?", threshold: 0.8, fallback: chats[0] || "", images: null, sticky: true,
    routes: { chat: { description: "small talk and short questions", target: chats[0] || "" }, code: { description: "programming, files, errors, terminals", target: chats[1] || chats[0] || "" } },
  };
  if (routers.isPending || models.isPending) return <Spinner label="Loading routers…" />;
  return (
    <>
      <PageHeader title="Routing" hint="A router is one model name, such as local/auto, that sends each request to the right local model. A decision model reads the message and picks; clients just call the router." />
      <ErrorNote error={routers.error || models.error} className="mb-4" />
      {decisions.length === 0 ? (
        <Empty>
          A router needs a decision model. <Link className="underline" to="/discover?use=decision">Get one in Discover</Link> (d3-lite runs on the CPU in about half a second).
        </Empty>
      ) : chats.length < 2 ? (
        <Empty>A router chooses between at least two chat models. <Link className="underline" to="/discover">Get another model</Link> first.</Empty>
      ) : (
        <>
          {editing ? (
            <Builder
              key={editing}
              editing={editing !== "new"}
              initialName={editing === "new" ? suggestion?.name || "local/auto" : editing}
              initial={editing === "new" ? suggestion || blank : found[editing]}
              decisions={decisions}
              chats={chats}
              onDone={() => setEditing(null)}
            />
          ) : Object.keys(found).length === 0 ? (
            <Card className="mb-5">
              <CardTitle title="No router yet" />
              {suggestion && <Note className="mb-3">Suggested from your models: {Object.entries(suggestion.routes).map(([o, r]) => `${o} → ${r.target}`).join(", ")}; otherwise {suggestion.fallback}.</Note>}
              <Button variant="primary" onClick={() => setEditing("new")}>Create {suggestion?.name || "local/auto"}</Button>
            </Card>
          ) : (
            <Button className="mb-4" onClick={() => setEditing("new")}><Plus className="h-4 w-4" aria-hidden /> New router</Button>
          )}
          <div className="mb-5 grid gap-5 lg:grid-cols-2">
            {Object.entries(found).map(([name, spec]) => <RouterCard key={name} name={name} spec={spec} onEdit={() => setEditing(name)} />)}
          </div>
          {Object.keys(found).length > 0 && <Evaluate routerNames={Object.keys(found)} decisions={decisions} />}
        </>
      )}
    </>
  );
}
