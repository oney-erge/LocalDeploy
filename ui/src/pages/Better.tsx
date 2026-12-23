// Is there something better than the model behind a name? What else would run here, the same questions to both, your
// pick where nothing can grade an answer, then one click to switch and one to go back.
import { useEffect, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Link, useSearchParams } from "react-router";
import { Check, Plus, Trash2, Undo2, X } from "lucide-react";
import { api, ok, type DeploymentsResponse, type Pick } from "../lib/api";
import { bytes, cn, gb, tps, USE_CASES } from "../lib/format";
import { Badge, Button, Card, CardTitle, Field, Input, Select, Textarea, buttonStyles } from "../components/ui";
import { Empty, ErrorNote, JobView, MemoryNeeded, Note, PageHeader, Working } from "../components/common";

type Found = {
  success: boolean; error?: string; name: string; use_case: string; deployment: string; model: string; engine: string;
  current: Pick | null; candidates: Array<Pick & { ahead: boolean | null }>; message: string;
};
type Content = string | Array<{ type: string; text?: string; image_url?: { url: string } }>;
type Question = { id: number; content: Content; expect: string | null };
type Role = "current" | "candidate";
type Choice = Role | "same";
type Answer = { text: string; score: number | null; seconds: number | null; decode_tps: number | null; error: string | null };
type Row = { question: Content; title: string; graded: boolean; choice: Choice | null; current: Answer; candidate: Answer };
type Side = { deployment: string; model: string; new: boolean; tps: number | null; vram_mb?: number | null; ram_mb?: number | null };
type Trial = {
  at: number; use_case: string; own_questions: boolean; current: Side; candidate: Side; rows: Row[]; in_use: Role | null;
  summary: { judged: number; open: number; verdict: "candidate" | "current" | "unsure" | "open"; message: string };
};
type Last = { success: boolean; error?: string; trial: Trial | null; questions: Question[]; job: string | null };

const LONG = "h-auto min-h-9 max-w-full py-1.5 whitespace-normal wrap-anywhere"; // a button with a model's name in it wraps on a phone
const COMPARABLE = USE_CASES.filter((u) => !["embed", "rerank", "decision"].includes(u.id));

function QuestionText({ content }: { content: Content }) {
  if (typeof content === "string") return <span className="whitespace-pre-wrap">{content}</span>;
  return (
    <span className="inline-flex flex-wrap items-center gap-2">
      {content.map((part, i) =>
        part.image_url ? <img key={i} src={part.image_url.url} alt="The picture this question is about" className="h-12 w-12 rounded object-cover" /> : <span key={i} className="whitespace-pre-wrap">{part.text}</span>,
      )}
    </span>
  );
}

function Questions({ name, questions }: { name: string; questions: Question[] }) {
  const queryClient = useQueryClient();
  const [text, setText] = useState("");
  const [expect, setExpect] = useState("");
  const refresh = () => queryClient.invalidateQueries({ queryKey: ["better-last", name] });
  const add = useMutation({
    mutationFn: () => api.post<{ success: boolean; error?: string }>("/hub/questions", { name, content: text, expect: expect.trim() || null }).then(ok),
    onSuccess: () => {
      setText("");
      setExpect("");
      refresh();
    },
  });
  const remove = useMutation({
    mutationFn: (id: number) => api.del<{ success: boolean; error?: string }>(`/hub/questions/${id}`).then(ok),
    onSettled: refresh,
  });
  return (
    <Card>
      <CardTitle title="Your questions" hint="What you really ask decides better than any benchmark. They stay on this computer. In Chat, the bookmark next to a message saves it here, pictures included." />
      {questions.length ? (
        <ul className="mb-3 flex flex-col gap-1.5" data-testid="questions">
          {questions.map((q) => (
            <li key={q.id} className="flex items-start gap-2 rounded-md bg-panel-2 px-3 py-2 text-sm">
              <div className="min-w-0 flex-1">
                <QuestionText content={q.content} />
                <p className="mt-0.5 text-xs text-muted">{q.expect ? <>Right when the answer contains “{q.expect}”</> : "You choose the better answer"}</p>
              </div>
              <Button size="sm" variant="ghost" aria-label="Remove this question" onClick={() => remove.mutate(q.id)}>
                <Trash2 className="h-3.5 w-3.5" aria-hidden />
              </Button>
            </li>
          ))}
        </ul>
      ) : (
        <p className="mb-3 text-sm text-muted">None yet, so a comparison uses six built-in questions that are graded automatically.</p>
      )}
      <form
        className="flex flex-col gap-2"
        onSubmit={(event) => {
          event.preventDefault();
          if (text.trim()) add.mutate();
        }}
      >
        <Field label="Question">
          <Textarea rows={2} value={text} onChange={(e) => setText(e.target.value)} placeholder="Something you would ask this model" />
        </Field>
        <div className="flex flex-wrap items-end gap-2">
          <Field label="A right answer contains (optional)" className="min-w-52 flex-1">
            <Input value={expect} onChange={(e) => setExpect(e.target.value)} placeholder="Leave empty to judge the answers yourself" />
          </Field>
          <Button type="submit" busy={add.isPending} disabled={!text.trim()}>
            <Plus className="h-4 w-4" aria-hidden /> Add
          </Button>
        </div>
      </form>
      <ErrorNote className="mt-2" error={add.error || remove.error} />
    </Card>
  );
}

function AnswerBox({ answer, label, won }: { answer: Answer; label: string; won?: boolean }) {
  return (
    <div className={cn("min-w-0 rounded-md border p-3", won ? "border-good/50 bg-good/5" : "border-line bg-panel-2")}>
      <p className="mb-1 flex flex-wrap items-center gap-1.5 text-xs font-medium">
        {label}
        {answer.score !== null && (answer.score >= 0.995 ? <Badge tone="good"><Check className="h-3 w-3" aria-hidden /> right</Badge>
          : answer.score <= 0.005 ? <Badge tone="bad"><X className="h-3 w-3" aria-hidden /> wrong</Badge> : <Badge tone="warn">{Math.round(answer.score * 100)}% right</Badge>)}
        {won && answer.score === null && <Badge tone="good">your pick</Badge>}
      </p>
      <p className="max-h-72 overflow-y-auto text-sm whitespace-pre-wrap">{answer.error || answer.text || "No answer."}</p>
    </div>
  );
}

function ResultRow({ trial, row, index, names, onJudge }: { trial: Trial; row: Row; index: number; names: Record<Role, string>; onJudge: (choice: Choice | null) => void }) {
  // Which model wrote which answer stays hidden until you have chosen: knowing it sways the choice. The order differs
  // from question to question, and stays the same when the page is drawn again.
  const hidden = !row.graded && !row.choice;
  const swapped = hidden && Math.floor(trial.at * 1000 + index * 7919) % 2 === 1;
  const order: Role[] = swapped ? ["candidate", "current"] : ["current", "candidate"];
  const [a, b] = [row.current.score, row.candidate.score];
  const winner: Choice | null = row.graded ? (a === b ? "same" : (b ?? 0) > (a ?? 0) ? "candidate" : "current") : row.choice;
  return (
    <li className="border-t border-line py-4 first:border-t-0 first:pt-0">
      <p className="mb-2 text-sm font-medium"><span className="text-muted">{index + 1}. </span><QuestionText content={row.question} /></p>
      <div className="grid gap-2 md:grid-cols-2">
        {order.map((role, i) => (
          <AnswerBox key={role} answer={row[role]} label={hidden ? `Answer ${i + 1}` : names[role]} won={winner === role} />
        ))}
      </div>
      {!row.graded && (
        <div className="mt-2 flex flex-wrap items-center gap-2">
          {hidden ? (
            <>
              <Button size="sm" onClick={() => onJudge(order[0])}>Answer 1 is better</Button>
              <Button size="sm" onClick={() => onJudge(order[1])}>Answer 2 is better</Button>
              <Button size="sm" onClick={() => onJudge("same")}>No difference</Button>
            </>
          ) : (
            <>
              {row.choice === "same" && <span className="text-xs text-muted">You saw no difference.</span>}
              <Button size="sm" variant="ghost" onClick={() => onJudge(null)}>Choose again</Button>
            </>
          )}
        </div>
      )}
    </li>
  );
}

function Result({ name, trial, isName, canUndo }: { name: string; trial: Trial; isName: boolean; canUndo: boolean }) {
  const queryClient = useQueryClient();
  const refresh = () => {
    queryClient.invalidateQueries({ queryKey: ["better-last", name] });
    queryClient.invalidateQueries({ queryKey: ["deployments"] });
  };
  const judge = useMutation({
    mutationFn: ({ row, choice }: { row: number; choice: Choice | null }) =>
      api.post<Last>("/hub/better/judge", { name, at: trial.at, row, choice }).then(ok),
    onSettled: refresh,
  });
  const change = useMutation({
    mutationFn: ({ path, body }: { path: string; body: Record<string, unknown> }) => api.post<{ success: boolean; error?: string }>(path, body).then(ok),
    onSettled: refresh,
  });
  const names: Record<Role, string> = { current: trial.current.model, candidate: trial.candidate.model };
  const { summary } = trial;
  const switched = trial.in_use === "candidate";
  return (
    <Card data-testid="better-result">
      <CardTitle title="What came out" hint={`${names.current} (now) and ${names.candidate} (new), ${trial.own_questions ? "on your questions" : "on built-in questions"}.`} />
      <p className={cn("text-base font-medium", summary.verdict === "candidate" && "text-good")} data-testid="better-summary">{summary.message}</p>
      <dl className="mt-3 grid gap-x-6 gap-y-1 text-sm sm:grid-cols-2">
        {(["current", "candidate"] as Role[]).map((role) => (
          <div key={role} className="flex flex-wrap gap-x-2">
            <dt className="font-medium">{names[role]}</dt>
            <dd className="text-muted">
              {[trial[role].tps ? tps(trial[role].tps) : null, trial[role].vram_mb ? `${gb(trial[role].vram_mb)} GPU memory` : null, trial[role].ram_mb ? `${gb(trial[role].ram_mb)} RAM` : null].filter(Boolean).join(" · ") || "speed and memory not measured"}
            </dd>
          </div>
        ))}
      </dl>
      <div className="mt-3 flex flex-wrap items-center gap-2">
        {!isName ? (
          <Note>Only a name can switch. Give this model a name on the <Link to="/run" className="text-accent underline">Run page</Link>, and let your apps ask for the name.</Note>
        ) : switched ? (
          <>
            <Badge tone="good"><Check className="h-3 w-3" aria-hidden /> {name} uses the new model</Badge>
            {canUndo && (
              <Button className={LONG} busy={change.isPending} onClick={() => change.mutate({ path: "/hub/names/undo", body: { name } })}>
                <Undo2 className="h-4 w-4" aria-hidden /> Go back to {names.current}
              </Button>
            )}
          </>
        ) : (
          <>
            <Button className={LONG} variant={summary.verdict === "candidate" ? "primary" : "secondary"} busy={change.isPending}
              onClick={() => change.mutate({ path: "/hub/names", body: { name, deployment: trial.candidate.deployment } })}>
              Use {names.candidate} for {name}
            </Button>
            <span className="text-xs text-muted">Your apps keep asking for {name}. You can go back with one click. To free the disk space instead, delete the new model in the <Link to="/library" className="text-accent underline">Library</Link>.</span>
          </>
        )}
      </div>
      <ErrorNote className="mt-2" error={judge.error || change.error} />
      <ol className="mt-4 border-t border-line pt-4">
        {trial.rows.map((row, index) => (
          <ResultRow key={index} trial={trial} row={row} index={index} names={names} onJudge={(choice) => judge.mutate({ row: index, choice })} />
        ))}
      </ol>
    </Card>
  );
}

export default function BetterPage() {
  const queryClient = useQueryClient();
  const [params, setParams] = useSearchParams();
  const deps = useQuery({ queryKey: ["deployments"], queryFn: () => api.get<DeploymentsResponse>("/hub/deployments") });
  const chat = new Set((deps.data?.deployments || []).filter((d) => d.kind === "chat").map((d) => d.id));
  const names = Object.entries(deps.data?.names || {}).filter(([, dep]) => chat.has(dep)).map(([n]) => n).sort();
  const unnamed = [...chat].filter((id) => !Object.values(deps.data?.names || {}).includes(id));
  const name = params.get("name") || names[0] || "";
  const [useCase, setUseCase] = useState("");
  const [other, setOther] = useState("");
  const [jobId, setJobId] = useState<string | null>(null);
  useEffect(() => {
    setUseCase("");
    setOther("");
    setJobId(null);
  }, [name]);
  const last = useQuery({ queryKey: ["better-last", name], queryFn: () => api.get<Last>(`/hub/better/last?name=${encodeURIComponent(name)}`).then(ok), enabled: !!name });
  const found = useQuery({
    queryKey: ["better", name, useCase],
    queryFn: () => api.get<Found>(`/hub/better?name=${encodeURIComponent(name)}${useCase ? `&use_case=${useCase}` : ""}`).then(ok),
    enabled: !!name,
    staleTime: 5 * 60_000,
  });
  const start = useMutation({
    mutationFn: (wanted: Record<string, unknown>) =>
      api.post<{ success: boolean; error?: string; job: { id: string } }>("/hub/better/try", { name, use_case: found.data?.use_case, ...wanted }).then(ok),
    onSuccess: (data) => {
      setJobId(data.job.id);
      queryClient.invalidateQueries({ queryKey: ["better-last", name] });
    },
  });
  // One that was started before this page was opened is followed too; a failed one stays on screen with its reason.
  const shown = jobId || last.data?.job;
  const busy = start.isPending || !!last.data?.job;
  const targets = (deps.data?.deployments || []).filter((d) => d.kind === "chat" && d.enabled !== false && d.id !== found.data?.deployment);

  if (deps.isSuccess && !name) {
    return (
      <>
        <PageHeader title="Is there something better?" />
        <Empty>Start a model first: <Link to="/" className="text-accent underline">pick one on Home</Link>, then come back to compare it with another.</Empty>
      </>
    );
  }
  return (
    <>
      <PageHeader
        title="Is there something better?"
        hint="Finds a model that may serve a name better on this computer and asks both the same questions. Your apps keep using the current one until you switch."
        actions={
          <Field label="Name">
            <Select value={name} onChange={(e) => setParams({ name: e.target.value })}>
              {[...new Set([name, ...names, ...unnamed])].filter(Boolean).map((n) => <option key={n} value={n}>{n}</option>)}
            </Select>
          </Field>
        }
      />
      <div className="flex flex-col gap-4">
        <Card>
          <CardTitle
            title="Worth trying"
            hint={found.data ? <>{name} uses <strong className="font-medium text-fg">{found.data.model}</strong>.</> : undefined}
            actions={
              <Field label="Used for">
                <Select value={useCase || found.data?.use_case || ""} onChange={(e) => setUseCase(e.target.value)}>
                  {COMPARABLE.map((u) => <option key={u.id} value={u.id}>{u.label}</option>)}
                </Select>
              </Field>
            }
          />
          {found.isPending && name && <Working label="Checking what fits this computer…" detail="The first time reads the model lists, which can take a minute." />}
          <ErrorNote error={found.error || start.error} />
          {found.data && (
            <>
              <p className="mb-3 text-sm" data-testid="better-message">{found.data.message}</p>
              <ul className="flex flex-col gap-2">
                {found.data.candidates.map((pick) => (
                  <li key={pick.variant.ref} className="flex flex-wrap items-center gap-3 rounded-lg border border-line p-3" data-testid="better-candidate">
                    <div className="min-w-0 flex-1">
                      <p className="flex flex-wrap items-center gap-2 text-sm font-medium">
                        {pick.model.name}
                        {pick.ahead && <Badge tone="good">ranked higher</Badge>}
                        {pick.installed ? <Badge>on this computer</Badge> : pick.variant.size_bytes ? <Badge>{bytes(pick.variant.size_bytes)} to download</Badge> : null}
                      </p>
                      <p className="mt-0.5 text-xs text-muted">{pick.reason}</p>
                      <MemoryNeeded pick={pick} />
                    </div>
                    <Button variant={pick.ahead ? "primary" : "secondary"} disabled={busy}
                      onClick={() => start.mutate({ ref: pick.variant.ref, engine: pick.engine, context: pick.context })}>
                      {pick.installed ? "Compare" : "Download and compare"}
                    </Button>
                  </li>
                ))}
              </ul>
              {targets.length > 0 && (
                <div className="mt-3 flex flex-wrap items-end gap-2 border-t border-line pt-3">
                  <Field label="Or one you have set up" className="min-w-56 flex-1">
                    <Select value={other} onChange={(e) => setOther(e.target.value)}>
                      <option value="">Choose…</option>
                      {targets.map((d) => <option key={d.id} value={d.id}>{d.title && d.title !== d.id ? `${d.title} (${d.id})` : d.id}</option>)}
                    </Select>
                  </Field>
                  <Button disabled={!other || busy} onClick={() => start.mutate({ deployment: other })}>Compare</Button>
                  <Link to="/discover" className={buttonStyles({ variant: "ghost" })}>Find another in Discover</Link>
                </div>
              )}
            </>
          )}
          {shown && (
            <div className="mt-3">
              <JobView jobId={shown} onDone={(job) => { if (job.state === "done") setJobId(null); }} />
            </div>
          )}
        </Card>
        {last.data?.trial && !busy && <Result name={name} trial={last.data.trial} isName={name in (deps.data?.names || {})} canUndo={name in (deps.data?.names_before || {})} />}
        <Questions name={name} questions={last.data?.questions || []} />
      </div>
    </>
  );
}
