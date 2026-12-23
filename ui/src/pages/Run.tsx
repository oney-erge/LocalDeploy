import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ExternalLink, FileText, Gauge, Play, Plus, SlidersHorizontal, Square, Star, Trash2, Undo2, Zap } from "lucide-react";
import { Link } from "react-router";
import { api, ok, type Deployment, type DeploymentsResponse, type Engine, type Job } from "../lib/api";
import { cn, gb, tps, verdictTone } from "../lib/format";
import { Badge, Button, Card, CardTitle, Dialog, Field, Input, Select, Spinner, Switch, Textarea, buttonStyles } from "../components/ui";
import { CodeBlock, Empty, ErrorNote, JobView, MemoryBars, Note, PageHeader } from "../components/common";
import { CacheNote, contextSize, SavedMemory } from "../components/MemoryDetails";

type JobResponse = { success: boolean; error?: string; job?: { id: string } };

function useInvalidate() {
  const queryClient = useQueryClient();
  return () => queryClient.invalidateQueries({ queryKey: ["deployments"] });
}

type Technique = {
  id: string; title: string; what: string; category: string; exact: boolean; experimental: boolean; metric: string;
  evidence: Array<{ title: string; url: string }>; available: boolean; why_not: string | null; on: boolean; source: string;
  measured: { gain: number; kept?: boolean; before?: number; after?: number; quality_before?: number; quality_after?: number } | null;
};

/** Research-backed techniques for one deployment: what each does, whether it is on, its measured effect here. */
function SpeedupsDialog({ dep, onClose }: { dep: Deployment; onClose: () => void }) {
  const queryClient = useQueryClient();
  const base = `/hub/deployments/${encodeURIComponent(dep.id)}`;
  const list = useQuery({ queryKey: ["speedups", dep.id], queryFn: () => api.get<{ success: boolean; error?: string; techniques: Technique[] }>(`${base}/speedups`).then(ok) });
  const [experimental, setExperimental] = useState(false);
  const [jobId, setJobId] = useState<string | null>(null);
  const toggle = useMutation({
    mutationFn: (t: Technique) => api.post<{ success: boolean; error?: string; techniques: Technique[] }>(`${base}/speedups`, { id: t.id, on: !t.on }).then(ok),
    onSuccess: (data) => queryClient.setQueryData(["speedups", dep.id], data),
  });
  const tune = useMutation({
    mutationFn: () => api.post<JobResponse>(`${base}/tune`, { experimental }).then(ok),
    onSuccess: (data) => setJobId(data.job?.id || null),
  });
  const shown = (list.data?.techniques || []).filter((t) => experimental || !t.experimental);
  return (
    <Dialog open onOpenChange={(open) => !open && onClose()} wide title={`Speed-ups: ${dep.id}`}
      description="Techniques from inference research, each a switch. Tune tries the available ones on this machine and keeps what wins; a lossy one (it can change answers) must also keep the quality check.">
      <ErrorNote error={list.error || toggle.error || tune.error} />
      {list.isPending ? <Spinner label="Reading the engine's options…" /> : (
        <ul className="flex flex-col gap-2" data-testid="speedups">
          {shown.map((t) => (
            <li key={t.id} className={cn("rounded-md border border-line p-3", !t.available && "opacity-70")}>
              <div className="flex flex-wrap items-center gap-2">
                <Switch checked={t.on} onChange={() => toggle.mutate(t)} label={t.title} />
                {t.exact ? <Badge tone="good">same answers</Badge> : <Badge tone="warn">lossy</Badge>}
                {t.experimental && <Badge tone="accent">experimental</Badge>}
                {t.on && t.source !== "default" && <Badge>{t.source === "tuned" ? "kept by Tune" : "set by you"}</Badge>}
                {t.measured && (
                  <span className={cn("text-xs", t.measured.kept ? "text-good" : "text-muted")}>
                    measured here: {t.measured.gain >= 0 ? "+" : ""}{Math.round(t.measured.gain * 100)}% {t.measured.kept ? "(kept)" : "(not kept)"}
                    {t.measured.quality_after != null && ` · quality ${t.measured.quality_before} → ${t.measured.quality_after}`}
                  </span>
                )}
              </div>
              <p className="mt-1 text-sm text-muted">{t.what}{!t.available && t.why_not ? ` Not available: ${t.why_not}.` : ""}</p>
              <p className="mt-1 flex flex-wrap gap-3 text-xs">
                {t.evidence.map((e) => (
                  <a key={e.url + e.title} className="inline-flex items-center gap-1 text-accent underline" href={e.url} target="_blank" rel="noreferrer">
                    {e.title} <ExternalLink className="h-3 w-3" aria-hidden />
                  </a>
                ))}
              </p>
            </li>
          ))}
        </ul>
      )}
      <div className="mt-3 flex flex-wrap items-center gap-3">
        <Button variant="primary" busy={tune.isPending} disabled={!!jobId} onClick={() => tune.mutate()}>
          <SlidersHorizontal className="h-4 w-4" aria-hidden /> Tune on this machine
        </Button>
        <Switch checked={experimental} onChange={setExperimental} label="Include experimental techniques" />
      </div>
      <p className="mt-2 text-xs text-muted">A switch applies on the model's next start. Tune restarts the model several times; requests wait meanwhile.</p>
      {jobId && <JobView jobId={jobId} onDone={() => { setJobId(null); queryClient.invalidateQueries({ queryKey: ["speedups", dep.id] }); }} />}
    </Dialog>
  );
}

function LogsDialog({ dep, onClose }: { dep: Deployment; onClose: () => void }) {
  const logs = useQuery({
    queryKey: ["logs", dep.id],
    queryFn: () => api.get<{ success: boolean; error?: string; path?: string; lines: string[]; why?: { problem?: string; action?: string } | null }>(`/hub/deployments/${encodeURIComponent(dep.id)}/logs?tail=300`).then(ok),
    refetchInterval: 4000,
  });
  return (
    <Dialog open onOpenChange={(open) => !open && onClose()} wide title={`Log of ${dep.id}`} description={logs.data?.path}>
      <ErrorNote error={logs.error} />
      {logs.data?.why?.problem && (
        <Note className="mb-2">
          {logs.data.why.problem} {logs.data.why.action}
        </Note>
      )}
      <pre className="max-h-[60vh] overflow-auto whitespace-pre-wrap rounded-md bg-panel-2 p-3 font-mono text-xs">{(logs.data?.lines || []).join("\n") || "The log is empty."}</pre>
    </Dialog>
  );
}

function DeploymentRow({ dep, names, onLogs, onSpeedups, isDefault }: { dep: Deployment; names: string[]; onLogs: () => void; onSpeedups: () => void; isDefault: boolean }) {
  const invalidate = useInvalidate();
  const [jobId, setJobId] = useState<string | null>(null);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const call = useMutation({
    mutationFn: ({ path, body, method }: { path: string; body?: unknown; method?: "post" | "del" }) =>
      (method === "del" ? api.del<JobResponse>(path) : api.post<JobResponse>(path, body ?? {})).then(ok),
    onSuccess: (data) => {
      if (data.job?.id) setJobId(data.job.id);
      invalidate();
    },
  });
  const base = `/hub/deployments/${encodeURIComponent(dep.id)}`;
  const running = !!dep.running;
  const fromProfile = dep.source === "profile";
  const est = dep.estimate;
  const qc = dep.quickcheck || {};
  return (
    <div className={cn("rounded-lg border border-line p-3", dep.enabled === false && "opacity-60")} data-testid={`deployment-${dep.id}`}>
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0 flex-1 basis-80">
          <div className="flex flex-wrap items-center gap-2">
            <span className="font-semibold">{dep.title || dep.id}</span>
            {running ? <Badge tone="good">running</Badge> : <Badge>stopped</Badge>}
            <Badge>{dep.engine}</Badge>
            {dep.kind !== "chat" && <Badge tone="accent">{dep.kind}</Badge>}
            {fromProfile && <Badge>profile</Badge>}
            {isDefault && <Badge tone="accent">default</Badge>}
            {dep.pin && <Badge>pinned</Badge>}
            {dep.duplicate_of && <Badge tone="warn">same model as {dep.duplicate_of}</Badge>}
          </div>
          <p className="mt-1 truncate text-xs text-muted" title={dep.model}>
            {dep.id !== (dep.title || dep.id) ? `${dep.id} · ` : ""}
            {dep.model}
            {dep.context ? ` · ${contextSize(dep.context)} context` : ""}
          </p>
          {est?.basis === "measured" ? (
            <SavedMemory estimate={est} />
          ) : est?.headline && (
            <>
              <p className="mt-1 text-xs">
                {est.verdict && <Badge tone={verdictTone(est.verdict)} className="mr-1">{est.verdict}</Badge>}
                {est.vram_mb != null && "Estimated · "}{est.headline}
              </p>
              <CacheNote estimate={est} />
            </>
          )}
          {(qc.decode_tps || qc.items_per_s) && (
            <p className="mt-1 text-xs text-muted">
              Measured here: {qc.decode_tps ? `${tps(qc.decode_tps)} generating, ${tps(qc.prefill_tps)} reading` : `${qc.items_per_s?.toFixed(1)} items/s`}
              {qc.quality !== undefined ? ` · quality ${Math.round((qc.quality || 0) * 100)}%` : ""}
            </p>
          )}
          {names.length > 0 && <p className="mt-1 text-xs">Names: {names.map((n) => <code key={n} className="mr-1 rounded bg-panel-2 px-1">{n}</code>)}</p>}
        </div>
        <div className="flex flex-wrap gap-1">
          {running ? (
            <Button size="sm" onClick={() => call.mutate({ path: `${base}/stop` })} busy={call.isPending}>
              <Square className="h-3.5 w-3.5" aria-hidden /> Stop
            </Button>
          ) : (
            <Button size="sm" variant="primary" onClick={() => call.mutate({ path: `${base}/start` })} busy={call.isPending} disabled={dep.enabled === false}>
              <Play className="h-3.5 w-3.5" aria-hidden /> Start
            </Button>
          )}
          <Button size="sm" variant="ghost" onClick={() => call.mutate({ path: `/hub/quickcheck/${encodeURIComponent(dep.id)}` })} title="One-minute speed and quality check">
            <Gauge className="h-3.5 w-3.5" aria-hidden /> Check
          </Button>
          {["llamacpp", "vllm"].includes(dep.engine) && !fromProfile && (dep.kind || "chat") === "chat" && (
            <Button size="sm" variant="ghost" onClick={onSpeedups} title="Speed-ups from inference research: switches, and Tune to measure them here">
              <Zap className="h-3.5 w-3.5" aria-hidden /> Speed-ups
            </Button>
          )}
          <Button size="sm" variant="ghost" onClick={onLogs}>
            <FileText className="h-3.5 w-3.5" aria-hidden /> Log
          </Button>
          {fromProfile ? (
            <>
              <Button size="sm" variant="ghost" onClick={() => call.mutate({ path: "/system/set-enabled", body: { profile: dep.id, enabled: dep.enabled === false } })}>
                {dep.enabled === false ? "Enable" : "Disable"}
              </Button>
              {!isDefault && (
                <Button size="sm" variant="ghost" onClick={() => call.mutate({ path: "/system/set-default", body: { profile: dep.id } })} title="Make this the default profile">
                  <Star className="h-3.5 w-3.5" aria-hidden />
                </Button>
              )}
            </>
          ) : (
            <Button size="sm" variant="ghost" aria-label={`Delete ${dep.id}`} onClick={() => setConfirmDelete(true)}>
              <Trash2 className="h-3.5 w-3.5" aria-hidden />
            </Button>
          )}
        </div>
      </div>
      <ErrorNote className="mt-2" error={call.error} />
      {jobId && (
        <div className="mt-2">
          <JobView jobId={jobId} onDone={() => invalidate()} />
        </div>
      )}
      {confirmDelete && (
        <Dialog open onOpenChange={setConfirmDelete} title={`Delete the deployment ${dep.id}?`}
          description={names.length
            ? `The model file stays on disk. Its name ${names.join(", ")} goes too: apps that use it get an error until you give the name to another model.`
            : "The model file stays on disk."}>
          <div className="flex justify-end gap-2">
            <Button variant="ghost" onClick={() => setConfirmDelete(false)}>
              Keep it
            </Button>
            <Button variant="danger" busy={call.isPending} onClick={() => { setConfirmDelete(false); call.mutate({ path: base, method: "del" }); }}>
              <Trash2 className="h-4 w-4" aria-hidden /> Delete
            </Button>
          </div>
        </Dialog>
      )}
    </div>
  );
}

function NamesCard({ data }: { data: DeploymentsResponse }) {
  const invalidate = useInvalidate();
  const [newName, setNewName] = useState("");
  const [newTarget, setNewTarget] = useState("");
  const set = useMutation({
    mutationFn: ({ name, deployment }: { name: string; deployment: string | null }) => api.post<{ success: boolean; error?: string }>("/hub/names", { name, deployment }).then(ok),
    onSuccess: () => {
      invalidate();
      setNewName("");
    },
  });
  const undo = useMutation({
    mutationFn: (name: string) => api.post<{ success: boolean; error?: string }>("/hub/names/undo", { name }).then(ok),
    onSuccess: invalidate,
  });
  const deps = data.deployments.filter((d) => d.enabled !== false);
  const isChat = (id: string) => deps.some((d) => d.id === id && d.kind === "chat");
  return (
    <Card>
      <CardTitle title="Names" hint="Clients ask for a name such as local/coder. Point it at another deployment here and no client changes. A name loads its model on the first request." />
      <ErrorNote error={set.error || undo.error} />
      <ul className="flex flex-col gap-1.5" data-testid="names">
        {Object.entries(data.names)
          .sort(([a], [b]) => a.localeCompare(b))
          .map(([name, target]) => (
            <li key={name} className="flex flex-wrap items-center gap-2">
              <code className="min-w-40 rounded bg-panel-2 px-1.5 py-0.5 text-sm">{name}</code>
              <span className="text-muted">→</span>
              <Select className="min-w-40 flex-1" value={target} aria-label={`Deployment behind ${name}`} onChange={(e) => set.mutate({ name, deployment: e.target.value })}>
                {!deps.some((d) => d.id === target) && <option value={target}>{target} (missing)</option>}
                {deps.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.id}
                  </option>
                ))}
              </Select>
              {data.names_before?.[name] && (
                <Button size="sm" variant="ghost" aria-label={`Point ${name} back at ${data.names_before[name]}`} title={`Back to ${data.names_before[name]}`} onClick={() => undo.mutate(name)}>
                  <Undo2 className="h-3.5 w-3.5" aria-hidden />
                </Button>
              )}
              {isChat(target) && (
                <Link to={`/better?name=${encodeURIComponent(name)}`} className={buttonStyles({ size: "sm", variant: "ghost" })}>Something better?</Link>
              )}
              <Button size="sm" variant="ghost" aria-label={`Remove ${name}`} onClick={() => set.mutate({ name, deployment: null })}>
                <Trash2 className="h-3.5 w-3.5" aria-hidden />
              </Button>
            </li>
          ))}
      </ul>
      <form
        className="mt-3 flex flex-wrap items-end gap-2 border-t border-line pt-3"
        onSubmit={(event) => {
          event.preventDefault();
          if (newName.trim() && newTarget) set.mutate({ name: newName.trim(), deployment: newTarget });
        }}
      >
        <Field label="New name">
          <Input value={newName} onChange={(e) => setNewName(e.target.value)} placeholder="local/fast" />
        </Field>
        <Field label="Deployment" className="min-w-56 flex-1">
          <Select value={newTarget} onChange={(e) => setNewTarget(e.target.value)} required>
            <option value="">Choose…</option>
            {deps.map((d) => (
              <option key={d.id} value={d.id}>
                {d.id}
              </option>
            ))}
          </Select>
        </Field>
        <Button type="submit" busy={set.isPending}>
          <Plus className="h-4 w-4" aria-hidden /> Add
        </Button>
      </form>
    </Card>
  );
}

function GroupsCard({ data }: { data: DeploymentsResponse }) {
  const invalidate = useInvalidate();
  const [jobId, setJobId] = useState<string | null>(null);
  const [name, setName] = useState("");
  const [members, setMembers] = useState<string[]>([]);
  const [mode, setMode] = useState("shared");
  const act = useMutation({
    mutationFn: ({ path, body }: { path: string; body?: unknown }) => api.post<JobResponse>(path, body ?? {}).then(ok),
    onSuccess: (result) => {
      if (result.job?.id) setJobId(result.job.id);
      invalidate();
    },
  });
  return (
    <Card>
      <CardTitle title="Groups" hint="Deployments started together: shared runs them side by side, exclusive stops everything else first." />
      <ErrorNote error={act.error} />
      {Object.keys(data.groups).length === 0 ? (
        <Empty>No groups yet.</Empty>
      ) : (
        <ul className="flex flex-col gap-2">
          {Object.entries(data.groups).map(([group, info]) => (
            <li key={group} className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-line px-3 py-2 text-sm">
              <div>
                <span className="font-medium">{group}</span> <Badge>{info.mode}</Badge>
                <p className="text-xs text-muted">{info.members.join(", ")}</p>
              </div>
              <div className="flex gap-1">
                <Button size="sm" onClick={() => act.mutate({ path: `/hub/groups/${encodeURIComponent(group)}/start` })}>
                  Start all
                </Button>
                <Button size="sm" variant="ghost" onClick={() => act.mutate({ path: `/hub/groups/${encodeURIComponent(group)}/stop` })}>
                  Stop all
                </Button>
                <Button size="sm" variant="ghost" aria-label={`Delete group ${group}`} onClick={() => act.mutate({ path: "/hub/groups", body: { name: group, members: null } })}>
                  <Trash2 className="h-3.5 w-3.5" aria-hidden />
                </Button>
              </div>
            </li>
          ))}
        </ul>
      )}
      {jobId && (
        <div className="mt-2">
          <JobView jobId={jobId} compact />
        </div>
      )}
      <details className="mt-3 border-t border-line pt-3">
        <summary className="cursor-pointer text-sm font-medium">New group</summary>
        <form
          className="mt-2 flex flex-col gap-2"
          onSubmit={(event) => {
            event.preventDefault();
            act.mutate({ path: "/hub/groups", body: { name: name.trim(), members, mode } });
          }}
        >
          <div className="flex flex-wrap gap-2">
            <Field label="Name">
              <Input value={name} onChange={(e) => setName(e.target.value)} required />
            </Field>
            <Field label="Mode">
              <Select value={mode} onChange={(e) => setMode(e.target.value)}>
                <option value="shared">Shared (side by side)</option>
                <option value="exclusive">Exclusive (alone)</option>
              </Select>
            </Field>
          </div>
          <fieldset className="flex flex-wrap gap-x-4 gap-y-1 text-sm">
            <legend className="mb-1 font-medium">Members</legend>
            {data.deployments.map((d) => (
              <label key={d.id} className="inline-flex items-center gap-1.5">
                <input type="checkbox" checked={members.includes(d.id)} onChange={(e) => setMembers(e.target.checked ? [...members, d.id] : members.filter((m) => m !== d.id))} />
                {d.id}
              </label>
            ))}
          </fieldset>
          <Button type="submit" className="self-start" busy={act.isPending}>
            Save group
          </Button>
        </form>
      </details>
    </Card>
  );
}


type Proposal = {
  deployments: Record<string, { engine: string; model: string; kind?: string; title?: string; context?: number }>;
  names: Record<string, string>;
  groups: Record<string, { members: string[]; mode: string }>;
  downloads: Array<{ repo: string; quant: string; kind: string; name: string }>;
  notes: string[];
};

function SetupWizard() {
  const [jobId, setJobId] = useState<string | null>(null);
  const [terminal, setTerminal] = useState<Job["state"]>();
  const proposal = useQuery({
    queryKey: ["wizard"],
    enabled: false,
    queryFn: () => api.get<Proposal & { success: boolean; error?: string }>("/hub/wizard").then(ok),
  });
  const apply = useMutation({
    mutationFn: () => api.post<JobResponse>("/hub/wizard/apply", { proposal: proposal.data }).then(ok),
    onSuccess: ({ job }) => {
      if (job) {
        setJobId(job.id);
        setTerminal(undefined);
      }
    },
  });
  const p = proposal.isError ? undefined : proposal.data;
  const active = apply.isPending || (!!jobId && !terminal);
  return (
    <Card>
      <CardTitle
        title="Setup wizard"
        hint="Proposes names, deployments and groups from the models already on this machine, plus small downloads for anything missing (embeddings, rerank). Nothing changes until you apply it."
        actions={
          <Button busy={proposal.isFetching} disabled={active} onClick={async () => {
            const result = await proposal.refetch();
            if (result.isSuccess) {
              setJobId(null);
              setTerminal(undefined);
            }
          }}>
            Propose a setup
          </Button>
        }
      />
      <ErrorNote error={proposal.error || apply.error} />
      {p && (
        <div className="flex flex-col gap-2 text-sm" data-testid="wizard-proposal">
          {p.notes.map((n) => (
            <p key={n}>{n}</p>
          ))}
          <p className="text-muted">
            {Object.keys(p.deployments).length} deployments, {Object.keys(p.names).length} names, {Object.keys(p.groups).length} groups
            {p.downloads.length ? `, ${p.downloads.length} downloads (${p.downloads.map((d) => d.name).join(", ")})` : ""}.
          </p>
          <Button variant="primary" className="self-start" busy={apply.isPending} disabled={active || terminal === "done" || proposal.isFetching} onClick={() => apply.mutate()}>
            {terminal === "done" ? "Applied" : terminal ? "Retry applying" : "Apply"}
          </Button>
        </div>
      )}
      {jobId && (
        <div className="mt-2">
          <JobView jobId={jobId} onDone={(job) => setTerminal(job.state)} />
        </div>
      )}
    </Card>
  );
}

function NewDeployment() {
  const invalidate = useInvalidate();
  const engines = useQuery({ queryKey: ["engines"], queryFn: () => api.get<{ engines: Engine[] }>("/hub/engines") });
  const [form, setForm] = useState({ id: "", engine: "llamacpp", model: "", kind: "chat", context: "", ttl: "", pin: false, baseUrl: "", placement: "auto" });
  const create = useMutation({
    mutationFn: () =>
      api
        .post<{ success: boolean; error?: string }>("/hub/deployments", {
          id: form.id.trim(),
          engine: form.engine,
          model: form.model.trim(),
          kind: form.kind,
          context: form.context ? Number(form.context) : undefined,
          ttl_minutes: form.ttl ? Number(form.ttl) : undefined,
          pin: form.pin,
          settings:
            form.engine === "external"
              ? { base_url: form.baseUrl.trim() }
              : form.engine === "llamacpp" && form.placement !== "auto"
                ? { gpu_layers: form.placement === "cpu" ? 0 : 99 }
                : undefined,
        })
        .then(ok),
    onSuccess: () => invalidate(),
  });
  const set = (key: keyof typeof form, value: string | boolean) => setForm({ ...form, [key]: value });
  return (
    <Card>
      <CardTitle title="New deployment" hint="A model on an engine, with its settings. Discover and the Library create these for you; this form is for anything else." />
      <form
        className="grid gap-3 sm:grid-cols-2"
        onSubmit={(event) => {
          event.preventDefault();
          create.mutate();
        }}
      >
        <Field label="Id">
          <Input value={form.id} onChange={(e) => set("id", e.target.value)} placeholder="coder-27b" required />
        </Field>
        <Field label="Engine">
          <Select value={form.engine} onChange={(e) => set("engine", e.target.value)}>
            {(engines.data?.engines || []).map((e) => (
              <option key={e.name} value={e.name}>
                {e.title}
                {e.installed === false ? " (not installed)" : ""}
              </option>
            ))}
          </Select>
        </Field>
        <Field label="Model" hint="A .gguf path, ollama:<tag>, hf:<repo>/<file>.gguf, an Ollama tag, or a Hugging Face repo for vLLM" className="sm:col-span-2">
          <Input value={form.model} onChange={(e) => set("model", e.target.value)} required />
        </Field>
        {form.engine === "external" && (
          <Field label="Server URL" hint="Its OpenAI base, for example http://127.0.0.1:1234/v1" className="sm:col-span-2">
            <Input value={form.baseUrl} onChange={(e) => set("baseUrl", e.target.value)} required />
          </Field>
        )}
        {form.engine === "llamacpp" && (
          <Field label="Placement" hint="Auto fits as much as it can on the GPU and puts the rest in RAM">
            <Select value={form.placement} onChange={(e) => set("placement", e.target.value)}>
              <option value="auto">Auto</option>
              <option value="gpu">Everything on the GPU</option>
              <option value="cpu">CPU only</option>
            </Select>
          </Field>
        )}
        <Field label="Kind">
          <Select value={form.kind} onChange={(e) => set("kind", e.target.value)}>
            <option value="chat">Chat</option>
            <option value="embed">Embeddings</option>
            <option value="rerank">Rerank</option>
            <option value="decision">Decision</option>
          </Select>
        </Field>
        <Field label="Context (tokens)" hint="Empty: the engine's default">
          <Input type="number" min={512} value={form.context} onChange={(e) => set("context", e.target.value)} />
        </Field>
        <Field label="Unload after idle (minutes)" hint="Empty: the engine's default; 0 keeps it loaded">
          <Input type="number" min={0} value={form.ttl} onChange={(e) => set("ttl", e.target.value)} />
        </Field>
        <div className="flex items-end">
          <Switch checked={form.pin} onChange={(v) => set("pin", v)} label="Pinned (never stopped to make room)" />
        </div>
        <div className="sm:col-span-2">
          <ErrorNote error={create.error} />
          <Button type="submit" variant="primary" busy={create.isPending}>
            Create
          </Button>
        </div>
      </form>
    </Card>
  );
}

function Manifests({ deployments }: { deployments: Deployment[] }) {
  const own = deployments.filter((d) => d.engine !== "external" && d.engine !== "strata");  // those set up their models themselves
  const [profile, setProfile] = useState("");
  const [text, setText] = useState("");
  const exported = useMutation({
    mutationFn: () => api.post<{ success: boolean; error?: string; json: string }>("/system/manifest/export", { profile }).then(ok),
  });
  const parsed = (() => {
    try {
      return text.trim() ? JSON.parse(text) : null;
    } catch {
      return undefined;
    }
  })();
  const manifest = parsed && typeof parsed === "object" && !Array.isArray(parsed) ? parsed : null;
  const validate = useMutation({
    mutationFn: ({ manifest }: { text: string; manifest: object }) =>
      api.post<{ success: boolean; error?: string; diffs: Array<{ symbol: string; text: string }>; can_recreate: boolean }>("/system/manifest/validate", { manifest }).then(ok),
  });
  const checked = validate.variables?.text === text ? validate.data : undefined;
  const recreate = useMutation({
    mutationFn: (manifest: object) => api.post<{ success: boolean; error?: string; job: Job }>("/system/manifest/recreate", { manifest }).then(ok),
  });
  return (
    <Card>
      <CardTitle title="Deployment manifests" hint="Write down a deployment (its model file, engine, settings and what was measured here) and set it up the same way on another computer." />
      <div className="flex flex-wrap items-end gap-2">
        <Field label="Deployment">
          <Select value={profile} onChange={(e) => setProfile(e.target.value)}>
            <option value="">Choose…</option>
            {own.map((d) => (
              <option key={d.id} value={d.id}>
                {d.id}
              </option>
            ))}
          </Select>
        </Field>
        <Button disabled={!profile} busy={exported.isPending} onClick={() => exported.mutate()}>
          Export
        </Button>
      </div>
      <ErrorNote className="mt-2" error={exported.error} />
      {exported.data?.json && (
        <div className="mt-2">
          <CodeBlock code={exported.data.json} />
        </div>
      )}
      <div className="mt-4 flex flex-col gap-2 border-t border-line pt-3">
        <Field label="Paste a manifest (JSON) to recreate it here">
          <Textarea rows={5} value={text} onChange={(e) => setText(e.target.value)} className="font-mono text-xs" />
        </Field>
        {parsed === undefined && <p className="text-xs text-bad">That is not valid JSON.</p>}
        {text.trim() && parsed !== undefined && !manifest && <p className="text-xs text-bad">A manifest must be a JSON object.</p>}
        <div className="flex flex-wrap gap-2">
          <Button disabled={!manifest || recreate.isPending} busy={validate.isPending} onClick={() => manifest && validate.mutate({ text, manifest })}>
            Check compatibility
          </Button>
          <Button variant="primary" disabled={!checked?.can_recreate} busy={recreate.isPending} onClick={() => manifest && recreate.mutate(manifest)}>
            Recreate
          </Button>
        </div>
        <ErrorNote error={(validate.variables?.text === text && validate.error) || recreate.error} />
        {checked?.diffs?.map((d) => (
          <p key={d.text} className="text-sm">
            <Badge tone={d.symbol === "ok" ? "good" : d.symbol === "warn" || d.symbol === "bad" ? d.symbol : "muted"} className="mr-1">
              {d.symbol}
            </Badge>
            {d.text}
          </p>
        ))}
        {recreate.data?.job && <JobView jobId={recreate.data.job.id} />}
      </div>
    </Card>
  );
}

export default function RunPage() {
  const [logsFor, setLogsFor] = useState<Deployment | null>(null);
  const [speedupsFor, setSpeedupsFor] = useState<Deployment | null>(null);
  const [show, setShow] = useState<"all" | "running" | "hub">("all");
  const deployments = useQuery({
    queryKey: ["deployments"],
    queryFn: () => api.get<DeploymentsResponse>("/hub/deployments"),
    refetchInterval: 10000,
  });
  const profiles = useQuery({ queryKey: ["profiles"], queryFn: () => api.get<{ default_profile?: string }>("/profiles") });
  const data = deployments.data;
  const namesByDep: Record<string, string[]> = {};
  Object.entries(data?.names || {}).forEach(([name, dep]) => (namesByDep[dep] = [...(namesByDep[dep] || []), name]));
  const list = (data?.deployments || []).filter((d) => (show === "running" ? !!d.running : show === "hub" ? d.source === "hub" : true));
  return (
    <>
      <PageHeader
        title="Run"
        hint="Deployments are a model on an engine with its settings; names are what clients ask for; groups start several together. Everything here also works from the terminal (localdeploy status, run, stop)."
      />
      {data && (
        <Card className="mb-5">
          <MemoryBars budget={data.budget} />
          <p className="mt-2 text-xs text-muted">
            Several models run side by side when they fit; the least recently used idle one is stopped when another needs the room. A model that is answering is never stopped.
          </p>
        </Card>
      )}
      <ErrorNote error={deployments.error} className="mb-4" />
      <div className="grid gap-5 xl:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
        <Card>
          <CardTitle
            title="Deployments"
            actions={
              <Select value={show} onChange={(e) => setShow(e.target.value as typeof show)} aria-label="Show">
                <option value="all">All</option>
                <option value="running">Running</option>
                <option value="hub">Created in LocalDeploy</option>
              </Select>
            }
          />
          {deployments.isLoading ? (
            <Spinner label="Estimating each deployment's memory…" />
          ) : list.length === 0 ? (
            <Empty>No deployments. Get one from Discover or the Library.</Empty>
          ) : (
            <div className="flex flex-col gap-2">
              {list.map((d) => (
                <DeploymentRow key={d.id} dep={d} names={namesByDep[d.id] || []} onLogs={() => setLogsFor(d)} onSpeedups={() => setSpeedupsFor(d)} isDefault={profiles.data?.default_profile === d.id} />
              ))}
            </div>
          )}
        </Card>
        <div className="flex flex-col gap-5">
          {data && <NamesCard data={data} />}
          {data && <GroupsCard data={data} />}
          <SetupWizard />
        </div>
      </div>
      <div className="mt-5 grid gap-5 lg:grid-cols-2">
        <NewDeployment />
        {data && <Manifests deployments={data.deployments} />}
      </div>
      {logsFor && <LogsDialog dep={logsFor} onClose={() => setLogsFor(null)} />}
      {speedupsFor && <SpeedupsDialog dep={speedupsFor} onClose={() => setSpeedupsFor(null)} />}
      <p className="mt-4 text-xs text-muted">VRAM budget: {gb(data?.budget.vram_total_mb)} total, {gb(data?.budget.vram_reserve_mb)} kept free for the desktop.</p>
    </>
  );
}
