import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip as ChartTooltip, XAxis, YAxis } from "recharts";
import { CheckCircle2, Cpu, Sparkles, Square, Wrench } from "lucide-react";
import { api, ok, type Budget, type DoctorIssue, type Engine, type Resident } from "../lib/api";
import { ago, gb, USE_CASES } from "../lib/format";
import { Badge, Button, Card, CardTitle, Field, Select } from "../components/ui";
import { Empty, ErrorNote, JobView, MemoryBars, Note, PageHeader } from "../components/common";

type Hardware = {
  gpus: Array<{ name: string; vendor: string; backend: string; vram_total_mb: number }>;
  system: { cpu_model?: string; logical_cores?: number; ram_total_mb?: number };
};

type MonitorSample = { ts: number; vram_used_mb?: number; vram_total_mb?: number; ram_used_mb?: number; ram_total_mb?: number; cpu_percent?: number; gpu_utilization_pct?: number };

function PickBest({ compact }: { compact?: boolean }) {
  const [useCase, setUseCase] = useState("coding");
  const [prefer, setPrefer] = useState("balanced");
  const [jobId, setJobId] = useState<string | null>(null);
  const pick = useMutation({
    mutationFn: () => api.post<{ success: boolean; error?: string; job: { id: string } }>("/hub/pick-best", { use_case: useCase, prefer }).then(ok),
    onSuccess: (data) => setJobId(data.job.id),
  });
  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-end gap-3">
        <Field label="For">
          <Select value={useCase} onChange={(e) => setUseCase(e.target.value)} aria-label="Use case">
            {USE_CASES.map((u) => (
              <option key={u.id} value={u.id}>
                {u.label}
              </option>
            ))}
          </Select>
        </Field>
        <Field label="Prefer">
          <Select value={prefer} onChange={(e) => setPrefer(e.target.value)} aria-label="Prefer">
            <option value="balanced">Balanced</option>
            <option value="quality">Quality</option>
            <option value="speed">Speed</option>
          </Select>
        </Field>
        <Button variant="primary" size={compact ? "md" : "lg"} busy={pick.isPending} onClick={() => pick.mutate()}>
          <Sparkles className="h-4 w-4" aria-hidden />
          Pick the best model for me
        </Button>
      </div>
      {!compact && <p className="text-sm text-muted">{USE_CASES.find((u) => u.id === useCase)?.hint}. It downloads the top pick for this machine, starts it, checks its speed and quality, and gives it a name such as local/coder.</p>}
      <ErrorNote error={pick.error} />
      {jobId && <JobView jobId={jobId} />}
    </div>
  );
}

function Onboarding({ engines }: { engines: Engine[] }) {
  const hardware = useQuery({ queryKey: ["hardware"], queryFn: () => api.get<Hardware>("/system/hardware") });
  const [installJob, setInstallJob] = useState<string | null>(null);
  const install = useMutation({
    mutationFn: (name: string) => api.post<{ success: boolean; error?: string; job: { id: string } }>(`/hub/engines/${name}/install`, {}).then(ok),
    onSuccess: (data) => setInstallJob(data.job.id),
  });
  const llama = engines.find((e) => e.name === "llamacpp");
  const ollama = engines.find((e) => e.name === "ollama");
  const gpu = hardware.data?.gpus?.[0];
  return (
    <Card className="border-accent/40" data-testid="onboarding">
      <CardTitle title="Welcome. Three steps to your first model" hint="LocalDeploy reads this machine, makes sure an engine is installed, and picks a model that fits." />
      <ol className="flex flex-col gap-4">
        <li className="flex gap-3">
          <Cpu className="mt-0.5 h-5 w-5 shrink-0 text-accent" aria-hidden />
          <div className="text-sm">
            <p className="font-medium">1. This machine</p>
            {hardware.isLoading ? (
              <p className="text-muted">Reading the hardware…</p>
            ) : (
              <p className="text-muted">
                {gpu ? `${gpu.name} (${gb(gpu.vram_total_mb, 0)} ${gpu.backend})` : "No GPU found: models run on the CPU"} · {hardware.data?.system?.cpu_model || "CPU"} ·{" "}
                {gb(hardware.data?.system?.ram_total_mb, 0)} RAM
              </p>
            )}
          </div>
        </li>
        <li className="flex gap-3">
          <Wrench className="mt-0.5 h-5 w-5 shrink-0 text-accent" aria-hidden />
          <div className="flex-1 text-sm">
            <p className="font-medium">2. An engine</p>
            {/* Each engine on its own line: Ollama alone cannot run the GGUF files most of Discover offers. */}
            {llama?.installed ? (
              <p className="text-muted">llama.cpp {llama.version || ""} installed.</p>
            ) : (
              <div className="flex flex-wrap items-center gap-2">
                <p className="text-muted">llama.cpp runs GGUF models from Hugging Face. LocalDeploy installs the official build for this machine (CUDA, Vulkan, Metal or CPU); Get &amp; run also installs it when a model needs it.</p>
                <Button busy={install.isPending} onClick={() => install.mutate("llamacpp")}>
                  Install llama.cpp
                </Button>
              </div>
            )}
            {ollama?.installed && <p className="text-muted">Ollama installed: its models run too.</p>}
            <ErrorNote error={install.error} />
            {installJob && <JobView jobId={installJob} compact />}
          </div>
        </li>
        <li className="flex gap-3">
          <Sparkles className="mt-0.5 h-5 w-5 shrink-0 text-accent" aria-hidden />
          <div className="flex-1 text-sm">
            <p className="mb-2 font-medium">3. A model</p>
            <PickBest compact />
          </div>
        </li>
      </ol>
    </Card>
  );
}

function Running({ running, budget, names }: { running: Resident[]; budget?: Budget; names: Record<string, string> }) {
  const queryClient = useQueryClient();
  const stop = useMutation({
    mutationFn: (id: string) => api.post<{ success: boolean; error?: string }>(`/hub/deployments/${encodeURIComponent(id)}/stop`).then(ok),
    onSettled: () => queryClient.invalidateQueries({ queryKey: ["running"] }),
  });
  const free = useMutation({
    mutationFn: () => api.post<{ success: boolean; error?: string; message?: string }>("/models/free").then(ok),
    onSettled: () => queryClient.invalidateQueries({ queryKey: ["running"] }),
  });
  return (
    <Card>
      <CardTitle
        title="Running now"
        hint="What holds GPU and RAM. Idle models unload on their own; the least recently used one makes room when needed."
        actions={
          <Button size="sm" busy={free.isPending} onClick={() => free.mutate()} title="Unload every model LocalDeploy loaded">
            Free memory
          </Button>
        }
      />
      <MemoryBars budget={budget} />
      <ErrorNote className="mt-3" error={stop.error || free.error} />
      {free.data?.message && <Note className="mt-3">{free.data.message}</Note>}
      <div className="mt-4 flex flex-col gap-2" data-testid="running">
        {running.length === 0 ? (
          <Empty>Nothing is loaded. A name loads its model on the first request.</Empty>
        ) : (
          running.map((r) => (
            <div key={r.dep_id} className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-line px-3 py-2">
              <div className="min-w-0">
                <div className="flex flex-wrap items-center gap-2">
                  {/* The name a client asked for (local/chat) reads better than the deployment id it points at. */}
                  <span className="font-medium" data-deployment={r.dep_id}>
                    {Object.keys(names).filter((n) => names[n] === r.dep_id).join(", ") || r.dep_id}
                  </span>
                  <Badge>{r.engine}</Badge>
                  {r.busy && <Badge tone="accent">answering</Badge>}
                  {r.pinned && <Badge>pinned</Badge>}
                  {r.status && r.status !== "running" && <Badge tone="warn">{r.status}</Badge>}
                </div>
                <p className="mt-0.5 truncate text-xs text-muted">
                  {r.model} · {gb(r.vram_mb)} VRAM{r.approximate ? " (approx.)" : ""} · {gb(r.ram_mb)} RAM · used {ago(r.last_used)}
                  {r.ttl_minutes ? ` · unloads after ${r.ttl_minutes} min idle` : ""}
                </p>
              </div>
              <Button size="sm" variant="ghost" onClick={() => stop.mutate(r.dep_id)} busy={stop.isPending && stop.variables === r.dep_id}>
                <Square className="h-3.5 w-3.5" aria-hidden />
                Stop
              </Button>
            </div>
          ))
        )}
      </div>
    </Card>
  );
}

function Doctor() {
  const queryClient = useQueryClient();
  const doctor = useQuery({ queryKey: ["doctor"], queryFn: () => api.get<{ issues: DoctorIssue[] }>("/hub/doctor") });
  const fix = useMutation({
    mutationFn: (id: string) => api.post<{ success: boolean; error?: string }>("/hub/doctor/fix", { fix: id }).then(ok),
    onSettled: () => queryClient.invalidateQueries({ queryKey: ["doctor"] }),
  });
  const issues = doctor.data?.issues || [];
  return (
    <Card>
      <CardTitle title="Setup check" hint="Configuration problems, each with a fix. Fixes keep a backup of what they change." />
      <ErrorNote error={doctor.error || fix.error} />
      {issues.length === 0 && !doctor.isLoading ? (
        <p className="flex items-center gap-2 text-sm text-good">
          <CheckCircle2 className="h-4 w-4" aria-hidden /> No problems found.
        </p>
      ) : (
        <ul className="flex flex-col gap-2" data-testid="doctor-issues">
          {issues.map((issue) => (
            <li key={issue.id} className="flex flex-wrap items-start justify-between gap-2 rounded-lg border border-line px-3 py-2">
              <div className="min-w-0 text-sm">
                <p className="font-medium">
                  <Badge tone={issue.severity === "error" ? "bad" : "warn"} className="mr-2">
                    {issue.severity}
                  </Badge>
                  {issue.title}
                </p>
                <p className="mt-1 text-muted">{issue.detail}</p>
              </div>
              {issue.fix?.id && (
                <Button size="sm" busy={fix.isPending && fix.variables === issue.fix.id} onClick={() => fix.mutate(issue.fix!.id!)}>
                  {issue.fix.label || "Fix"}
                </Button>
              )}
            </li>
          ))}
        </ul>
      )}
    </Card>
  );
}

function Monitor() {
  const monitor = useQuery({
    queryKey: ["monitor"],
    queryFn: () => api.get<{ history?: { hardware?: MonitorSample[] }; alerts?: Array<{ level: string; text: string }>; requests?: Array<{ ts: number; profile?: string; model?: string; tokens_per_second?: number; elapsed_seconds?: number; success: boolean }> }>("/system/monitor"),
    refetchInterval: 5000,
  });
  const samples = (monitor.data?.history?.hardware || []).map((s) => ({
    t: new Date(s.ts * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" }),
    VRAM: s.vram_total_mb ? Math.round(((s.vram_used_mb || 0) / s.vram_total_mb) * 100) : null,
    RAM: s.ram_total_mb ? Math.round(((s.ram_used_mb || 0) / s.ram_total_mb) * 100) : null,
    CPU: s.cpu_percent ?? null,
    GPU: s.gpu_utilization_pct ?? null,
  }));
  const requests = (monitor.data?.requests || []).slice(-6).reverse();
  return (
    <Card>
      <CardTitle title="Monitor" hint="Memory and load over the last minutes, sampled every 5 seconds while this page is open." />
      {(monitor.data?.alerts || []).map((a) => (
        <Note key={a.text} className="mb-2">
          {a.text}
        </Note>
      ))}
      <div className="h-48" aria-label="Memory and load over time">
        {samples.length < 3 ? (
          // Two points draw a misleading straight line (the first CPU reading is often the startup's 100%).
          <p className="flex h-full items-center justify-center text-sm text-muted">Collecting samples, one every 5 seconds…</p>
        ) : (
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={samples} margin={{ left: -20, right: 8, top: 8 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="var(--color-line)" />
            <XAxis dataKey="t" tick={{ fontSize: 10, fill: "var(--color-muted)" }} minTickGap={40} />
            <YAxis domain={[0, 100]} tick={{ fontSize: 10, fill: "var(--color-muted)" }} unit="%" />
            <ChartTooltip contentStyle={{ background: "var(--color-panel)", border: "1px solid var(--color-line)", fontSize: 12 }} />
            <Area type="monotone" dataKey="VRAM" stroke="#2f6df6" fill="#2f6df6" fillOpacity={0.12} isAnimationActive={false} />
            <Area type="monotone" dataKey="RAM" stroke="#1f9d55" fill="#1f9d55" fillOpacity={0.1} isAnimationActive={false} />
            <Area type="monotone" dataKey="GPU" stroke="#c27c0e" fill="none" isAnimationActive={false} />
            <Area type="monotone" dataKey="CPU" stroke="#8a63d2" fill="none" isAnimationActive={false} />
          </AreaChart>
        </ResponsiveContainer>
        )}
      </div>
      {requests.length > 0 && (
        <div className="mt-3 overflow-x-auto">
          <table className="w-full text-sm">
            <caption className="sr-only">Recent requests</caption>
            <thead className="text-left text-xs text-muted">
              <tr>
                <th className="py-1 font-medium">When</th>
                <th className="font-medium">Model</th>
                <th className="font-medium">Time</th>
                <th className="font-medium">Speed</th>
              </tr>
            </thead>
            <tbody>
              {requests.map((r) => (
                <tr key={`${r.ts}-${r.model}`} className="border-t border-line">
                  <td className="py-1">{ago(r.ts)}</td>
                  <td>{r.profile || r.model}</td>
                  <td>{r.elapsed_seconds ? `${r.elapsed_seconds.toFixed(1)} s` : "–"}</td>
                  <td>{r.success ? (r.tokens_per_second ? `${r.tokens_per_second.toFixed(1)} tok/s` : "–") : <Badge tone="bad">failed</Badge>}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Card>
  );
}

export default function HomePage() {
  const running = useQuery({
    queryKey: ["running"],
    queryFn: () => api.get<{ running: Resident[]; budget: Budget; names?: Record<string, string> }>("/hub/running"),
    refetchInterval: 5000,
  });
  const engines = useQuery({ queryKey: ["engines"], queryFn: () => api.get<{ engines: Engine[] }>("/hub/engines") });
  const names = useQuery({ queryKey: ["names-count"], queryFn: () => api.get<{ names: string[] }>("/hub/clients") });
  const firstRun = !names.isLoading && (names.data?.names?.length || 0) === 0;
  return (
    <>
      <PageHeader title="Home" hint="What is running, how much memory is free, and the quickest way to a model that fits this machine." />
      <ErrorNote error={running.error} className="mb-4" />
      <div className="grid gap-5 lg:grid-cols-2">
        {firstRun && engines.data && (
          <div className="lg:col-span-2">
            <Onboarding engines={engines.data.engines} />
          </div>
        )}
        <Running running={running.data?.running || []} budget={running.data?.budget} names={running.data?.names || {}} />
        {!firstRun && (
          <Card>
            <CardTitle title="Pick the best model for me" hint="Ranks the curated list, the models on this disk and popular ones for a use case, then gets, runs and checks the top pick." />
            <PickBest />
          </Card>
        )}
        <Doctor />
        <Monitor />
      </div>
    </>
  );
}
