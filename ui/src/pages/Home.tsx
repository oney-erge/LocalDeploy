import { useEffect, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Link, useSearchParams } from "react-router";
import { Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip as ChartTooltip, XAxis, YAxis } from "recharts";
import { CheckCircle2, Cpu, Sparkles, Square, Wrench } from "lucide-react";
import { api, ok, type Budget, type DoctorIssue, type Engine, type Pick, type Recommendations, type Resident } from "../lib/api";
import { ago, gb, USE_CASES } from "../lib/format";
import { Badge, Button, Card, CardTitle, Dialog, Field, Select, Spinner } from "../components/ui";
import { BetterIfFreed, Empty, ErrorNote, JobView, MemoryBars, Note, PageHeader, Working } from "../components/common";
import { GetAndRun } from "../components/GetAndRun";

type Hardware = {
  gpus: Array<{ name: string; backend: string; vram_total_mb: number; unified_memory?: boolean }>;
  system: { cpu_model?: string; logical_cores?: number; ram_total_mb?: number };
};

type MonitorSample = { ts: number; vram_used_mb?: number; vram_total_mb?: number; ram_used_mb?: number; ram_total_mb?: number; cpu_percent?: number; gpu_utilization_pct?: number };

type PickRequest = { useCase: string; prefer: string };

// The quick chat's model: small enough to try in a minute or two, good enough that a first answer makes sense (SmolLM2
// 135M, the earlier starter, answered "what can you help me with?" as a mental-health helpline). It also reads images
// (Get & run adds its 207 MB vision projector), and it starts without a thinking step so the first answer comes at once,
// even on a CPU; Chat's Reasoning switch still turns thinking on.
const STARTER_MODEL = {
  ref: "hf:unsloth/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q4_K_M.gguf",
  engine: "llamacpp",
  quant: "Q4_K_M",
  size_bytes: 532517120,
};
// Its vision projector, which Get & run downloads with it: known here, so the size shown never changes once it opens.
const STARTER_PROJECTOR = { path: "mmproj-BF16.gguf", size: 207346528 };

function PickBest({ compact, onReview }: { compact?: boolean; onReview: (request: PickRequest) => void }) {
  // A first model is most often for chatting; the full card keeps coding agents first.
  const [useCase, setUseCase] = useState(compact ? "chat" : "coding");
  const [prefer, setPrefer] = useState("balanced");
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
        <Button variant={compact ? "secondary" : "primary"} size={compact ? "md" : "lg"} onClick={() => onReview({ useCase, prefer })}>
          <Sparkles className="h-4 w-4" aria-hidden />
          Pick the best model for me
        </Button>
      </div>
      {!compact && <p className="text-sm text-muted">{USE_CASES.find((u) => u.id === useCase)?.hint}. Review the recommended model before you download or start it.</p>}
    </div>
  );
}

function Recommendation({ useCase, prefer, onClose }: PickRequest & { onClose: () => void }) {
  const recommendation = useQuery({
    queryKey: ["recommend", useCase, prefer, 1],
    queryFn: ({ signal }) => api.get<Recommendations>(`/hub/recommend?use_case=${useCase}&prefer=${prefer}&limit=1`, signal).then(ok),
  });
  const [chosen, setChosen] = useState<Pick | null>(null);
  const pick = chosen || recommendation.data?.picks[0];
  return (
    <Dialog open onOpenChange={(open) => !open && onClose()} title={pick?.model.name || "Recommended model"} description={pick?.reason}>
      {recommendation.isPending ? (
        <Working label="Finding a model for this machine…" detail="Reads the Ollama library and the top candidates' model headers online. The first time takes up to half a minute; after that it is quick." />
      ) : recommendation.isError ? (
        <>
          <ErrorNote error={recommendation.error} />
          <Button className="mt-3" busy={recommendation.isFetching} onClick={() => recommendation.refetch()}>Try again</Button>
        </>
      ) : pick ? (
        <div className="flex flex-col gap-3">
          {!chosen && <BetterIfFreed better={recommendation.data?.better_if_freed} picks={recommendation.data?.picks || []} onOpen={setChosen} />}
          <GetAndRun key={pick.variant.ref} variant={pick.variant} useCase={useCase} pick={pick} onClose={onClose} />
        </div>
      ) : (
        <Empty>No model fits this use case. <Link className="font-medium text-accent underline" to="/discover" onClick={onClose}>Browse models</Link></Empty>
      )}
    </Dialog>
  );
}

function Onboarding({ engines, engineError, retryEngines, onReview, onQuickStart }: {
  engines?: Engine[];
  engineError: unknown;
  retryEngines: () => void;
  onReview: (request: PickRequest) => void;
  onQuickStart: () => void;
}) {
  const hardware = useQuery({ queryKey: ["hardware"], queryFn: () => api.get<Hardware>("/system/hardware") });
  const [installJob, setInstallJob] = useState<string | null>(null);
  const [installing, setInstalling] = useState(false);
  const install = useMutation({
    mutationFn: (name: string) => api.post<{ success: boolean; error?: string; job: { id: string } }>(`/hub/engines/${name}/install`, {}).then(ok),
    onSuccess: (data) => {
      setInstallJob(data.job.id);
      setInstalling(true);
    },
  });
  const llama = engines?.find((e) => e.name === "llamacpp");
  const ollama = engines?.find((e) => e.name === "ollama");
  const gpus = hardware.data?.gpus || [];
  return (
    <Card className="border-accent/40" data-testid="onboarding">
      <CardTitle
        title="Welcome. Your first model in three steps"
        hint="Models run on this computer: what you type stays here, and they work offline once downloaded. LocalDeploy is free and open source."
      />
      <ol className="flex flex-col gap-4">
        <li className="flex gap-3">
          <Cpu className="mt-0.5 h-5 w-5 shrink-0 text-accent" aria-hidden />
          <div className="text-sm">
            <p className="font-medium">1. This machine</p>
            {hardware.isLoading ? (
              <Spinner label="Reading the hardware…" />
            ) : hardware.isError ? (
              <><ErrorNote error={hardware.error} /><Button size="sm" className="mt-2" onClick={() => hardware.refetch()}>Retry hardware check</Button></>
            ) : (
              <div className="text-muted">
                <p>{hardware.data?.system?.cpu_model || "CPU"} · {gb(hardware.data?.system?.ram_total_mb, 0)} RAM</p>
                {gpus.length ? gpus.map((gpu, index) => (
                  <p key={`${gpu.name}-${index}`}>{gpu.name} · {gpu.backend}{gpu.unified_memory ? " · shared memory" : gpu.vram_total_mb ? ` · ${gb(gpu.vram_total_mb, 0)} VRAM` : ""}</p>
                )) : <p>No supported GPU detected. CPU inference is available.</p>}
              </div>
            )}
          </div>
        </li>
        <li className="flex gap-3">
          <Wrench className="mt-0.5 h-5 w-5 shrink-0 text-accent" aria-hidden />
          <div className="flex-1 text-sm">
            <p className="font-medium">2. An engine</p>
            {/* Each engine on its own line: Ollama alone cannot run the GGUF files most of Discover offers. */}
            {engineError ? (
              <><ErrorNote error={engineError} /><Button size="sm" className="mt-2" onClick={retryEngines}>Retry engine check</Button></>
            ) : !engines ? <Spinner label="Checking engines…" /> : llama?.installed ? (
              <p className="text-muted">llama.cpp {llama.version || ""} installed.</p>
            ) : (
              <div className="flex flex-wrap items-center gap-2">
                <p className="text-muted">The program that runs models. Get &amp; run installs it with your first model, built for this machine; you can also install it now.</p>
                <Button busy={install.isPending} disabled={installing} onClick={() => install.mutate("llamacpp")}>
                  Install llama.cpp
                </Button>
              </div>
            )}
            {ollama?.installed && <p className="text-muted">Ollama installed: its models run too.</p>}
            <ErrorNote error={install.error} />
            {installJob && <JobView jobId={installJob} compact onDone={() => setInstalling(false)} />}
          </div>
        </li>
        <li className="flex gap-3">
          <Sparkles className="mt-0.5 h-5 w-5 shrink-0 text-accent" aria-hidden />
          <div className="flex-1 text-sm">
            <p className="mb-2 font-medium">3. A model</p>
            <Button variant="primary" onClick={onQuickStart}>Start a quick chat</Button>
            <p className="mb-4 mt-2 text-muted">A small model (0.7 GB) to try LocalDeploy in a minute or two. Or pick a model for what you need:</p>
            <PickBest compact onReview={onReview} />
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
          <Button size="sm" disabled={running.length === 0} busy={free.isPending} onClick={() => free.mutate()} title="Unload every model LocalDeploy loaded">
            Free memory
          </Button>
        }
      />
      <MemoryBars budget={budget} />
      <ErrorNote className="mt-3" error={stop.error || free.error} />
      {free.data?.message && <Note className="mt-3">{free.data.message}</Note>}
      <div className="mt-4 flex flex-col gap-2" data-testid="running">
        {running.length === 0 ? (
          <Empty>Nothing is loaded. A model starts when you chat with it or an app asks for it.</Empty>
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

function Doctor({ engineInstallShown }: { engineInstallShown: boolean }) {
  const queryClient = useQueryClient();
  const doctor = useQuery({ queryKey: ["doctor"], queryFn: () => api.get<{ issues: DoctorIssue[] }>("/hub/doctor") });
  // A fix that takes a while (installing llama.cpp) runs as a job: follow it under its issue until it ends.
  const [fixJobs, setFixJobs] = useState<Record<string, string>>({});
  const [fixEnded, setFixEnded] = useState<Record<string, boolean>>({});  // failed or cancelled: the button retries
  const fix = useMutation({
    mutationFn: (id: string) =>
      api.post<{ success: boolean; error?: string; result?: { job?: { id?: string } } }>("/hub/doctor/fix", { fix: id }).then(ok),
    onSuccess: (data, id) => {
      const jobId = data.result?.job?.id;
      if (jobId) {
        setFixJobs((jobs) => ({ ...jobs, [id]: jobId }));
        setFixEnded((ended) => ({ ...ended, [id]: false }));
      }
    },
    onSettled: () => queryClient.invalidateQueries({ queryKey: ["doctor"] }),
  });
  const issues = (doctor.data?.issues || []).filter((issue) => !engineInstallShown || issue.id !== "llamacpp-missing");
  return (
    <Card>
      <CardTitle title="Setup check" hint="Configuration problems, each with a fix. Fixes keep a backup of what they change." />
      <ErrorNote error={doctor.error || fix.error} />
      {doctor.isError ? (
        <Button size="sm" className="mt-2" onClick={() => doctor.refetch()}>Retry setup check</Button>
      ) : doctor.isPending ? (
        <Spinner label="Checking setup…" />
      ) : issues.length === 0 ? (
        <p className="flex items-center gap-2 text-sm text-good">
          <CheckCircle2 className="h-4 w-4" aria-hidden /> {engineInstallShown ? "Nothing else to set up." : "No problems found."}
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
              {issue.fix?.id && (!fixJobs[issue.fix.id] || fixEnded[issue.fix.id]) && (
                <Button size="sm" className="h-auto min-h-7 py-1 text-left whitespace-normal" busy={fix.isPending && fix.variables === issue.fix.id} onClick={() => fix.mutate(issue.fix!.id!)}>
                  {issue.fix.label || "Fix"}
                </Button>
              )}
              {issue.fix?.id && fixJobs[issue.fix.id] && (
                <div className="w-full">
                  <JobView jobId={fixJobs[issue.fix.id]} compact onDone={() => setFixEnded((ended) => ({ ...ended, [issue.fix!.id!]: true }))} />
                </div>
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
  const requests = (monitor.data?.requests || []).slice(0, 6);  // the gateway sends the newest first
  return (
    <Card>
      <CardTitle title="Monitor" hint="Memory and load over the last minutes, sampled every 5 seconds while this page is open." />
      <ErrorNote error={monitor.error} />
      {(monitor.data?.alerts || []).map((a) => (
        <Note key={a.text} className="mb-2">
          {a.text}
        </Note>
      ))}
      <div className="h-48" aria-label="Memory and load over time">
        {monitor.isError && !samples.length ? <p className="py-3 text-sm text-muted">Waiting for the next sample.</p> : samples.length < 3 ? (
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
  const [review, setReview] = useState<PickRequest | null>(null);
  // ?start=quick-chat (Chat's empty page links here) opens the quick chat straight away.
  const [params, setParams] = useSearchParams();
  const [quickStart, setQuickStart] = useState(params.get("start") === "quick-chat");
  useEffect(() => {
    if (params.has("start")) setParams((current) => { current.delete("start"); return current; }, { replace: true });
  }, [params, setParams]);
  const running = useQuery({
    queryKey: ["running"],
    queryFn: () => api.get<{ running: Resident[]; budget: Budget; names?: Record<string, string> }>("/hub/running"),
    refetchInterval: 5000,
  });
  const engines = useQuery({ queryKey: ["engines"], queryFn: () => api.get<{ engines: Engine[] }>("/hub/engines") });
  const firstRun = running.isSuccess && Object.keys(running.data.names || {}).length === 0 && running.data.running.length === 0;
  return (
    <>
      <PageHeader title="Home" hint="What is running, how much memory is free, and the quickest way to a model that fits this machine." />
      <div className="grid gap-5 lg:grid-cols-2">
        {firstRun && (
          <div className="lg:col-span-2">
            <Onboarding engines={engines.data?.engines} engineError={engines.error} retryEngines={() => engines.refetch()} onReview={setReview} onQuickStart={() => setQuickStart(true)} />
          </div>
        )}
        {running.data ? (
          <Running running={running.data.running} budget={running.data.budget} names={running.data.names || {}} />
        ) : (
          <Card>
            <CardTitle title="Running now" />
            {running.isError ? (
              <><ErrorNote error={running.error} /><Button className="mt-3" onClick={() => running.refetch()}>Retry checking running models</Button></>
            ) : <Spinner label="Checking running models…" />}
          </Card>
        )}
        {running.isSuccess && !firstRun && (
          <Card>
            <CardTitle title="Pick the best model for me" hint="Ranks both available downloads and models already on this disk for your use case." />
            <PickBest onReview={setReview} />
          </Card>
        )}
        {/* While the welcome card checks the engines it speaks for llama.cpp; Setup check said it again for a few seconds. */}
        <Doctor engineInstallShown={firstRun && (engines.isPending || (engines.isSuccess && engines.data.engines.some((engine) => engine.name === "llamacpp" && !engine.installed)))} />
        <Monitor />
      </div>
      {review && <Recommendation {...review} onClose={() => setReview(null)} />}
      {quickStart && (
        <Dialog open onOpenChange={(open) => !open && setQuickStart(false)} title="Start a quick chat" description="Qwen3.5 0.8B is a small model that answers right away and can read images. For better answers, pick a larger model for what you need.">
          <GetAndRun variant={STARTER_MODEL} useCase="chat" title="Qwen3.5 0.8B" reasoning="off" projector={STARTER_PROJECTOR} onClose={() => setQuickStart(false)} />
        </Dialog>
      )}
    </>
  );
}
