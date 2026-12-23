import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Download, KeyRound, RefreshCw, Search } from "lucide-react";
import { api, getToken, ok, setToken, type Budget, type Engine, type HubEvent } from "../lib/api";
import { ago, cn } from "../lib/format";
import { Badge, Button, Card, CardTitle, Field, Input, Select, Switch } from "../components/ui";
import { Empty, ErrorNote, JobView, MemoryBars, Note, PageHeader } from "../components/common";

function Engines() {
  const queryClient = useQueryClient();
  const engines = useQuery({ queryKey: ["engines"], queryFn: () => api.get<{ engines: Engine[] }>("/hub/engines") });
  const [build, setBuild] = useState("");
  const [jobId, setJobId] = useState<string | null>(null);
  const install = useMutation({
    mutationFn: (name: string) =>
      api.post<{ success: boolean; error?: string; job: { id: string } }>(`/hub/engines/${name}/install`, { options: name === "llamacpp" && build ? { backend: build } : {} }).then(ok),
    onSuccess: (data) => setJobId(data.job.id),
  });
  const look = useMutation({
    mutationFn: (name: string) => api.post<{ success: boolean; error?: string }>(`/hub/engines/${name}/look`, {}).then(ok),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ["engines"] }),
  });
  return (
    <Card>
      <CardTitle title="Engines" hint="What runs the models. LocalDeploy installs the official llama.cpp build for this machine and vLLM in WSL; Ollama and Strata have their own installers." />
      <ErrorNote error={engines.error || install.error || look.error} />
      <ul className="flex flex-col gap-2" data-testid="engines">
        {(engines.data?.engines || []).map((e) => (
          <li key={e.name} className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-line px-3 py-2">
            <div className="min-w-0 text-sm">
              <p className="font-medium">
                {e.title} {e.name === "external" ? <Badge>built in</Badge> : e.installed ? <Badge tone="good">{e.version || "installed"}</Badge> : <Badge>{e.installed === null ? "not checked" : "not installed"}</Badge>} {e.running && <Badge tone="accent">running</Badge>}
              </p>
              {e.name === "strata" && !e.installed ? (
                <a href="https://github.com/oney-erge/LocalDeploy/blob/main/docs/STRATA.md" className="text-xs text-accent underline">Strata setup guide</a>
              ) : (
                <p className={cn("text-xs text-muted", e.path && "truncate")} title={e.path}>
                  {e.path || e.notes || e.kinds.join(", ")}
                </p>
              )}
            </div>
            {e.installed === null && (
              <Button size="sm" busy={look.isPending && look.variables === e.name} onClick={() => look.mutate(e.name)}>
                <Search className="h-3.5 w-3.5" aria-hidden /> Look in WSL
              </Button>
            )}
            {(e.name === "llamacpp" || (e.name === "vllm" && e.installed !== null)) && (
              <div className="flex items-center gap-2">
                {e.name === "llamacpp" && (
                  <Select value={build} onChange={(ev) => setBuild(ev.target.value)} aria-label="llama.cpp build">
                    <option value="">Best for this machine</option>
                    <option value="cuda">CUDA (NVIDIA)</option>
                    <option value="vulkan">Vulkan (AMD, Intel)</option>
                    <option value="cpu">CPU only</option>
                  </Select>
                )}
                <Button size="sm" busy={install.isPending && install.variables === e.name} onClick={() => install.mutate(e.name)}>
                  <Download className="h-3.5 w-3.5" aria-hidden /> {e.installed ? "Update" : "Install"}
                </Button>
              </div>
            )}
          </li>
        ))}
      </ul>
      {jobId && (
        <div className="mt-3">
          <JobView jobId={jobId} />
        </div>
      )}
    </Card>
  );
}

type OllamaSettings = { current: Record<string, string | null>; desired: Record<string, string>; differs: Record<string, unknown>; descriptions: Record<string, string> };

function OllamaSettingsCard() {
  const queryClient = useQueryClient();
  const settings = useQuery({ queryKey: ["ollama-settings"], queryFn: () => api.get<OllamaSettings & { success: boolean; error?: string }>("/hub/ollama/settings").then(ok) });
  const [values, setValues] = useState<Record<string, string>>({});
  const [restart, setRestart] = useState(true);
  const apply = useMutation({
    mutationFn: () => api.post<{ success: boolean; error?: string; message?: string }>("/hub/ollama/settings", { values: { ...settings.data?.desired, ...values }, restart }).then(ok),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ["ollama-settings"] }),
  });
  const keys = Object.keys(settings.data?.descriptions || {});
  return (
    <Card>
      <CardTitle title="Ollama server settings" hint="Ollama reads these when it starts. They apply to every model it serves." />
      <ErrorNote error={settings.error || apply.error} />
      <div className="flex flex-col gap-2">
        {keys.map((key) => (
          <Field key={key} label={key} hint={`${settings.data?.descriptions[key]}${settings.data?.current[key] !== undefined ? ` · now ${settings.data?.current[key] ?? "unset"}` : ""}`}>
            <Input value={values[key] ?? settings.data?.desired[key] ?? ""} onChange={(e) => setValues({ ...values, [key]: e.target.value })} />
          </Field>
        ))}
      </div>
      {keys.length > 0 && (
        <div className="mt-3 flex flex-wrap items-center gap-3">
          <Switch checked={restart} onChange={setRestart} label="Restart Ollama to apply" />
          <Button variant="primary" busy={apply.isPending} onClick={() => apply.mutate()}>
            Apply
          </Button>
        </div>
      )}
      {apply.data?.message && <Note className="mt-2">{apply.data.message}</Note>}
    </Card>
  );
}

function TokenCard() {
  const queryClient = useQueryClient();
  const [value, setValue] = useState(getToken());
  const [saved, setSaved] = useState("");
  return (
    <Card>
      <CardTitle title="API token" hint="Only when LocalDeploy was started with API_TOKEN set (needed before exposing it on a network). Kept in this browser." />
      <form
        className="flex flex-wrap items-end gap-2"
        onSubmit={(event) => {
          event.preventDefault();
          const stored = setToken(value.trim());
          setSaved(stored ? "Saved in this browser." : "Set for this page. This browser blocks local storage.");
          queryClient.invalidateQueries();
        }}
      >
        <Field label="Token" className="min-w-56 flex-1">
          <Input type="password" autoComplete="off" value={value} onChange={(e) => setValue(e.target.value)} />
        </Field>
        <Button type="submit">
          <KeyRound className="h-4 w-4" aria-hidden /> Save
        </Button>
      </form>
      {saved && <Note className="mt-2">{saved}</Note>}
      <p className="mt-3 text-xs text-muted">
        Other switches live in <code>.env</code> next to LocalDeploy: <code>OFFLINE=true</code> blocks every download and catalog request, <code>API_HOST</code> and{" "}
        <code>API_PORT</code> set the address. Restart LocalDeploy after changing them.
      </p>
    </Card>
  );
}

type StrataStatus = {
  installed?: boolean;
  version?: { app?: string };
  serving_profiles?: string[];
  monitor?: { reachable?: boolean; ready?: boolean; served_model?: string; speed?: { decode_tok_s?: number | null }; context?: { limit?: number } };
};

function StrataCard() {
  const queryClient = useQueryClient();
  const status = useQuery({ queryKey: ["strata-status"], queryFn: () => api.get<StrataStatus & { success: boolean; error?: string }>("/strata/status"), refetchInterval: 15000 });
  const stop = useMutation({
    mutationFn: () => api.post<{ success: boolean; error?: string }>("/strata/stop", {}).then(ok),
    onSettled: () => queryClient.invalidateQueries({ queryKey: ["strata-status"] }),
  });
  const s = status.data;
  if (!s?.installed) return null;
  const m = s.monitor || {};
  return (
    <Card>
      <CardTitle title="Strata" hint="Runs very large mixture-of-experts models split across GPU, RAM and SSD. Its models are deployments and names like any other." />
      <ErrorNote error={status.error || stop.error} />
      <p className="text-sm">
        Strata {s.version?.app} ·{" "}
        {m.ready ? (
          <>
            <Badge tone="good">serving</Badge> {m.served_model} {m.speed?.decode_tok_s ? `· ${m.speed.decode_tok_s.toFixed(0)} tok/s` : ""}
            {m.context?.limit ? ` · ${Math.round(m.context.limit / 1024)}K context` : ""}
          </>
        ) : m.reachable ? (
          <Badge tone="warn">loading</Badge>
        ) : (
          <Badge>stopped</Badge>
        )}
      </p>
      {(m.ready || m.reachable) && (
        <Button className="mt-3" size="sm" busy={stop.isPending} onClick={() => stop.mutate()}>
          Stop Strata
        </Button>
      )}
    </Card>
  );
}

function Events() {
  const events = useQuery({ queryKey: ["events"], queryFn: () => api.get<{ events: HubEvent[] }>("/hub/events?limit=60"), refetchInterval: 15000 });
  const list = events.data?.events || [];
  return (
    <Card>
      <CardTitle title="Recent events" hint="Starts, stops, crashes and restarts, downloads and checks." />
      {list.length === 0 ? (
        <Empty>Nothing yet.</Empty>
      ) : (
        <ul className="max-h-80 overflow-y-auto text-sm" data-testid="events">
          {list.map((e, i) => (
            <li key={`${e.at}-${i}`} className="border-t border-line py-1.5 first:border-0">
              <span className="text-xs text-muted">{ago(e.at)}</span> <Badge>{e.kind}</Badge> {e.message}
            </li>
          ))}
        </ul>
      )}
    </Card>
  );
}

function ExternalServers() {
  const external = useQuery({ queryKey: ["external"], queryFn: () => api.get<{ servers: Array<{ name: string; url: string; models: string[] }> }>("/hub/external") });
  const servers = external.data?.servers || [];
  return (
    <Card>
      <CardTitle
        title="Servers you run yourself"
        hint="LM Studio, Docker Model Runner, TabbyAPI, KoboldCpp, Jan and llamafile are found on their usual ports. Put one behind a name with a deployment on the external engine (Run → New deployment)."
        actions={
          <Button size="sm" variant="ghost" onClick={() => external.refetch()} aria-label="Look again">
            <RefreshCw className="h-3.5 w-3.5" />
          </Button>
        }
      />
      {servers.length === 0 ? (
        <Empty>None running right now.</Empty>
      ) : (
        <ul className="flex flex-col gap-1 text-sm">
          {servers.map((s) => (
            <li key={s.url}>
              <span className="font-medium">{s.name}</span> <code className="text-xs">{s.url}</code> · {s.models.length} models
            </li>
          ))}
        </ul>
      )}
    </Card>
  );
}

const toGb = (mb?: number | null) => ((mb || 0) / 1024).toFixed(1);

/** The reserve LocalDeploy leaves free for the desktop and other programs (hub.budget). */
function BudgetForm({ budget }: { budget: Budget }) {
  const queryClient = useQueryClient();
  const [vram, setVram] = useState(toGb(budget.vram_reserve_mb));
  const [ram, setRam] = useState(toGb(budget.ram_reserve_mb));
  const save = useMutation({
    mutationFn: (body: Record<string, unknown>) => api.post<{ success: boolean; error?: string; budget: Budget }>("/hub/budget", body).then(ok),
    onSuccess: (data) => {
      setVram(toGb(data.budget.vram_reserve_mb));
      setRam(toGb(data.budget.ram_reserve_mb));
      queryClient.invalidateQueries();  // memory bars, fit badges and recommendations all read the budget
    },
  });
  const hasGpu = !!budget.vram_total_mb && !budget.unified_memory;
  return (
    <form
      className="mt-3 flex flex-col gap-2"
      aria-label="Memory reserve"
      onSubmit={(event) => {
        event.preventDefault();
        save.mutate({ ...(hasGpu ? { vram_reserve_mb: Math.round(Number(vram) * 1024) } : {}), ram_reserve_mb: Math.round(Number(ram) * 1024) });
      }}
    >
      <p className="text-xs text-muted">
        Memory LocalDeploy leaves free for the desktop, games and other programs. Less lets bigger models start; too little and the rest of
        the machine can stutter.
      </p>
      <div className="flex flex-wrap items-end gap-2">
        {hasGpu && (
          <Field label="Keep free on the GPU (GB)">
            <Input type="number" min={0} step={0.5} value={vram} onChange={(e) => { setVram(e.target.value); save.reset(); }} className="w-32" />
          </Field>
        )}
        <Field label="Keep free in RAM (GB)">
          <Input type="number" min={0} step={0.5} value={ram} onChange={(e) => { setRam(e.target.value); save.reset(); }} className="w-32" />
        </Field>
        <Button type="submit" variant="primary" busy={save.isPending && !save.variables?.reset}>Save reserve</Button>
        <Button type="button" variant="ghost" busy={save.isPending && !!save.variables?.reset} onClick={() => save.mutate({ reset: true })}>
          Use defaults
        </Button>
      </div>
      {save.isSuccess && <p role="status" className="text-sm text-good">Saved. Models start against the new reserve.</p>}
      <ErrorNote error={save.error} />
    </form>
  );
}

export default function SettingsPage() {
  const running = useQuery({ queryKey: ["running"], queryFn: () => api.get<{ budget: Budget }>("/hub/running") });
  const budget = running.data?.budget;
  return (
    <>
      <PageHeader title="Settings" hint="Engines, Ollama's server settings, the memory budget, the API token, and what happened recently." />
      <div className="grid gap-5 lg:grid-cols-2">
        <Engines />
        <Card>
          <CardTitle
            title="Memory budget"
            hint="The scheduler starts a model only when it fits within this budget: everything the machine has, minus a reserve for the desktop and other programs."
          />
          <MemoryBars budget={budget} />
          {budget && <BudgetForm budget={budget} />}
        </Card>
        <OllamaSettingsCard />
        <TokenCard />
        <StrataCard />
        <ExternalServers />
        <div className="lg:col-span-2">
          <Events />
        </div>
      </div>
    </>
  );
}
