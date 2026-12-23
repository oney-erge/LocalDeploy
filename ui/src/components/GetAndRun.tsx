import { useRef, useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { Link } from "react-router";
import { Download } from "lucide-react";
import { api, ok, type Engine, type Job, type Pick, type Variant } from "../lib/api";
import { bytes, gb, seconds } from "../lib/format";
import { Button, Field, Input, Select, buttonStyles } from "./ui";
import { ErrorNote, JobView, Note, MemoryNeeded } from "./common";

const DEFAULT_NAME: Record<string, string> = {
  coding: "local/coder",
  chat: "local/chat",
  vision: "local/vision",
  long: "local/long",
  fast: "local/fast",
  embed: "local/embed",
  rerank: "local/rerank",
  decision: "local/router",
};

export function GetAndRun({ variant, useCase, pick, projector, title, reasoning, onClose }: {
  variant: Variant;
  useCase: string;
  pick?: Pick;
  projector?: { path: string; size: number };  // downloaded too when the model runs as a chat model (llama.cpp)
  title?: string; // the model's name, for the job's label ("Get & run Qwen3.5 0.8B")
  reasoning?: "on" | "off"; // a llama.cpp chat model's default when a request does not ask (the quick chat: off)
  onClose?: () => void;
}) {
  const [name, setName] = useState(DEFAULT_NAME[useCase] || "local/chat");
  const [confirmedTarget, setConfirmedTarget] = useState("");
  const [jobId, setJobId] = useState<string | null>(null);
  const [terminal, setTerminal] = useState<Job["state"]>();
  // The last run failed only because of the RAM LocalDeploy keeps free for other programs (scheduler.NoRoom.use_reserve).
  const [reserveOnly, setReserveOnly] = useState(false);
  const [check, setCheck] = useState(false);
  const decision = useCase === "decision";
  const [device, setDevice] = useState(pick?.get_and_run.device || "auto");
  const quantize = pick?.get_and_run.quantize || variant.quantize || undefined;
  const names = useQuery({
    queryKey: ["running"],
    queryFn: () => api.get<{ names: Record<string, string> }>("/hub/running"),
  });
  const existing = names.data?.names?.[name.trim()];
  const mustConfirm = !!existing && confirmedTarget !== existing;
  const start = useMutation({
    mutationFn: (useReserve: boolean) =>
      api.post<{ success: boolean; error?: string; job: { id: string } }>("/hub/get-and-run", {
        ref: variant.ref,
        engine: variant.engine,
        use_case: useCase,
        context: pick?.context,
        name: name.trim() || undefined,
        check: check || decision, // a decision check is one question: always worth it
        device: decision ? device : undefined,
        quantize,
        use_reserve: useReserve || undefined,
        reasoning: variant.engine === "llamacpp" ? reasoning : undefined,
        title: title || pick?.model.name || undefined,
      }).then(ok),
    onSuccess: ({ job }) => {
      setJobId(job.id);
      setTerminal(undefined);
      setReserveOnly(false);
    },
  });
  const active = start.isPending || (!!jobId && !terminal);
  const done = terminal === "done";
  const retry = terminal === "failed" || terminal === "cancelled";
  // The server adds the repo's first vision projector for chat kinds (getrun.KIND_FOR_USE_CASE: embed, rerank and
  // decision are not) when it downloads a llama.cpp file. Discover passes it in; a pick from Home reads the repo here.
  const chatKind = variant.engine === "llamacpp" && !["embed", "rerank", "decision"].includes(useCase);
  const hfRepo = variant.ref.startsWith("hf:") ? variant.ref.slice(3).split("/").slice(0, 2).join("/") : "";
  const listing = useQuery({
    queryKey: ["browse-files", hfRepo],
    queryFn: () => api.get<{ projectors?: { path: string; size: number }[] }>(`/hub/browse/files?repo=${encodeURIComponent(hfRepo)}`),
    enabled: chatKind && !projector && pick?.projector === undefined && !!hfRepo && !pick?.installed,
    staleTime: 10 * 60_000,
    retry: false,
  });
  const fromPick = pick?.projector && !pick.projector.on_disk ? pick.projector : null;
  const withProjector = chatKind ? projector || fromPick || (pick?.projector === undefined ? listing.data?.projectors?.[0] : null) || null : null;
  const size = !variant.size_bytes
    ? "Size unavailable"
    : withProjector
      ? `${bytes(variant.size_bytes + withProjector.size)} (model ${bytes(variant.size_bytes)}, vision projector ${bytes(withProjector.size)})`
      : bytes(variant.size_bytes);
  const chatsAfter = !["embed", "rerank", "decision"].includes(useCase);
  // The first llama.cpp model also brings the engine: say so before the download runs past the size shown above.
  const engines = useQuery({ queryKey: ["engines"], queryFn: () => api.get<{ engines: Engine[] }>("/hub/engines") });
  // Decided once, when the dialog opens: the note leaving mid-download (once the engine is in) moved the whole dialog.
  const needsLlamaAtOpen = useRef<boolean | undefined>(undefined);
  if (needsLlamaAtOpen.current === undefined && engines.data) {
    needsLlamaAtOpen.current = variant.engine === "llamacpp" && engines.data.engines.some((e) => e.name === "llamacpp" && !e.installed);
  }
  const needsLlama = needsLlamaAtOpen.current;
  return (
    <div className="flex flex-col gap-3 rounded-lg border border-line p-3">
      {/* What a newcomer needs first: how much it downloads, how much memory it takes, how fast it answers. The file,
          engine, context and the name apps use are under Details. */}
      <dl className="grid gap-x-4 gap-y-2 text-sm sm:grid-cols-2">
        <div><dt className="text-xs text-muted">Download</dt><dd>{pick?.installed ? "Already on disk" : size}</dd></div>
        {quantize && <div><dt className="text-xs text-muted">Runs as</dt><dd>{quantize}, made once from this file</dd></div>}
        {pick && pick.latency_ms != null && (
          <div><dt className="text-xs text-muted">Answer time</dt><dd>About {seconds(pick.latency_ms)} per question on the {pick.device === "cpu" ? "CPU" : "GPU"}</dd></div>
        )}
        {pick && !decision && (
          <div><dt className="text-xs text-muted">Estimated memory</dt><dd>{gb(pick.estimate.vram_mb)} VRAM + {gb(pick.estimate.ram_mb)} RAM</dd></div>
        )}
      </dl>
      <MemoryNeeded pick={pick} />
      <p className="text-sm text-muted">
        LocalDeploy downloads the model, installs what runs it if needed, and starts it on this computer. It stays here: your
        chats never leave this machine.
      </p>
      {needsLlama && (
        <p className="text-sm text-muted">
          The first time, it also installs llama.cpp, the program that runs the model: 15 to 40 MB, or 650 to 850 MB with
          NVIDIA GPU support.
        </p>
      )}
      {variant.note && <p className="text-sm text-muted">{variant.note}</p>}
      {decision && (
        <Field label="Run on" className="max-w-xs">
          <Select value={device} onChange={(event) => setDevice(event.target.value)} disabled={active || done}>
            <option value="auto">Auto: the CPU for small models, else the GPU if it has room</option>
            <option value="cpu">CPU: leaves the GPU to your language models</option>
            <option value="gpu">GPU: faster answers, uses GPU memory</option>
          </Select>
        </Field>
      )}
      <details className="rounded-md border border-line px-3 py-2 text-sm" data-testid="getrun-details">
        <summary className="cursor-pointer text-muted">Details: file, engine and the name apps use</summary>
        <div className="mt-2 flex flex-col gap-3">
          <p className="wrap-anywhere text-muted">
            <span className="font-mono text-fg">{variant.ref}</span> · {variant.engine}{variant.quant && variant.quant !== "default" ? " · " + variant.quant : ""}
            {pick && !decision ? ` · ${pick.context.toLocaleString()} tokens of context` : ""}
          </p>
          <Field label="Name clients use" hint="Apps and Chat reach the model under this name." className="max-w-sm">
            <Input value={name} onChange={(event) => {
              setName(event.target.value);
              setConfirmedTarget("");
            }} disabled={active || done} />
          </Field>
          {!decision && (
            <label className="flex items-center gap-2"><input type="checkbox" checked={check} disabled={active || done} onChange={(event) => setCheck(event.target.checked)} /> Run a speed and quality check</label>
          )}
        </div>
      </details>
      <div className="flex flex-wrap items-end gap-2">
        {/* Once it is ready, the next step takes Get & run's place, so Close never slides under the pointer. */}
        {!done ? (
          <Button variant={reserveOnly ? "secondary" : "primary"} busy={start.isPending} disabled={active || !names.isSuccess || mustConfirm} onClick={() => start.mutate(false)}>
            <Download className="h-4 w-4" aria-hidden />
            {retry ? "Retry Get & run" : "Get & run"}
          </Button>
        ) : chatsAfter ? (
          <Link className={buttonStyles({ variant: "primary" })} to={`/chat?model=${encodeURIComponent(name.trim())}`} onClick={onClose}>Open Chat</Link>
        ) : decision ? (
          <Link className={buttonStyles({ variant: "primary" })} to={`/decide?model=${encodeURIComponent(name.trim())}`} onClick={onClose}>Try it</Link>
        ) : null}
        {onClose && <Button variant="ghost" onClick={onClose}>Close</Button>}
      </div>
      {existing && !active && !done && (
        <label className="flex items-start gap-2 text-sm text-warn">
          <input className="mt-1" type="checkbox" checked={!mustConfirm} onChange={(event) => setConfirmedTarget(event.target.checked ? existing : "")} />
          <span className="wrap-anywhere">Replace <strong>{name.trim()}</strong>, currently pointing to {existing}.</span>
        </label>
      )}
      {names.isPending && <p className="text-sm text-muted" role="status">Checking existing names…</p>}
      <ErrorNote error={start.error || names.error} />
      {names.isError && <Button className="self-start" onClick={() => names.refetch()}>Retry checking names</Button>}
      {jobId && <JobView jobId={jobId} onDone={(job) => {
        setTerminal(job.state);
        setReserveOnly(job.state === "failed" && !!job.metrics?.use_reserve);
      }} />}
      {reserveOnly && (
        <Note>
          <p>
            It would fit in the memory LocalDeploy keeps free for other programs. Start anyway lets this model use it (at
            least 1 GB stays free); you can also close some programs and retry, or change what it keeps free in Settings.
          </p>
          <Button className="mt-2" variant="primary" busy={start.isPending} onClick={() => start.mutate(true)}>Start anyway</Button>
        </Note>
      )}
      {done && (
        <div className="flex flex-wrap items-center gap-3 text-sm font-medium text-accent">
          <Link className="underline" to="/run" onClick={onClose}>View deployment</Link>
        </div>
      )}
    </div>
  );
}
