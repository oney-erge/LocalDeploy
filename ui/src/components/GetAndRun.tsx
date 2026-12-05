import { useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { Link } from "react-router";
import { Download } from "lucide-react";
import { api, ok, type Job, type Pick, type Variant } from "../lib/api";
import { bytes, gb, seconds } from "../lib/format";
import { Button, Field, Input, Select } from "./ui";
import { ErrorNote, JobView } from "./common";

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

export function GetAndRun({ variant, useCase, pick, projector, onClose }: {
  variant: Variant;
  useCase: string;
  pick?: Pick;
  projector?: { path: string; size: number };  // downloaded too when the model runs as a chat model (llama.cpp)
  onClose?: () => void;
}) {
  const [name, setName] = useState(DEFAULT_NAME[useCase] || "local/chat");
  const [confirmedTarget, setConfirmedTarget] = useState("");
  const [jobId, setJobId] = useState<string | null>(null);
  const [terminal, setTerminal] = useState<Job["state"]>();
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
    mutationFn: () =>
      api.post<{ success: boolean; error?: string; job: { id: string } }>("/hub/get-and-run", {
        ref: variant.ref,
        engine: variant.engine,
        use_case: useCase,
        context: pick?.context,
        name: name.trim() || undefined,
        check: check || decision, // a decision check is one question: always worth it
        device: decision ? device : undefined,
        quantize,
      }).then(ok),
    onSuccess: ({ job }) => {
      setJobId(job.id);
      setTerminal(undefined);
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
    enabled: chatKind && !projector && !!hfRepo && !pick?.installed,
    staleTime: 10 * 60_000,
    retry: false,
  });
  const withProjector = chatKind ? projector || listing.data?.projectors?.[0] || null : null;
  const size = !variant.size_bytes
    ? "Size unavailable"
    : withProjector
      ? `${bytes(variant.size_bytes + withProjector.size)} (model ${bytes(variant.size_bytes)}, vision projector ${bytes(withProjector.size)})`
      : bytes(variant.size_bytes);
  return (
    <div className="flex flex-col gap-3 rounded-lg border border-line p-3">
      <p className="text-sm wrap-anywhere text-muted">
        <span className="font-mono text-fg">{variant.ref}</span> · {variant.engine}{variant.quant && variant.quant !== "default" ? " · " + variant.quant : ""}
      </p>
      <dl className="grid gap-x-4 gap-y-2 text-sm sm:grid-cols-2">
        <div><dt className="text-xs text-muted">Download</dt><dd>{pick?.installed ? "Already on disk" : size}</dd></div>
        {quantize && <div><dt className="text-xs text-muted">Runs as</dt><dd>{quantize}, made once from this file</dd></div>}
        {pick && pick.latency_ms != null && (
          <div><dt className="text-xs text-muted">Answer time</dt><dd>About {seconds(pick.latency_ms)} per question on the {pick.device === "cpu" ? "CPU" : "GPU"}</dd></div>
        )}
        {pick && !decision && (
          <>
            <div><dt className="text-xs text-muted">Context</dt><dd>{pick.context.toLocaleString()} tokens</dd></div>
            <div><dt className="text-xs text-muted">Estimated memory</dt><dd>{gb(pick.estimate.vram_mb)} VRAM + {gb(pick.estimate.ram_mb)} RAM</dd></div>
          </>
        )}
      </dl>
      <p className="text-sm text-muted">LocalDeploy downloads files if needed and starts the model.</p>
      {variant.note && <p className="text-sm text-muted">{variant.note}</p>}
      {decision ? (
        <Field label="Run on" className="max-w-xs">
          <Select value={device} onChange={(event) => setDevice(event.target.value)} disabled={active || done}>
            <option value="auto">Auto: the CPU for small models, else the GPU if it has room</option>
            <option value="cpu">CPU: leaves the GPU to your language models</option>
            <option value="gpu">GPU: faster answers, uses GPU memory</option>
          </Select>
        </Field>
      ) : (
        <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={check} disabled={active || done} onChange={(event) => setCheck(event.target.checked)} /> Run a speed and quality check</label>
      )}
      <div className="flex flex-wrap items-end gap-2">
        <Field label="Name clients use" className="min-w-0 flex-1 basis-56">
          <Input value={name} onChange={(event) => {
            setName(event.target.value);
            setConfirmedTarget("");
          }} disabled={active || done} />
        </Field>
        {!done && (
          <Button variant="primary" busy={start.isPending} disabled={active || !names.isSuccess || mustConfirm} onClick={() => start.mutate()}>
            <Download className="h-4 w-4" aria-hidden />
            {retry ? "Retry Get & run" : "Get & run"}
          </Button>
        )}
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
      {jobId && <JobView jobId={jobId} onDone={(job) => setTerminal(job.state)} />}
      {done && (
        <div className="flex gap-3 text-sm font-medium text-accent">
          {!["embed", "rerank", "decision"].includes(useCase) && <Link className="underline" to={`/chat?model=${encodeURIComponent(name.trim())}`} onClick={onClose}>Open Chat</Link>}
          {decision && <Link className="underline" to={`/decide?model=${encodeURIComponent(name.trim())}`} onClick={onClose}>Try it</Link>}
          <Link className="underline" to="/run" onClick={onClose}>View deployment</Link>
        </div>
      )}
    </div>
  );
}
