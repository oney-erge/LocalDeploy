import { useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { Link } from "react-router";
import { Download } from "lucide-react";
import { api, ok, type Job, type Pick, type Variant } from "../lib/api";
import { bytes, gb } from "../lib/format";
import { Button, Field, Input } from "./ui";
import { ErrorNote, JobView } from "./common";

const DEFAULT_NAME: Record<string, string> = {
  coding: "local/coder",
  chat: "local/chat",
  vision: "local/vision",
  long: "local/long",
  fast: "local/fast",
  embed: "local/embed",
  rerank: "local/rerank",
};

export function GetAndRun({ variant, useCase, pick, onClose }: {
  variant: Variant;
  useCase: string;
  pick?: Pick;
  onClose?: () => void;
}) {
  const [name, setName] = useState(DEFAULT_NAME[useCase] || "local/chat");
  const [confirmedTarget, setConfirmedTarget] = useState("");
  const [jobId, setJobId] = useState<string | null>(null);
  const [terminal, setTerminal] = useState<Job["state"]>();
  const [check, setCheck] = useState(false);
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
        check,
      }).then(ok),
    onSuccess: ({ job }) => {
      setJobId(job.id);
      setTerminal(undefined);
    },
  });
  const active = start.isPending || (!!jobId && !terminal);
  const done = terminal === "done";
  const retry = terminal === "failed" || terminal === "cancelled";
  const size = variant.size_bytes ? bytes(variant.size_bytes) : "Size unavailable";
  return (
    <div className="flex flex-col gap-3 rounded-lg border border-line p-3">
      <p className="text-sm wrap-anywhere text-muted">
        <span className="font-mono text-fg">{variant.ref}</span> · {variant.engine}{variant.quant && variant.quant !== "default" ? " · " + variant.quant : ""}
      </p>
      <dl className="grid gap-x-4 gap-y-2 text-sm sm:grid-cols-2">
        <div><dt className="text-xs text-muted">Download</dt><dd>{pick?.installed ? "Already on disk" : size}</dd></div>
        {pick && (
          <>
            <div><dt className="text-xs text-muted">Context</dt><dd>{pick.context.toLocaleString()} tokens</dd></div>
            <div><dt className="text-xs text-muted">Estimated memory</dt><dd>{gb(pick.estimate.vram_mb)} VRAM + {gb(pick.estimate.ram_mb)} RAM</dd></div>
          </>
        )}
      </dl>
      <p className="text-sm text-muted">LocalDeploy downloads files if needed and starts the model.</p>
      <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={check} disabled={active || done} onChange={(event) => setCheck(event.target.checked)} /> Run a speed and quality check</label>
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
          {!["embed", "rerank"].includes(useCase) && <Link className="underline" to={`/chat?model=${encodeURIComponent(name.trim())}`} onClick={onClose}>Open Chat</Link>}
          <Link className="underline" to="/run" onClick={onClose}>View deployment</Link>
        </div>
      )}
    </div>
  );
}
