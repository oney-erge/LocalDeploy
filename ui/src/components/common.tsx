// Pieces several pages share: memory bars, background-job progress, errors, empty states, copy buttons.
import { useEffect, useRef, useState, type ReactNode } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { AlertTriangle, Check, Copy, Info } from "lucide-react";
import { cancelJob, getJob, jobDone, type Budget, type Job, type Pick } from "../lib/api";
import { bytes, cn, gb, tps } from "../lib/format";
import { Badge, Button, Progress, Spinner } from "./ui";

export function PageHeader({ title, hint, actions }: { title: string; hint?: ReactNode; actions?: ReactNode }) {
  return (
    <header className="mb-5 flex flex-wrap items-end justify-between gap-3">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">{title}</h1>
        {hint && <p className="mt-1 max-w-3xl text-sm text-muted">{hint}</p>}
      </div>
      {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
    </header>
  );
}

export function ErrorNote({ error, className }: { error: unknown; className?: string }) {
  if (!error) return null;
  const message = error instanceof Error ? error.message : String(error);
  return (
    <div role="alert" className={cn("flex items-start gap-2 rounded-md border border-bad/30 bg-bad/8 px-3 py-2 text-sm text-bad", className)}>
      <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden />
      <span className="min-w-0 break-words">{message}</span>
    </div>
  );
}

export function Note({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <div className={cn("flex items-start gap-2 rounded-md border border-line bg-panel-2 px-3 py-2 text-sm text-muted", className)}>
      <Info className="mt-0.5 h-4 w-4 shrink-0" aria-hidden />
      <div className="min-w-0">{children}</div>
    </div>
  );
}

/** A recommended model that does not fit next to what is open now: what to close, before anything downloads. */
export function MemoryNeeded({ pick }: { pick?: Pick }) {
  if (!pick || pick.fits_now !== false || !pick.freeing) return null;
  return (
    <Note className="border-warn/40">
      <span data-testid="memory-needed">It {pick.freeing.message}. Close what you can before you start it.</span>
    </Note>
  );
}

/** A stronger model than the first pick, out of reach only because other programs hold the memory. */
export function BetterIfFreed({ better, picks, onOpen }: { better?: Pick | null; picks: Pick[]; onOpen: (pick: Pick) => void }) {
  if (!better?.freeing || picks.some((p) => p.variant.ref === better.variant.ref && p.fits_now === false)) return null;
  const speed = better.measured_tps || better.predicted_tps;
  return (
    <Note>
      <span data-testid="better-if-freed">
        With more memory free, {better.model.name} is the better choice{speed ? ` (about ${tps(speed)})` : ""}. It {better.freeing.message}.{" "}
        <button type="button" className="font-medium text-accent underline" onClick={() => onOpen(better)}>Look at it</button>
      </span>
    </Note>
  );
}

export function Empty({ children }: { children: ReactNode }) {
  return <p className="rounded-md border border-dashed border-line px-4 py-6 text-center text-sm text-muted">{children}</p>;
}

export function CopyButton({ text, label = "Copy" }: { text: string; label?: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <Button
      size="sm"
      onClick={async () => {
        try {
          await navigator.clipboard.writeText(text);
          setCopied(true);
          setTimeout(() => setCopied(false), 1500);
        } catch {
          // Clipboard blocked (http on another host): the text stays selectable.
        }
      }}
    >
      {copied ? <Check className="h-3.5 w-3.5" aria-hidden /> : <Copy className="h-3.5 w-3.5" aria-hidden />}
      {copied ? "Copied" : label}
    </Button>
  );
}

export function CodeBlock({ code }: { code: string }) {
  return (
    <div className="relative">
      <pre className="overflow-x-auto rounded-md bg-panel-2 p-3 pr-20 font-mono text-xs leading-relaxed">{code}</pre>
      <div className="absolute right-2 top-2">
        <CopyButton text={code} />
      </div>
    </div>
  );
}

/** VRAM and RAM in use, with the reserve LocalDeploy keeps free. */
export function MemoryBars({ budget }: { budget?: Budget | null }) {
  if (!budget) return null;
  const vramUsed = budget.vram_total_mb - budget.vram_free_mb;
  const ramUsed = budget.ram_total_mb - budget.ram_available_mb;
  const rows = [
    ...(budget.vram_total_mb && !budget.unified_memory
      ? [{ label: "VRAM", used: vramUsed, total: budget.vram_total_mb, reserve: budget.vram_reserve_mb }]
      : []),
    { label: budget.unified_memory ? "Memory (shared with the GPU)" : "RAM", used: ramUsed, total: budget.ram_total_mb, reserve: budget.ram_reserve_mb },
  ];
  return (
    <div className="grid gap-3 sm:grid-cols-2">
      {rows.map((row) => {
        const pct = row.total ? (row.used / row.total) * 100 : 0;
        return (
          <div key={row.label}>
            <div className="mb-1 flex flex-wrap items-baseline justify-between gap-x-3 text-sm">
              <span className="font-medium">{row.label}</span>
              <span className="text-xs text-muted">
                {gb(row.used)} of {gb(row.total)} in use · {gb(row.reserve)} kept free
              </span>
            </div>
            <Progress value={pct} tone={pct > 92 ? "bad" : pct > 80 ? "warn" : "accent"} label={`${row.label} in use`} />
          </div>
        );
      })}
    </div>
  );
}

/** A spinner for a request that can take a while: what it is doing, and the seconds so far once it passes three. */
export function Working({ label, detail }: { label: string; detail?: string }) {
  const [elapsed, setElapsed] = useState(0);
  useEffect(() => {
    const timer = setInterval(() => setElapsed((s) => s + 1), 1000);
    return () => clearInterval(timer);
  }, []);
  return (
    <div className="flex flex-col gap-1" data-testid="working">
      <Spinner label={elapsed >= 3 ? `${label} ${elapsed} s` : label} />
      {detail && <p className="text-xs text-muted">{detail}</p>}
    </div>
  );
}

/** "212 MB of 533 MB · 1.8 MB/s · about 3 min left", for a download on a slow connection. */
function transferLine(metrics: NonNullable<Job["metrics"]>): string {
  const parts = [`${bytes(metrics.bytes || 0)} of ${bytes(metrics.total_bytes)}`];
  if (metrics.speed_mb_s) parts.push(`${metrics.speed_mb_s} MB/s`);
  const eta = metrics.eta_seconds;
  if (eta != null && eta > 0) parts.push(eta < 90 ? `about ${Math.round(eta)} s left` : `about ${Math.round(eta / 60)} min left`);
  return parts.join(" · ");
}

/** Follows a background job (download, start, check) until it ends; shows progress, log and result. */
export function JobView({ jobId, onDone, compact, refreshOnDone = true }: {
  jobId: string;
  onDone?: (job: Job) => void;
  compact?: boolean;
  refreshOnDone?: boolean;
}) {
  const queryClient = useQueryClient();
  const { data: job, error } = useQuery({
    queryKey: ["job", jobId],
    queryFn: () => getJob(jobId),
    refetchInterval: (query) => (query.state.data && jobDone(query.state.data) ? false : 1500),
  });
  const notified = useRef<string | null>(null);
  const cancel = useMutation({
    mutationFn: cancelJob,
    onSettled: (_, __, id) => queryClient.invalidateQueries({ queryKey: ["job", id] }),
  });
  useEffect(() => {
    if (job && jobDone(job) && notified.current !== job.id) {
      notified.current = job.id;
      onDone?.(job);
      if (refreshOnDone) queryClient.invalidateQueries({ predicate: (q) => q.queryKey[0] !== "job" });
    }
  }, [job, onDone, queryClient, refreshOnDone]);
  if (!job) return error ? <ErrorNote error={error} /> : <Spinner label="Loading job…" />;
  const running = !jobDone(job);
  const tone = job.state === "done" ? "good" : job.state === "failed" ? "bad" : job.state === "cancelled" ? "muted" : "accent";
  return (
    <div className="rounded-lg border border-line bg-panel-2 p-3" data-job-state={job.state}>
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-sm">
          <Badge tone={tone}>{job.state}</Badge>
          <span className="font-medium">{job.label}</span>
          {job.elapsed_seconds ? <span className="text-muted">{Math.round(job.elapsed_seconds)} s</span> : null}
        </div>
        {running && (
          <Button size="sm" variant="ghost" busy={cancel.isPending} disabled={cancel.isSuccess && cancel.variables === jobId} onClick={() => cancel.mutate(job.id)}>
            {cancel.isSuccess && cancel.variables === jobId ? "Cancelling…" : "Cancel"}
          </Button>
        )}
      </div>
      {running && job.percent != null && <Progress value={job.percent} label={job.label} />}
      {job.message && <p className="mt-2 text-sm text-muted">{job.message}</p>}
      {/* While a download runs; the numbers stay on the job afterwards (quantizing, starting). */}
      {running && job.metrics?.total_bytes && (job.metrics.bytes || 0) < job.metrics.total_bytes ? (
        <p className="mt-1 text-xs text-muted tabular-nums">{transferLine(job.metrics)}</p>
      ) : null}
      {job.error && <ErrorNote className="mt-2" error={job.error} />}
      <ErrorNote className="mt-2" error={error || (cancel.variables === jobId && cancel.error)} />
      {!compact && job.log && job.log.length > 0 && (
        <details className="mt-2">{/* the progress line says what is happening; the log is there for whoever wants it */}
          <summary className="cursor-pointer text-xs text-muted">Log ({job.log.length} lines)</summary>
          <pre className="mt-1 max-h-48 overflow-y-auto whitespace-pre-wrap wrap-anywhere font-mono text-xs text-muted">{job.log.slice(-40).join("\n")}</pre>
        </details>
      )}
    </div>
  );
}
