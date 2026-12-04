// Pieces several pages share: memory bars, background-job progress, errors, empty states, copy buttons.
import { useEffect, useState, type ReactNode } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { AlertTriangle, Check, Copy, Info } from "lucide-react";
import { cancelJob, getJob, jobDone, type Budget, type Job } from "../lib/api";
import { cn, gb } from "../lib/format";
import { Badge, Button, Progress } from "./ui";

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

/** Follows a background job (download, start, check) until it ends; shows progress, log and result. */
export function JobView({ jobId, onDone, compact }: { jobId: string; onDone?: (job: Job) => void; compact?: boolean }) {
  const queryClient = useQueryClient();
  const { data: job, error } = useQuery({
    queryKey: ["job", jobId],
    queryFn: () => getJob(jobId),
    refetchInterval: (query) => (query.state.data && jobDone(query.state.data) ? false : 1500),
  });
  const [notified, setNotified] = useState(false);
  useEffect(() => {
    if (job && jobDone(job) && !notified) {
      setNotified(true);
      onDone?.(job);
      queryClient.invalidateQueries({ predicate: (q) => q.queryKey[0] !== "job" });
    }
  }, [job, notified, onDone, queryClient]);
  if (error) return <ErrorNote error={error} />;
  if (!job) return null;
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
          <Button size="sm" variant="ghost" onClick={() => cancelJob(job.id)}>
            Cancel
          </Button>
        )}
      </div>
      {running && <Progress value={job.percent ?? 5} label={job.label} />}
      {job.message && <p className="mt-2 text-sm text-muted">{job.message}</p>}
      {job.error && <ErrorNote className="mt-2" error={job.error} />}
      {!compact && job.log && job.log.length > 0 && (
        <details className="mt-2" open={running}>
          <summary className="cursor-pointer text-xs text-muted">Log ({job.log.length} lines)</summary>
          <pre className="mt-1 max-h-48 overflow-y-auto whitespace-pre-wrap font-mono text-xs text-muted">{job.log.slice(-40).join("\n")}</pre>
        </details>
      )}
    </div>
  );
}
