import type { Estimate } from "../lib/api";
import { cn } from "../lib/format";

export function contextSize(tokens?: number) {
  if (!tokens) return "–";
  return tokens % 1024 === 0 ? `${tokens / 1024}K` : tokens.toLocaleString();
}

export function placementLabel(est: Estimate) {
  switch (est.placement) {
    case "gpu": return "GPU";
    case "cpu": return "CPU";
    case "partial": return est.gpu_layers != null ? `${est.gpu_layers} layers on GPU` : "GPU + RAM";
    case "moe-hybrid": return est.cpu_moe_layers != null ? `Experts in RAM · ${est.cpu_moe_layers} layers` : "Experts in RAM";
    default: return est.placement;
  }
}

export function CacheNote({ estimate }: { estimate: Estimate }) {
  const cache = estimate.kv_cache;
  if (!cache || (cache.mode !== "sliding" && cache.source !== "fallback")) return null;
  const fallback = cache.source === "fallback";
  return (
    <p className={cn("mt-1 text-xs", fallback ? "text-warn" : "text-muted")}>
      <span className="font-medium">{fallback ? "Conservative estimate" : "Sliding window"}</span>
      {cache.reason && ` · ${cache.reason}`}
      {fallback ? " The estimate counts the full context for every layer." : (
        <>
          {cache.sliding_layers && cache.window
            ? ` ${cache.sliding_layers} layers use a ${cache.window.toLocaleString()}-token window.`
            : " Some layers cache only recent tokens."}
          {cache.full_mb != null && estimate.kv_mb != null && cache.full_mb > estimate.kv_mb &&
            ` At ${contextSize(estimate.context)}, the KV cache drops from ${cache.full_mb.toLocaleString()} to ${estimate.kv_mb.toLocaleString()} MiB.`}
        </>
      )}
    </p>
  );
}

function footprint(vram?: number | null, ram?: number | null) {
  return [
    vram != null && `${vram.toLocaleString()} MiB VRAM`,
    ram != null && `${ram.toLocaleString()} MiB RAM`,
  ].filter(Boolean).join(" + ");
}

const sources = { process: "Process memory", engine: "Engine report", gpu_delta: "Change in GPU memory (approximate)" };

export function SavedMemory({ estimate }: { estimate: Estimate }) {
  // These fields describe the saved run. Current deployment defaults may differ.
  const run = estimate.measurement;
  const settings = run && [
    run.kv_type && `${run.kv_type} KV cache`,
    run.gpu_layers != null && `GPU layers ${run.gpu_layers}`,
    run.cpu_moe != null && `CPU experts ${run.cpu_moe ? "on" : "off"}`,
    run.n_cpu_moe != null && `CPU expert layers ${run.n_cpu_moe}`,
    run.fit != null && `auto fit ${run.fit ? "on" : "off"}`,
    run.swa_full != null && `--swa-full ${run.swa_full ? "on" : "off"}`,
    run.parallel != null && `parallel ${run.parallel}`,
    run.batch != null && `batch ${run.batch}`,
    run.ubatch != null && `micro-batch ${run.ubatch}`,
  ].filter(Boolean).join(" · ");
  const predicted = footprint(estimate.estimated_vram_mb, estimate.estimated_ram_mb);
  return (
    <details className="mt-1 text-xs" data-testid="saved-memory">
      <summary className="cursor-pointer rounded py-1">
        <span className="font-medium">Measured here</span>
        {estimate.vram_mb == null && " · VRAM unavailable"}
        {(estimate.vram_mb != null || estimate.ram_mb != null) && ` · ${footprint(estimate.vram_mb, estimate.ram_mb)}`}
        {run?.source === "gpu_delta" && " (approx.)"}
        {estimate.ram_mb == null && " · RAM unavailable"}
        {run?.gpu && ` · Detected GPU(s) · ${run.gpu}`}
        {run?.context != null && ` · ${contextSize(run.context)} context`}
      </summary>
      <div className="space-y-1 rounded-md bg-panel-2 p-2">
        <p>{[run?.engine, run?.source && sources[run.source], estimate.measured_at && new Date(estimate.measured_at * 1000).toLocaleString()].filter(Boolean).join(" · ")}</p>
        <p><span className="font-medium">Launch settings</span> · {settings || "No other settings recorded"}</p>
        {predicted && (
          <p>
            <span className="font-medium">Estimated</span> · {predicted}
            {estimate.context != null && ` · ${contextSize(estimate.context)} context`}
            {estimate.placement && ` · ${placementLabel(estimate)}`}
          </p>
        )}
        <CacheNote estimate={estimate} />
      </div>
    </details>
  );
}
