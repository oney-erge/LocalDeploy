import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

export function gb(mb?: number | null, digits = 1): string {
  if (mb === null || mb === undefined || Number.isNaN(mb)) return "–";
  return `${(mb / 1024).toFixed(digits)} GB`;
}

export function bytes(value?: number | null): string {
  if (!value) return "–";
  if (value >= 1e9) return `${(value / 1e9).toFixed(1)} GB`;
  if (value >= 1e6) return `${(value / 1e6).toFixed(0)} MB`;
  return `${(value / 1e3).toFixed(0)} KB`;
}

export function ago(seconds?: number | null): string {
  if (!seconds) return "–";
  const s = Math.max(0, Date.now() / 1000 - seconds);
  if (s < 90) return `${Math.round(s)} s ago`;
  if (s < 5400) return `${Math.round(s / 60)} min ago`;
  if (s < 172800) return `${(s / 3600).toFixed(1)} h ago`;
  return `${Math.round(s / 86400)} days ago`;
}

export function tps(value?: number | null): string {
  if (value === null || value === undefined) return "–";
  return `${value >= 100 ? Math.round(value) : value.toFixed(1)} tok/s`;
}

export function count(value?: number | null): string {
  if (!value) return "0";
  if (value >= 1e6) return `${(value / 1e6).toFixed(1)}M`;
  if (value >= 1e3) return `${(value / 1e3).toFixed(1)}K`;
  return String(value);
}

export function params(value?: number | null, active?: number | null, smallest?: number | null): string {
  if (!value) return "";
  // 0.8B as the model is named; millions only below half a billion (SmolLM2 135M, 360M).
  const size = (v: number) => (v >= 1 ? `${v.toFixed(v >= 10 ? 0 : 1)}B` : v >= 0.5 ? `${v.toFixed(1)}B` : `${Math.round(v * 1000)}M`);
  // A family listed in several sizes (qwen3.5: 0.8B to 122B) shows the range, not only its largest member.
  const main = smallest && smallest < value ? `${size(smallest)}–${size(value)}` : size(value);
  return active ? `${main} (${active}B active)` : main;
}

/** fits / tight / won't fit, from the different verdict words the estimators use. */
export function verdictTone(verdict?: string | null): "good" | "warn" | "bad" | "muted" {
  const v = (verdict || "").toLowerCase();
  if (["fits", "gpu", "ok"].includes(v)) return "good";
  if (["tight", "slow", "partial", "moe-hybrid", "cpu"].includes(v)) return "warn";
  if (["wont_fit", "won't fit", "missing", "too_big", "hard"].includes(v)) return "bad";
  return "muted";
}

export const USE_CASES: Array<{ id: string; label: string; hint: string }> = [
  { id: "coding", label: "Coding agent", hint: "Tool calling and long context for Kilo, OpenCode or Claude Code" },
  { id: "chat", label: "Chat", hint: "A general assistant" },
  { id: "vision", label: "Vision", hint: "Images, screenshots and documents" },
  { id: "long", label: "Long documents", hint: "The longest context that fits" },
  { id: "fast", label: "Fast helper", hint: "Small and quick, for background tasks" },
  { id: "embed", label: "Embeddings", hint: "Search and retrieval" },
  { id: "rerank", label: "Rerank", hint: "Reorders search results" },
  { id: "decision", label: "Decision", hint: "Typed answers with probabilities in under a second, for routing and checks" },
];

/** A decision model's answer time: "0.6 s" or "80 ms". */
export function seconds(ms?: number | null): string {
  if (ms == null) return "";
  return ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${Math.round(ms)} ms`;
}
