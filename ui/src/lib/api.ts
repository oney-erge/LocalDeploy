// The gateway's HTTP API. Every page goes through these helpers, so the API token and error handling live in one place.
import { EventSourceParserStream } from "eventsource-parser/stream";

const TOKEN_KEY = "localdeploy_token";
let pageToken: string | undefined;

export function getToken(): string {
  if (pageToken !== undefined) return pageToken;
  try {
    return localStorage.getItem(TOKEN_KEY) || "";
  } catch {
    return "";
  }
}

export function setToken(token: string) {
  try {
    if (token) localStorage.setItem(TOKEN_KEY, token);
    else localStorage.removeItem(TOKEN_KEY);
    pageToken = undefined;
    return true;
  } catch {
    pageToken = token;
    return false;
  }
}

export function authHeaders(): Record<string, string> {
  const token = getToken();
  return token ? { "X-API-Token": token } : {};
}

export class ApiError extends Error {
  status: number;
  code?: string;
  constructor(message: string, status: number, code?: string) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

// Listeners for "the gateway wants a token" (HTTP 401), so the app can ask for it once.
const unauthorized = new Set<() => void>();
export function onUnauthorized(listener: () => void) {
  unauthorized.add(listener);
  return () => {
    unauthorized.delete(listener);
  };
}

async function gatewayFetch(method: string, path: string, body?: unknown, signal?: AbortSignal): Promise<Response> {
  let response: Response;
  try {
    response = await fetch(path, {
      method,
      headers: { ...(body !== undefined ? { "Content-Type": "application/json" } : {}), ...authHeaders() },
      body: body !== undefined ? JSON.stringify(body) : undefined,
      signal,
    });
  } catch (error) {
    if ((error as Error).name === "AbortError") throw error;
    throw new ApiError("LocalDeploy is not answering. Is it still running?", 0);
  }
  if (response.status === 401) {
    unauthorized.forEach((listener) => listener());
    throw new ApiError("This LocalDeploy needs its API token (Settings → API token).", 401);
  }
  if (!response.ok) {
    const text = await response.text();
    let message = text.trim().slice(0, 300) || `HTTP ${response.status}`;
    let code: string | undefined;
    try {
      const data = JSON.parse(text);
      const error = data?.error;
      message = (typeof error === "string" && error) || error?.message ||
        (typeof data?.detail === "string" && data.detail) || `HTTP ${response.status}`;
      code = error?.code;
    } catch {
      // Plain text error responses are also supported.
    }
    throw new ApiError(message, response.status, code);
  }
  return response;
}

async function request<T>(method: string, path: string, body?: unknown, signal?: AbortSignal): Promise<T> {
  const response = await gatewayFetch(method, path, body, signal);
  const text = await response.text();
  try {
    const data = JSON.parse(text);
    if (data !== null) return data as T;
  } catch {
    // A successful response still needs to match the JSON contract.
  }
  throw new ApiError("LocalDeploy returned an invalid JSON response.", response.status);
}

export const api = {
  get: <T>(path: string, signal?: AbortSignal) => request<T>("GET", path, undefined, signal),
  post: <T>(path: string, body: unknown = {}) => request<T>("POST", path, body),
  del: <T>(path: string) => request<T>("DELETE", path),
};

/** The gateway's own "success: false" answers become errors, so callers handle one failure path. */
export function ok<T extends { success?: boolean; error?: string }>(data: T): T {
  if (data && data.success === false) throw new ApiError(data.error || "The request failed.", 200);
  return data;
}

// --- background jobs ------------------------------------------------------------------------------------------

export type Job = {
  id: string;
  kind: string;
  label: string;
  state: "queued" | "running" | "done" | "failed" | "cancelled" | string;
  phase?: string;
  percent?: number | null;
  message?: string;
  result?: unknown;
  error?: string | null;
  elapsed_seconds?: number;
  log?: string[];
  metrics?: { bytes?: number; total_bytes?: number; speed_mb_s?: number; eta_seconds?: number; use_reserve?: boolean } | null;
};

// --- changes agents ask for ------------------------------------------------------------------------------------

export type AgentRequest = {
  id: string;
  change: string;
  title: string;
  facts: string[];  // what LocalDeploy knows about it
  reason: string;  // the agent's own words
  state: "waiting" | "allowed" | "declined" | "expired";
  asked_at: number;
  result: { success?: boolean; error?: string; job?: Job } | null;
};
export type AgentRule = { change: string; title: string; rule: "ask" | "allow" | "never" };
export type Agents = { success: boolean; error?: string; waiting: AgentRequest[]; rules: AgentRule[] };

export const jobDone = (job: Job) => !["queued", "running"].includes(job.state);

export async function getJob(id: string): Promise<Job> {
  return ok(await api.get<{ success: boolean; error?: string; job: Job }>(`/hub/jobs/${encodeURIComponent(id)}`)).job;
}

export async function cancelJob(id: string) {
  const result = await api.post<{ success: boolean }>(`/hub/jobs/${encodeURIComponent(id)}/cancel`);
  if (!result.success) throw new ApiError("The job could not be cancelled. Check its current status.", 200);
}

/** Streams complete SSE data events, preserving chunk boundaries and multi-line payloads. */
export async function* postEventStream(path: string, body: unknown, signal: AbortSignal,
  onResponse?: (response: Response) => void): AsyncGenerator<string> {
  const response = await gatewayFetch("POST", path, body, signal);
  onResponse?.(response);
  const contentType = response.headers.get("content-type")?.split(";")[0].trim();
  if (contentType !== "text/event-stream" || !response.body) {
    let data: { error?: string } | undefined;
    if (contentType === "application/json") data = await response.json().catch(() => undefined);
    else await response.body?.cancel();
    throw new ApiError(data?.error || "LocalDeploy did not return an event stream.", response.status);
  }
  const reader = response.body.pipeThrough(new TextDecoderStream()).pipeThrough(new EventSourceParserStream()).getReader();
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) return;
      if (value.data) yield value.data;
    }
  } finally {
    await reader.cancel().catch(() => undefined);
    reader.releaseLock();
  }
}

// --- chat streaming -------------------------------------------------------------------------------------------

export type ChatMessage = {
  role: "system" | "user" | "assistant" | "tool";
  content: string | Array<{ type: string; text?: string; image_url?: { url: string } }>;
};

export type StreamDelta = {
  text: string;
  reasoning: string;
  toolCalls: Array<{ id?: string; name?: string; arguments: string }>;
  usage?: { prompt_tokens?: number; completion_tokens?: number };
};

/** Streams an OpenAI-compatible chat completion and yields the answer so far, with timings. */
export async function* streamChat(
  body: Record<string, unknown>,
  signal: AbortSignal,
): AsyncGenerator<StreamDelta & { firstTokenMs?: number; elapsedMs: number; routedTo?: string }> {
  const started = performance.now();
  const state: StreamDelta = { text: "", reasoning: "", toolCalls: [] };
  let routedTo: string | undefined;  // the model a router (local/auto) sent this request to
  let firstTokenMs: number | undefined;
  let completed = false;
  let reachedLimit = false;
  const request = { ...body, stream: true, stream_options: { include_usage: true } };
  const onResponse = (response: Response) => {
    routedTo = response.headers.get("X-LocalDeploy-Routed-To") || undefined;
  };
  for await (const data of postEventStream("/v1/chat/completions", request, signal, onResponse)) {
    if (data.trim() === "[DONE]") {
      completed = true;
      break;
    }
    const chunk: {
      error?: { message?: string; code?: string } | string;
      usage?: StreamDelta["usage"];
      choices?: Array<{ finish_reason?: string | null; delta?: { content?: string; reasoning_content?: string; reasoning?: string; tool_calls?: Array<{ index?: number; id?: string; function?: { name?: string; arguments?: string } }> } }>;
    } = JSON.parse(data);
    if (typeof chunk.error === "string") throw new ApiError(chunk.error, 500);
    if (chunk.error) throw new ApiError(chunk.error.message || "The model failed.", 500, chunk.error.code);
    if (chunk.usage) state.usage = chunk.usage;
    const choice = chunk.choices?.[0];
    // Some OpenAI-compatible runtimes end with a finish reason and omit [DONE].
    if (choice?.finish_reason) completed = true;
    if (choice?.finish_reason === "length") reachedLimit = true;
    const delta = choice?.delta;
    if (delta) {
      const piece = delta.content || "";
      const thinking = delta.reasoning_content || delta.reasoning || "";
      if ((piece || thinking) && firstTokenMs === undefined) firstTokenMs = performance.now() - started;
      state.text += piece;
      state.reasoning += thinking;
      for (const call of delta.tool_calls || []) {
        const index = call.index ?? state.toolCalls.length;
        const current = state.toolCalls[index] || { arguments: "" };
        state.toolCalls[index] = {
          id: call.id || current.id,
          name: call.function?.name || current.name,
          arguments: current.arguments + (call.function?.arguments || ""),
        };
      }
    }
    yield { ...state, toolCalls: [...state.toolCalls], firstTokenMs, elapsedMs: performance.now() - started, routedTo };
  }
  if (!completed) throw new ApiError("The model response ended early. Try sending the message again.", 200);
  if (!state.text.trim() && !state.toolCalls.length) {
    throw new ApiError(reachedLimit ? "The model reached its token limit before answering. Increase Max tokens or turn off reasoning." : "The model returned no answer.", 200);
  }
}

// --- shapes returned by the hub -------------------------------------------------------------------------------

export type Budget = {
  vram_total_mb: number;
  vram_free_mb: number;
  vram_used_mb: number;
  ram_total_mb: number;
  ram_available_mb: number;
  vram_reserve_mb: number;
  ram_reserve_mb: number;
  unified_memory?: boolean;
};

export type Resident = {
  dep_id: string;
  engine: string;
  model: string;
  vram_mb?: number | null;
  ram_mb?: number | null;
  last_used?: number;
  pinned?: boolean;
  busy?: boolean;
  exclusive?: boolean;
  ttl_minutes?: number | null;
  status?: string;
  source?: string;
  approximate?: boolean;
};

export type Estimate = {
  basis?: string;
  verdict?: string;
  headline?: string;
  vram_mb?: number;
  ram_mb?: number | null;
  context?: number;
  full_gpu_vram_mb?: number;
  weights_mb?: number;
  overhead_mb?: number;
  kv_mb?: number;
  kv_type?: string;
  kv_cache?: {
    mode: "full" | "sliding";
    source: "gguf" | "gpt-oss" | "fallback" | "default";
    reason?: string;
    sliding_layers?: number;
    window?: number;
    full_mb?: number;
  };
  placement?: string;
  gpu_layers?: number;
  cpu_moe_layers?: number;
  expert_options?: { cpu_moe_layers: number; vram_mb: number; ram_mb: number; verdict: string }[];
  estimated_vram_mb?: number | null;
  estimated_ram_mb?: number | null;
  measured_at?: number;
  measurement?: {
    engine: string;
    gpu?: string;
    context?: number;
    kv_type?: string;
    gpu_layers?: number;
    cpu_moe?: boolean;
    n_cpu_moe?: number;
    parallel?: number;
    batch?: number;
    ubatch?: number;
    fit?: boolean;
    swa_full?: boolean;
    source: "process" | "engine" | "gpu_delta";
  };
  speed?: string;
  model?: { arch?: string; quant?: string; params_b?: number };
};

export type Deployment = {
  id: string;
  engine: string;
  model: string;
  kind: string;
  context?: number | null;
  settings?: Record<string, unknown>;
  ttl_minutes?: number | null;
  pin?: boolean;
  title?: string;
  source?: string;
  enabled?: boolean;
  running?: Resident | null;
  estimate?: Estimate;
  quickcheck?: { decode_tps?: number; prefill_tps?: number; quality?: number; ttft_s?: number; items_per_s?: number; at?: number };
  duplicate_of?: string;
};

export type Group = { members: string[]; mode: string };

export type DeploymentsResponse = {
  deployments: Deployment[];
  names: Record<string, string>;
  names_before: Record<string, string>; // what going back returns a name to
  groups: Record<string, Group>;
  budget: Budget;
};

export type DoctorIssue = { id: string; severity: string; title: string; detail: string; fix?: { label?: string; id?: string } | null };

export type Engine = {
  name: string;
  title: string;
  kinds: string[];
  managed: boolean;
  /** null: finding out would start WSL, so nobody has looked yet. */
  installed: boolean | null;
  running?: boolean;
  version?: string;
  path?: string;
  notes?: string;
};

export type Variant = {
  ref: string;
  engine: string;
  quant?: string;
  size_bytes?: number | null;
  // An estimate, or (Hugging Face listings) a guess from the file size: "fits", "hybrid", "too big", "unknown".
  fit?: Estimate | string | null;
  quantize?: string; // Get & run makes this quantization once from the downloaded file (decision models)
  note?: string;
};

export type CatalogCard = {
  id: string;
  source: string;
  key: string;
  name: string;
  description?: string;
  params_b?: number | null;
  params_min_b?: number | null;  // the smallest size of a family listed in several (Ollama library)
  active_params_b?: number | null;
  context?: number | null;
  capabilities?: string[];
  use_cases?: string[];
  license?: string | null;
  gated?: boolean;
  downloads?: number;
  likes?: number;
  formats?: string[];
  engines?: string[];
  variants?: Variant[];
  url?: string | null;
  projectors?: Array<{ path: string; size: number }>;  // vision projectors of a GGUF repo; Get & run takes the first for chat
  needs?: { vram_mb?: number; ram_mb?: number; verdict?: string; headline?: string } | null;
  measured_tps?: Record<string, number> | null;
};

export type Pick = {
  rank: number;
  score: number;
  model: { id: string; source: string; name: string; description?: string; params_b?: number; capabilities?: string[]; url?: string | null };
  variant: Variant;
  engine: string;
  context: number;
  projector?: { path: string; size: number; on_disk?: boolean } | null; // llama.cpp chat models: downloaded with the file
  installed: boolean;
  estimate: { placement?: string; vram_mb?: number; ram_mb?: number };
  predicted_tps?: number | null;
  measured_tps?: number | null;
  measurement_source?: "local" | "reference" | null;
  reason: string;
  fits_now?: boolean; // false: it fits this machine once other programs give memory back
  freeing?: { vram_mb: number; ram_mb: number; message: string; held_by: Array<{ name: string; memory: "GPU" | "RAM"; mb: number }> } | null;
  device?: "cpu" | "gpu"; // decision models
  latency_ms?: number | null;
  get_and_run: { ref: string; engine: string; use_case: string; context?: number; device?: string; quantize?: string | null };
};

export type Recommendations = { success: boolean; error?: string; picks: Pick[]; better_if_freed?: Pick | null; considered: number };

export type LibraryItem = {
  id: string;
  store: string;
  name: string;
  format: string;
  path: string;
  size_bytes: number;
  frees_bytes: number;
  shares_files_with?: string[];
  modified?: number;
  vision?: boolean;
  runs_on?: string[];
  used_by: string[];
  loaded: boolean;
  unused: boolean;
};

export type Client = {
  id: string;
  title: string;
  installed: boolean;
  config_path?: string;
  session?: boolean; // started with local models for one session instead of being configured
  registered?: string[];
  missing?: string[];
  default_model?: string | null;
};

export type HubEvent = { at: number; kind: string; message: string; deployment?: string };
