import { useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowDownUp, Play, RefreshCw, Trash2 } from "lucide-react";
import { api, authHeaders, ok, type LibraryItem } from "../lib/api";
import { ago, bytes } from "../lib/format";
import { Badge, Button, Card, CardTitle, Dialog, Field, Input, Select, Spinner, Switch } from "../components/ui";
import { Empty, ErrorNote, Note, PageHeader } from "../components/common";

type LibraryResponse = {
  items: LibraryItem[];
  summary: { stores: Record<string, { bytes: number; count?: number }>; total_bytes: number; disk_free_gb: Record<string, number>; unused: string[] };
};

type Preview = { item: LibraryItem; frees_bytes: number; blocked?: string | null; needs_confirm: boolean; warning?: string | null };

type DownloadRow = { id: string; kind: string; ref: string; status: string; error?: string | null; progress?: { percent?: number; message?: string } };

function slug(text: string) {
  return text.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "").slice(0, 40) || "model";
}

/** The deployment that runs a model file from the library on llama.cpp (Ollama models run in place, from their blob). */
function runRef(item: LibraryItem): string | null {
  if (item.format !== "gguf") return null;
  return item.store === "ollama" ? `ollama:${item.name}` : item.path;
}

/** A model's name, badges and file: the same in the table and in the narrow-screen list. */
function ItemName({ item }: { item: LibraryItem }) {
  return (
    <>
      <p className="font-medium wrap-anywhere">
        {item.name} {item.loaded && <Badge tone="good">loaded</Badge>} {item.vision && <Badge tone="accent">vision</Badge>}
      </p>
      <p className="truncate text-xs text-muted" title={item.path}>
        {item.format} · {item.path}
      </p>
      {(item.shares_files_with || []).length > 0 && <p className="text-xs text-muted">Shares its weights with {(item.shares_files_with || []).join(", ")}</p>}
    </>
  );
}

function ItemActions({ item, onRun, onDelete }: { item: LibraryItem; onRun: (item: LibraryItem) => void; onDelete: (item: LibraryItem) => void }) {
  return (
    <>
      {runRef(item) && (
        <Button size="sm" variant="ghost" onClick={() => onRun(item)} title="Run on llama.cpp">
          <Play className="h-3.5 w-3.5" aria-hidden /> Run
        </Button>
      )}
      <Button size="sm" variant="ghost" onClick={() => onDelete(item)} aria-label={`Delete ${item.name}`}>
        <Trash2 className="h-3.5 w-3.5" aria-hidden />
      </Button>
    </>
  );
}

function DeleteDialog({ item, onClose }: { item: LibraryItem; onClose: () => void }) {
  const queryClient = useQueryClient();
  const preview = useQuery({
    queryKey: ["delete-preview", item.id],
    queryFn: () => api.post<Preview & { success: boolean; error?: string }>("/hub/library/delete-preview", { id: item.id }).then(ok),
  });
  const remove = useMutation({
    mutationFn: (force: boolean) => api.post<{ success: boolean; error?: string }>("/hub/library/delete", { id: item.id, confirm: true, force }).then(ok),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["library"] });
      onClose();
    },
  });
  const p = preview.data;
  return (
    <Dialog open onOpenChange={(open) => !open && onClose()} title={`Delete ${item.name}?`} description={item.path}>
      {preview.isLoading ? (
        <Spinner />
      ) : (
        <div className="flex flex-col gap-3 text-sm">
          <ErrorNote error={preview.error || remove.error} />
          {p && <p>This frees {bytes(p.frees_bytes)} on disk.</p>}
          {p?.warning && p.warning !== p.blocked && <Note>{p.warning}</Note>}
          {p?.blocked && <ErrorNote error={p.blocked} />}
          <div className="flex justify-end gap-2">
            <Button variant="ghost" onClick={onClose}>
              Keep it
            </Button>
            {p?.blocked ? (
              <Button variant="danger" busy={remove.isPending} onClick={() => remove.mutate(true)}>
                Delete anyway
              </Button>
            ) : (
              <Button variant="danger" busy={remove.isPending} disabled={!p} onClick={() => remove.mutate(false)}>
                <Trash2 className="h-4 w-4" aria-hidden /> Delete
              </Button>
            )}
          </div>
        </div>
      )}
    </Dialog>
  );
}

function RunDialog({ item, onClose }: { item: LibraryItem; onClose: () => void }) {
  const queryClient = useQueryClient();
  const [id, setId] = useState(slug(`${item.name}`));
  const [name, setName] = useState("");
  const [kind, setKind] = useState("chat");
  const create = useMutation({
    mutationFn: async () => {
      const model = runRef(item);
      await api.post<{ success: boolean; error?: string }>("/hub/deployments", { id, engine: "llamacpp", model, kind }).then(ok);
      if (name.trim()) await api.post<{ success: boolean; error?: string }>("/hub/names", { name: name.trim(), deployment: id }).then(ok);
      await api.post<{ success: boolean; error?: string }>(`/hub/deployments/${encodeURIComponent(id)}/start`).then(ok);
    },
    onSuccess: () => {
      queryClient.invalidateQueries();
      onClose();
    },
  });
  return (
    <Dialog open onOpenChange={(open) => !open && onClose()} title={`Run ${item.name} on llama.cpp`} description="Creates a deployment for this file and starts it. Ollama models run from their own file, so nothing is copied.">
      <form
        className="flex flex-col gap-3"
        onSubmit={(event) => {
          event.preventDefault();
          create.mutate();
        }}
      >
        <Field label="Deployment id">
          <Input value={id} onChange={(e) => setId(e.target.value)} required />
        </Field>
        <Field label="Kind">
          <Select value={kind} onChange={(e) => setKind(e.target.value)}>
            <option value="chat">Chat</option>
            <option value="embed">Embeddings</option>
            <option value="rerank">Rerank</option>
            <option value="decision">Decision</option>
          </Select>
        </Field>
        <Field label="Name for clients (optional)" hint="For example local/fast. Leave empty to use the deployment id.">
          <Input value={name} onChange={(e) => setName(e.target.value)} />
        </Field>
        <ErrorNote error={create.error} />
        <Button type="submit" variant="primary" busy={create.isPending}>
          Create and start
        </Button>
      </form>
    </Dialog>
  );
}

function AddFile() {
  const queryClient = useQueryClient();
  const [path, setPath] = useState("");
  const [name, setName] = useState("");
  const add = useMutation({
    mutationFn: async () => {
      const checked = await api.post<{ success: boolean; error?: string; path?: string }>("/system/check-local-gguf", { path }).then(ok);
      const file = checked.path || path.trim();
      const id = slug(file.split(/[\\/]/).pop()!.replace(/\.gguf$/i, ""));
      await api.post<{ success: boolean; error?: string }>("/hub/deployments", { id, engine: "llamacpp", model: file }).then(ok);
      if (name.trim()) await api.post<{ success: boolean; error?: string }>("/hub/names", { name: name.trim(), deployment: id }).then(ok);
      return id;
    },
    onSuccess: () => queryClient.invalidateQueries(),
  });
  return (
    <Card>
      <CardTitle title="Add a model file" hint="A .gguf file already on this machine becomes a llama.cpp deployment; nothing is copied." />
      <form
        className="flex flex-wrap items-end gap-2"
        onSubmit={(event) => {
          event.preventDefault();
          add.mutate();
        }}
      >
        <Field label="Path to the .gguf file" className="flex-1 basis-72">
          <Input value={path} onChange={(e) => setPath(e.target.value)} placeholder="D:\models\Qwen3-8B-Q4_K_M.gguf" required />
        </Field>
        <Field label="Name (optional)">
          <Input value={name} onChange={(e) => setName(e.target.value)} placeholder="local/mine" />
        </Field>
        <Button type="submit" busy={add.isPending}>
          Add
        </Button>
      </form>
      <ErrorNote className="mt-2" error={add.error} />
      {add.data && <Note className="mt-2">Added deployment {add.data}. Start it on the Run page.</Note>}
      <ImportUrl />
    </Card>
  );
}

function ImportUrl() {
  const queryClient = useQueryClient();
  const [url, setUrl] = useState("");
  const [lines, setLines] = useState<string[]>([]);
  const [error, setError] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);
  async function start() {
    setBusy(true);
    setError(null);
    setLines([]);
    try {
      const response = await fetch("/models/import-url", {
        method: "POST",
        headers: { "Content-Type": "application/json", ...authHeaders() },
        body: JSON.stringify({ url: url.trim() }),
      });
      if (!(response.headers.get("content-type") || "").includes("event-stream")) {
        const data = await response.json();
        throw new Error(data?.error || `HTTP ${response.status}`);
      }
      const reader = response.body!.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const events = buffer.split("\n\n");
        buffer = events.pop() || "";
        for (const raw of events) {
          const line = raw.split("\n").find((l) => l.startsWith("data:"));
          if (!line) continue;
          const event = JSON.parse(line.slice(5));
          if (event.error) throw new Error(event.error);
          if (event.status) setLines((prev) => [...prev.slice(-4), String(event.status)]);
        }
      }
      queryClient.invalidateQueries({ queryKey: ["library"] });
    } catch (e) {
      setError(e);
    } finally {
      setBusy(false);
    }
  }
  return (
    <form
      className="mt-4 flex flex-col gap-2 border-t border-line pt-3"
      onSubmit={(event) => {
        event.preventDefault();
        void start();
      }}
    >
      <div className="flex flex-wrap items-end gap-2">
        <Field label="Or a .gguf URL (imported into Ollama)" className="flex-1 basis-72">
          <Input type="url" value={url} onChange={(e) => setUrl(e.target.value)} placeholder="https://huggingface.co/…/resolve/main/model-Q4_K_M.gguf" required />
        </Field>
        <Button type="submit" busy={busy}>
          Import
        </Button>
      </div>
      {lines.length > 0 && <p className="text-xs text-muted" role="status">{lines[lines.length - 1]}</p>}
      <ErrorNote error={error} />
    </form>
  );
}

function Downloads() {
  const queryClient = useQueryClient();
  const downloads = useQuery({
    queryKey: ["downloads"],
    queryFn: () => api.get<{ downloads: DownloadRow[] }>("/hub/downloads"),
    refetchInterval: (q) => ((q.state.data?.downloads || []).some((d) => ["queued", "running", "downloading"].includes(d.status)) ? 2000 : 15000),
  });
  const act = useMutation({
    mutationFn: ({ id, action }: { id: string; action: string }) => api.post<{ success: boolean; error?: string }>(`/hub/downloads/${id}/${action}`).then(ok),
    onSettled: () => queryClient.invalidateQueries({ queryKey: ["downloads"] }),
  });
  const rows = downloads.data?.downloads || [];
  if (rows.length === 0) return null;
  return (
    <Card>
      <CardTitle title="Downloads" hint="One at a time. They resume after a pause or a restart and are checked against published checksums." />
      <ErrorNote error={act.error} />
      <ul className="flex flex-col gap-2">
        {rows.map((d) => (
          <li key={d.id} className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-line px-3 py-2 text-sm">
            <div className="min-w-0">
              <p className="truncate font-mono text-xs">{d.ref}</p>
              <p className="text-xs text-muted">
                {d.status}
                {d.progress?.percent ? ` · ${Math.round(d.progress.percent)}%` : ""}
                {d.progress?.message ? ` · ${d.progress.message}` : ""}
                {d.error ? ` · ${d.error}` : ""}
              </p>
            </div>
            <div className="flex gap-1">
              {["running", "queued", "downloading"].includes(d.status) && (
                <Button size="sm" variant="ghost" onClick={() => act.mutate({ id: d.id, action: "pause" })}>
                  Pause
                </Button>
              )}
              {["paused", "failed"].includes(d.status) && (
                <Button size="sm" variant="ghost" onClick={() => act.mutate({ id: d.id, action: "resume" })}>
                  Resume
                </Button>
              )}
              {!["done", "cancelled"].includes(d.status) && (
                <Button size="sm" variant="ghost" onClick={() => act.mutate({ id: d.id, action: "cancel" })}>
                  Cancel
                </Button>
              )}
            </div>
          </li>
        ))}
      </ul>
    </Card>
  );
}

export default function LibraryPage() {
  const queryClient = useQueryClient();
  const [store, setStore] = useState("");
  const [filter, setFilter] = useState("");
  const [unusedOnly, setUnusedOnly] = useState(false);
  const [sortBy, setSortBy] = useState<"name" | "size" | "modified">("size");
  const [deleting, setDeleting] = useState<LibraryItem | null>(null);
  const [running, setRunning] = useState<LibraryItem | null>(null);
  const [refresh, setRefresh] = useState(false);
  const library = useQuery({
    queryKey: ["library", refresh],
    queryFn: () => api.get<LibraryResponse>(`/hub/library${refresh ? "?refresh=true" : ""}`),
  });
  const items = useMemo(() => {
    const all = library.data?.items || [];
    const needle = filter.trim().toLowerCase();
    const shown = all.filter((i) => (!store || i.store === store) && (!unusedOnly || i.unused) && (!needle || `${i.name} ${i.path}`.toLowerCase().includes(needle)));
    return [...shown].sort((a, b) =>
      sortBy === "name" ? a.name.localeCompare(b.name) : sortBy === "modified" ? (b.modified || 0) - (a.modified || 0) : b.size_bytes - a.size_bytes,
    );
  }, [library.data, store, filter, unusedOnly, sortBy]);
  const summary = library.data?.summary;
  const stores = Object.keys(summary?.stores || {});
  return (
    <>
      <PageHeader
        title="Library"
        hint="Every model on this machine: Ollama, Strata, the Hugging Face cache, GGUF folders and WSL. What uses each one, which files are shared, and what deleting it frees."
        actions={
          <Button
            busy={library.isFetching}
            onClick={() => {
              setRefresh(true);
              queryClient.invalidateQueries({ queryKey: ["library"] });
            }}
          >
            <RefreshCw className="h-4 w-4" aria-hidden /> Rescan
          </Button>
        }
      />
      {summary && (
        <div className="mb-5 grid gap-3 sm:grid-cols-2 lg:grid-cols-4" data-testid="library-summary">
          <Card>
            <p className="text-xs text-muted">On disk</p>
            <p className="text-xl font-semibold">{bytes(summary.total_bytes)}</p>
            <p className="text-xs text-muted">{library.data?.items.length} models</p>
          </Card>
          <Card>
            <p className="text-xs text-muted">Free</p>
            <p className="text-xl font-semibold">
              {Object.entries(summary.disk_free_gb)
                .map(([drive, free]) => `${drive} ${free.toFixed(0)} GB`)
                .join(" · ")}
            </p>
          </Card>
          <Card>
            <p className="text-xs text-muted">Not used by any deployment or client</p>
            <p className="text-xl font-semibold">{summary.unused.length}</p>
          </Card>
          <Card>
            <p className="text-xs text-muted">By store</p>
            <p className="text-sm">
              {stores.map((s) => `${s} ${bytes(summary.stores[s].bytes)}`).join(" · ")}
            </p>
          </Card>
        </div>
      )}
      <Card className="mb-5">
        <div className="mb-3 flex flex-wrap items-end gap-3">
          <Field label="Filter" className="min-w-56 flex-1">
            <Input value={filter} onChange={(e) => setFilter(e.target.value)} placeholder="Name or path" />
          </Field>
          <Field label="Store">
            <Select value={store} onChange={(e) => setStore(e.target.value)}>
              <option value="">All</option>
              {stores.map((s) => (
                <option key={s} value={s}>
                  {s}
                </option>
              ))}
            </Select>
          </Field>
          <Field label="Sort">
            <Select value={sortBy} onChange={(e) => setSortBy(e.target.value as typeof sortBy)}>
              <option value="size">Largest first</option>
              <option value="name">Name</option>
              <option value="modified">Newest first</option>
            </Select>
          </Field>
          <Switch checked={unusedOnly} onChange={setUnusedOnly} label="Unused only" />
        </div>
        <ErrorNote error={library.error} />
        {library.isLoading ? (
          <Spinner label="Scanning the model stores…" />
        ) : items.length === 0 ? (
          <Empty>No models match.</Empty>
        ) : (
          <>
          {/* Phones and narrow windows: one model per block. The table's six columns only fit from lg up. */}
          <ul className="flex flex-col lg:hidden" data-testid="library-list">
            {items.map((item) => (
              <li key={item.id} className="min-w-0 border-t border-line py-2 text-sm">
                <ItemName item={item} />
                <p className="mt-1 text-xs text-muted">
                  {item.store} · {bytes(item.size_bytes)}
                  {item.frees_bytes !== undefined && item.frees_bytes !== item.size_bytes && ` (frees ${bytes(item.frees_bytes)})`} · used by{" "}
                  {(item.used_by || []).length ? item.used_by.join(", ") : "nothing"} · {ago(item.modified)}
                </p>
                <div className="mt-1 flex gap-1">
                  <ItemActions item={item} onRun={setRunning} onDelete={setDeleting} />
                </div>
              </li>
            ))}
          </ul>
          <div className="hidden overflow-x-auto lg:block">
            <table className="w-full text-sm" data-testid="library-table">
              <caption className="sr-only">Models on disk</caption>
              <thead className="text-left text-xs text-muted">
                <tr>
                  <th className="py-1 font-medium">Model</th>
                  <th className="font-medium">Store</th>
                  <th className="font-medium">
                    <span className="inline-flex items-center gap-1">
                      Size <ArrowDownUp className="h-3 w-3" aria-hidden />
                    </span>
                  </th>
                  <th className="font-medium">Used by</th>
                  <th className="font-medium">Changed</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {items.map((item) => (
                  <tr key={item.id} className="border-t border-line align-top">
                    <td className="max-w-md py-2">
                      <ItemName item={item} />
                    </td>
                    <td className="py-2">{item.store}</td>
                    <td className="py-2 whitespace-nowrap">
                      {bytes(item.size_bytes)}
                      {item.frees_bytes !== undefined && item.frees_bytes !== item.size_bytes && <span className="block text-xs text-muted">frees {bytes(item.frees_bytes)}</span>}
                    </td>
                    <td className="py-2 text-xs">{(item.used_by || []).length ? item.used_by.join(", ") : <span className="text-muted">nothing</span>}</td>
                    <td className="py-2 text-xs text-muted whitespace-nowrap">{ago(item.modified)}</td>
                    <td className="py-2 text-right whitespace-nowrap">
                      <ItemActions item={item} onRun={setRunning} onDelete={setDeleting} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          </>
        )}
      </Card>
      <div className="grid gap-5 lg:grid-cols-2">
        <AddFile />
        <Downloads />
      </div>
      {deleting && <DeleteDialog item={deleting} onClose={() => setDeleting(null)} />}
      {running && <RunDialog item={running} onClose={() => setRunning(null)} />}
    </>
  );
}
