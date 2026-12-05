import { useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { Download, ExternalLink, Gauge, Search } from "lucide-react";
import { api, ok, type CatalogCard, type Estimate, type Pick, type Variant } from "../lib/api";
import { bytes, count, gb, params, tps, USE_CASES, verdictTone } from "../lib/format";
import { Badge, Button, Card, CardTitle, Dialog, Field, Input, Select, Spinner, Tabs } from "../components/ui";
import { Empty, ErrorNote, JobView, PageHeader } from "../components/common";

const SOURCES = [
  { id: "", label: "Every source" },
  { id: "curated", label: "Curated" },
  { id: "ollama", label: "Ollama library" },
  { id: "huggingface", label: "Hugging Face" },
  { id: "lmstudio", label: "LM Studio picks" },
  { id: "modelscope", label: "ModelScope" },
  { id: "strata", label: "Strata" },
  { id: "llmfit", label: "llmfit" },
];

const DEFAULT_NAME: Record<string, string> = {
  coding: "local/coder",
  chat: "local/chat",
  vision: "local/vision",
  long: "local/long",
  fast: "local/fast",
  embed: "local/embed",
  rerank: "local/rerank",
};

export function GetAndRun({ variant, useCase, onClose }: { variant: { ref: string; engine: string }; useCase: string; onClose?: () => void }) {
  const [name, setName] = useState(DEFAULT_NAME[useCase] || "local/chat");
  const [jobId, setJobId] = useState<string | null>(null);
  const start = useMutation({
    mutationFn: () =>
      api
        .post<{ success: boolean; error?: string; job: { id: string } }>("/hub/get-and-run", {
          ref: variant.ref,
          engine: variant.engine,
          use_case: useCase,
          name: name.trim() || undefined,
          check: true,
        })
        .then(ok),
    onSuccess: (data) => setJobId(data.job.id),
  });
  return (
    <div className="flex flex-col gap-3 rounded-lg border border-line p-3">
      <p className="text-sm text-muted">
        Downloads <span className="font-mono text-fg">{variant.ref}</span> (resumable, checksum-verified), deploys it on {variant.engine}, starts it, runs a one-minute speed and
        quality check, and answers to the name below.
      </p>
      <div className="flex flex-wrap items-end gap-2">
        <Field label="Name clients use" className="min-w-56 flex-1">
          <Input value={name} onChange={(e) => setName(e.target.value)} />
        </Field>
        <Button variant="primary" busy={start.isPending} disabled={!!jobId} onClick={() => start.mutate()}>
          <Download className="h-4 w-4" aria-hidden />
          Get &amp; run
        </Button>
        {onClose && (
          <Button variant="ghost" onClick={onClose}>
            Close
          </Button>
        )}
      </div>
      <ErrorNote error={start.error} />
      {jobId && <JobView jobId={jobId} />}
    </div>
  );
}

function FitBadge({ estimate }: { estimate?: { verdict?: string; headline?: string } | null }) {
  if (!estimate?.verdict) return null;
  const tone = verdictTone(estimate.verdict);
  const v = estimate.verdict.toLowerCase();
  // "slow" means it runs entirely on the CPU: on a machine without a GPU that is every model, not a tight fit.
  const word = ["slow", "cpu"].includes(v) ? "on CPU" : tone === "good" ? "fits" : tone === "warn" ? "tight" : tone === "bad" ? "won't fit" : estimate.verdict;
  return (
    <Badge tone={tone === "muted" ? "muted" : tone} title={estimate.headline}>
      {word}
    </Badge>
  );
}

// An Ollama tag ("135m", "8b-instruct-q8_0") says more than its quant, which is often just "default".
function variantLabel(variant: Variant): string {
  const quant = variant.quant && variant.quant !== "default" ? variant.quant : "";
  if (variant.engine !== "ollama") return quant || variant.ref.split("/").pop() || variant.ref;
  const tag = variant.ref.split(":")[1] || variant.ref;
  return quant && !tag.toLowerCase().includes(quant.toLowerCase()) ? `${tag} · ${quant}` : tag;
}

// Hugging Face listings carry a quick guess from the file size alone ("fits", "hybrid", "too big"); Check fit
// reads the model's header for the exact figure.
const SIZE_GUESS: Record<string, string> = { fits: "fits", hybrid: "partial", "too big": "wont_fit" };

function VariantRow({ variant, useCase, onGet }: { variant: Variant; useCase: string; onGet: (v: Variant) => void }) {
  const known = variant.fit && typeof variant.fit === "object" && variant.fit.verdict ? (variant.fit as Estimate) : null;
  const guess = typeof variant.fit === "string" ? SIZE_GUESS[variant.fit] : undefined;
  const [estimate, setEstimate] = useState<Estimate | null>(known);
  const check = useMutation({
    mutationFn: () =>
      api.get<{ success: boolean; error?: string; estimate: Estimate }>(`/hub/discover-estimate?ref=${encodeURIComponent(variant.ref)}&use_case=${useCase}`).then(ok),
    onSuccess: (data) => setEstimate(data.estimate),
  });
  return (
    <tr className="border-t border-line align-top">
      <td className="py-2 font-mono text-xs" title={variant.ref}>
        {variantLabel(variant)}
      </td>
      <td className="py-2">{variant.engine}</td>
      <td className="py-2">{bytes(variant.size_bytes)}</td>
      <td className="py-2">
        {estimate ? (
          <div className="flex flex-col gap-0.5">
            <FitBadge estimate={estimate} />
            <span className="text-xs text-muted">{estimate.headline || `${gb(estimate.vram_mb)} VRAM + ${gb(estimate.ram_mb)} RAM`}</span>
          </div>
        ) : (
          <div className="flex flex-wrap items-center gap-1.5">
            {guess && <FitBadge estimate={{ verdict: guess, headline: "From the file size. Check fit reads the model's header for the exact figure." }} />}
            <Button size="sm" variant="ghost" busy={check.isPending} onClick={() => check.mutate()} title="Reads only the model file's header">
              <Gauge className="h-3.5 w-3.5" aria-hidden /> Check fit
            </Button>
          </div>
        )}
        {check.error && <span className="text-xs text-bad">{(check.error as Error).message}</span>}
      </td>
      <td className="py-2 text-right">
        <Button size="sm" variant="primary" onClick={() => onGet(variant)}>
          Get &amp; run
        </Button>
      </td>
    </tr>
  );
}

function ModelDetail({ card, useCase, onClose }: { card: CatalogCard; useCase: string; onClose: () => void }) {
  const detail = useQuery({
    queryKey: ["discover-detail", card.source, card.key],
    queryFn: () =>
      api
        .get<{ success: boolean; error?: string; model: CatalogCard }>(`/hub/discover/${card.source}/${card.key.split("/").map(encodeURIComponent).join("/")}`)
        .then(ok)
        .then((data) => data.model),
  });
  const [chosen, setChosen] = useState<Variant | null>(null);
  const model = detail.data || card;
  const variants = detail.data?.variants || card.variants || [];
  return (
    <Dialog open onOpenChange={(open) => !open && onClose()} wide title={model.name} description={model.description || `${model.source} · ${params(model.params_b, model.active_params_b)}`}>
      <div className="mb-3 flex flex-wrap gap-2">
        <Badge>{model.source}</Badge>
        {model.params_b ? <Badge>{params(model.params_b, model.active_params_b)}</Badge> : null}
        {model.context ? <Badge>{Math.round(model.context / 1024)}K context</Badge> : null}
        {(model.capabilities || []).map((c) => (
          <Badge key={c} tone="accent">
            {c}
          </Badge>
        ))}
        {model.license && <Badge>{model.license}</Badge>}
        {model.gated && <Badge tone="warn">gated: needs HF_TOKEN</Badge>}
        {model.url && (
          <a href={model.url} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 text-xs text-accent underline">
            Model page <ExternalLink className="h-3 w-3" aria-hidden />
          </a>
        )}
      </div>
      {chosen ? (
        <GetAndRun variant={chosen} useCase={useCase} onClose={() => setChosen(null)} />
      ) : detail.isLoading ? (
        <Spinner label="Reading the model's files…" />
      ) : (
        <>
          <ErrorNote error={detail.error} />
          {variants.length === 0 ? (
            <Empty>No downloadable variants were found for this model.</Empty>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-sm" data-testid="variants">
                <caption className="sr-only">Variants</caption>
                <thead className="text-left text-xs text-muted">
                  <tr>
                    <th className="py-1 font-medium">Quant</th>
                    <th className="font-medium">Engine</th>
                    <th className="font-medium">Size</th>
                    <th className="font-medium">On this machine</th>
                    <th />
                  </tr>
                </thead>
                <tbody>
                  {variants.map((v) => (
                    <VariantRow key={`${v.engine}-${v.ref}`} variant={v} useCase={useCase} onGet={setChosen} />
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </>
      )}
    </Dialog>
  );
}

function Shelf({ useCase }: { useCase: string }) {
  const [prefer, setPrefer] = useState("balanced");
  const [chosen, setChosen] = useState<Pick | null>(null);
  const recs = useQuery({
    queryKey: ["recommend", useCase, prefer],
    queryFn: () => api.get<{ success: boolean; error?: string; picks: Pick[]; considered: number }>(`/hub/recommend?use_case=${useCase}&prefer=${prefer}&limit=3`).then(ok),
    staleTime: 10 * 60 * 1000,
  });
  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center gap-3">
        <p className="text-sm text-muted">{USE_CASES.find((u) => u.id === useCase)?.hint}.</p>
        <Select value={prefer} onChange={(e) => setPrefer(e.target.value)} aria-label="Prefer" className="ml-auto">
          <option value="balanced">Balanced</option>
          <option value="quality">Best quality</option>
          <option value="speed">Fastest</option>
        </Select>
      </div>
      {recs.isLoading ? (
        <Spinner label="Ranking models for this machine (reads model headers for the top candidates)…" />
      ) : (
        <>
          <ErrorNote error={recs.error} />
          <div className="grid gap-3 md:grid-cols-3" data-testid="picks">
            {(recs.data?.picks || []).map((p) => (
              <div key={p.model.id + p.variant.ref} className="flex flex-col gap-2 rounded-lg border border-line p-3">
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <p className="text-xs text-muted">#{p.rank}</p>
                    <p className="font-semibold leading-tight">{p.model.name}</p>
                  </div>
                  {p.installed ? <Badge tone="good">on disk</Badge> : <Badge>{p.engine}</Badge>}
                </div>
                <p className="text-sm">{p.reason}</p>
                <p className="text-xs text-muted">
                  {p.variant.quant} · {gb(p.estimate.vram_mb)} VRAM + {gb(p.estimate.ram_mb)} RAM · {p.measured_tps ? `measured ${tps(p.measured_tps)}` : p.predicted_tps ? `about ${tps(p.predicted_tps)}` : ""}
                </p>
                <Button variant="primary" size="sm" className="mt-auto" onClick={() => setChosen(p)}>
                  Get &amp; run
                </Button>
              </div>
            ))}
          </div>
          {recs.data && recs.data.picks.length === 0 && <Empty>No model fits this machine for this use case.</Empty>}
        </>
      )}
      {chosen && (
        <Dialog open onOpenChange={(open) => !open && setChosen(null)} title={chosen.model.name} description={chosen.reason}>
          <GetAndRun variant={chosen.get_and_run} useCase={useCase} onClose={() => setChosen(null)} />
        </Dialog>
      )}
    </div>
  );
}

export default function DiscoverPage() {
  const [query, setQuery] = useState("");
  const [submitted, setSubmitted] = useState<string | null>(null);
  const [source, setSource] = useState("");
  const [useCase, setUseCase] = useState("coding");
  const [shelf, setShelf] = useState("coding");
  const [open, setOpen] = useState<CatalogCard | null>(null);
  const [showAll, setShowAll] = useState(false);
  const search = useQuery({
    queryKey: ["discover", submitted, source, useCase],
    enabled: submitted !== null,
    queryFn: () =>
      api
        .get<{ success: boolean; error?: string; results: CatalogCard[]; errors: Record<string, string> }>(
          `/hub/discover?q=${encodeURIComponent(submitted || "")}&limit=30${source ? `&source=${source}` : ""}`,
        )
        .then(ok),
  });
  const results = search.data?.results || [];
  // Every source answers a broad query: show a first screenful, with counts that narrow it to one source.
  const FIRST = 12;
  const bySource = results.reduce<Record<string, number>>((acc, card) => ({ ...acc, [card.source]: (acc[card.source] || 0) + 1 }), {});
  const shown = showAll ? results : results.slice(0, FIRST);
  return (
    <>
      <PageHeader title="Discover" hint="Models worth trying on this machine, and a search across Hugging Face, the Ollama library, LM Studio's picks, ModelScope, Strata, llmfit and LocalDeploy's curated list." />
      <Card className="mb-5">
        <CardTitle title="Recommended for this machine" hint="Ranked by expected quality and the speed this hardware gives, with the exact quant and engine." />
        <div className="mb-4">
          <Tabs value={shelf} onChange={setShelf} items={USE_CASES.map((u) => ({ id: u.id, label: u.label }))} />
        </div>
        <Shelf key={shelf} useCase={shelf} />
      </Card>
      <Card>
        <CardTitle title="Search" />
        <form
          className="mb-4 flex flex-wrap items-end gap-2"
          onSubmit={(event) => {
            event.preventDefault();
            setSubmitted(query.trim());
            setShowAll(false);
          }}
        >
          <Field label="Model" className="min-w-64 flex-1">
            <Input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="qwen3, gemma, embedding, …" aria-label="Search models" />
          </Field>
          <Field label="Source">
            <Select value={source} onChange={(e) => setSource(e.target.value)} aria-label="Source">
              {SOURCES.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.label}
                </option>
              ))}
            </Select>
          </Field>
          <Field label="Use">
            <Select value={useCase} onChange={(e) => setUseCase(e.target.value)} aria-label="Use">
              {USE_CASES.map((u) => (
                <option key={u.id} value={u.id}>
                  {u.label}
                </option>
              ))}
            </Select>
          </Field>
          <Button type="submit" variant="primary">
            <Search className="h-4 w-4" aria-hidden /> Search
          </Button>
        </form>
        {search.isFetching && <Spinner label="Searching…" />}
        <ErrorNote error={search.error} />
        {Object.entries(search.data?.errors || {}).map(([name, message]) => (
          <p key={name} className="text-xs text-muted">
            {name}: {message}
          </p>
        ))}
        {submitted !== null && !search.isFetching && results.length === 0 && !search.error && <Empty>Nothing found.</Empty>}
        {!source && Object.keys(bySource).length > 1 && (
          <div className="mb-3 flex flex-wrap items-center gap-1.5 text-sm text-muted" data-testid="result-sources">
            <span className="mr-1">
              {results.length} results from {Object.keys(bySource).length} sources. Only:
            </span>
            {Object.entries(bySource).map(([id, n]) => (
              <button
                key={id}
                type="button"
                onClick={() => {
                  setSource(id);
                  setShowAll(false);
                }}
                className="rounded-full border border-line px-2 py-0.5 text-xs hover:border-accent hover:text-fg"
              >
                {SOURCES.find((s) => s.id === id)?.label || id} {n}
              </button>
            ))}
          </div>
        )}
        <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3" data-testid="results">
          {shown.map((card) => (
            <button
              key={card.id}
              type="button"
              onClick={() => setOpen(card)}
              className="flex flex-col gap-2 rounded-lg border border-line p-3 text-left hover:border-accent"
            >
              <div className="flex items-start justify-between gap-2">
                <span className="font-semibold leading-tight">{card.name}</span>
                <Badge>{card.source}</Badge>
              </div>
              {card.description && <span className="line-clamp-2 text-sm text-muted">{card.description}</span>}
              <span className="flex flex-wrap gap-1">
                {card.params_b ? <Badge>{params(card.params_b, card.active_params_b)}</Badge> : null}
                {(card.capabilities || []).slice(0, 3).map((c) => (
                  <Badge key={c} tone="accent">
                    {c}
                  </Badge>
                ))}
                <FitBadge estimate={card.needs} />
                {card.downloads ? <Badge>{count(card.downloads)} downloads</Badge> : null}
              </span>
            </button>
          ))}
        </div>
        {results.length > shown.length && (
          <div className="mt-3 flex justify-center">
            <Button variant="ghost" onClick={() => setShowAll(true)}>
              Show all {results.length}
            </Button>
          </div>
        )}
      </Card>
      {open && <ModelDetail card={open} useCase={useCase} onClose={() => setOpen(null)} />}
    </>
  );
}
