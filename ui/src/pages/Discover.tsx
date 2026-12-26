import { useId, useState } from "react";
import { useSearchParams } from "react-router";
import { useMutation, useQuery } from "@tanstack/react-query";
import { ExternalLink, Gauge, Search } from "lucide-react";
import { api, ok, type CatalogCard, type Estimate, type Pick, type Recommendations, type Variant } from "../lib/api";
import { bytes, cn, count, gb, params, seconds, tps, USE_CASES, verdictTone } from "../lib/format";
import { Badge, Button, Card, CardTitle, Dialog, Field, Input, Select, Spinner, Tabs } from "../components/ui";
import { BetterIfFreed, Empty, ErrorNote, PageHeader, Working } from "../components/common";
import { GetAndRun } from "../components/GetAndRun";
import { CacheNote, contextSize, placementLabel } from "../components/MemoryDetails";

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

// Hugging Face and Ollama listings carry a quick guess from the file size alone ("fits", "hybrid", "cpu", "too big");
// Check fit reads the model's header to include cache and buffer estimates.
const SIZE_GUESS: Record<string, string> = { fits: "fits", hybrid: "partial", cpu: "cpu", "too big": "wont_fit" };

const MEMORY_COLUMNS = [
  ["kv_mb", "KV cache"],
  ["full_gpu_vram_mb", "Full GPU"],
  ["vram_mb", "VRAM"],
  ["ram_mb", "RAM"],
] as const;

function ContextEstimates({ selected, rows }: { selected: Estimate; rows: Estimate[] }) {
  return (
    <div className="rounded-lg border border-line bg-panel-2 p-2 text-xs">
      <table className="w-full tabular-nums max-sm:block" data-testid="context-estimates">
        <caption className="pb-2 text-left max-sm:block">
          <span className="font-semibold">Estimated memory in MiB</span>
          {selected.weights_mb != null && ` · ${selected.weights_mb.toLocaleString()} weights`}
          {selected.overhead_mb != null && ` · ${selected.overhead_mb.toLocaleString()} overhead`}
          {selected.kv_type && ` · ${selected.kv_type} KV cache`}
        </caption>
        <thead className="text-left text-muted max-sm:sr-only">
          <tr>
            <th scope="col" className="p-1 font-medium">Context</th>
            {MEMORY_COLUMNS.map(([key, label]) => <th scope="col" key={key} className="p-1 text-right font-medium">{label}</th>)}
            <th scope="col" className="pl-3 font-medium">Placement</th>
            <th scope="col" className="p-1 font-medium">Fit</th>
          </tr>
        </thead>
        <tbody className="max-sm:block">
          {rows.map((row) => (
            <tr key={row.context} className={cn("border-t border-line max-sm:grid max-sm:grid-cols-2 max-sm:items-center", row.context === selected.context && "bg-accent/5")}>
              <th scope="row" className="p-1 text-left font-semibold">
                <span>{contextSize(row.context)}</span>
                {row.context === selected.context && <span className="ml-1 text-accent">selected</span>}
              </th>
              {MEMORY_COLUMNS.map(([key, label]) => (
                <td key={key} className="p-1 sm:text-right">
                  <span className="block text-muted sm:hidden" aria-hidden>{label}</span>
                  {row[key]?.toLocaleString() ?? "–"}
                </td>
              ))}
              <td className="max-sm:col-span-2 max-sm:p-1 sm:pl-3">{placementLabel(row)}</td>
              <td className="p-1 max-sm:col-start-2 max-sm:row-start-1 max-sm:text-right"><FitBadge estimate={row} /></td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="mt-2 text-muted">Full GPU assumes all weights, KV cache and buffers stay on the GPU. VRAM and RAM show the estimated split on this machine.</p>
      <CacheNote estimate={selected} />
      {selected.expert_options?.length ? (
        <details className="mt-2 border-t border-line pt-2" data-testid="expert-options">
          <summary className="cursor-pointer font-medium">Compare expert placement at {contextSize(selected.context)}</summary>
          <p className="my-2 text-muted">These estimates keep the other weights and cache on the GPU. Moving experts from the first layers to RAM can free GPU memory. This comparison does not change your settings.</p>
          <ul className="space-y-1 tabular-nums">
            {selected.expert_options.map((row, index, options) => (
              <li key={row.cpu_moe_layers} className="flex flex-wrap items-center justify-between gap-1 rounded bg-panel p-2">
                <span className="font-medium">{!index ? "All experts on GPU" : index === options.length - 1 ? "All experts in RAM" : `First ${row.cpu_moe_layers} layers’ experts in RAM`}</span>
                <span>{row.vram_mb.toLocaleString()} MiB VRAM · {row.ram_mb.toLocaleString()} MiB RAM</span>
                <FitBadge estimate={row} />
              </li>
            ))}
          </ul>
        </details>
      ) : null}
    </div>
  );
}

function VariantRow({ variant, useCase, onGet }: { variant: Variant; useCase: string; onGet: (v: Variant) => void }) {
  const known = variant.fit && typeof variant.fit === "object" && variant.fit.verdict ? variant.fit : null;
  const guess = typeof variant.fit === "string" ? SIZE_GUESS[variant.fit] : undefined;
  const [expanded, setExpanded] = useState(false);
  const detailsId = useId();
  const check = useMutation({
    mutationFn: () => {
      const query = new URLSearchParams({ ref: variant.ref, use_case: useCase, engine: variant.engine });
      return api.get<{ success: boolean; error?: string; estimate: Estimate; estimates?: Estimate[] }>(`/hub/discover-estimate?${query}`).then(ok);
    },
    onSuccess: () => setExpanded(true),
  });
  const estimate = check.data?.estimate || known;
  const rows = check.data?.estimates;
  return (
    <>
      <tr className="border-t border-line align-top max-sm:grid max-sm:grid-cols-[minmax(0,1fr)_auto_auto] max-sm:items-center max-sm:gap-x-2">
        <td className="wrap-anywhere py-2 font-mono text-xs" title={variant.ref}>
          {variantLabel(variant)}
        </td>
        <td className="py-2">{variant.engine}</td>
        <td className="py-2">{bytes(variant.size_bytes)}</td>
        <td className="py-2 max-sm:col-span-2" aria-live="polite">
          <div className="flex flex-wrap items-center gap-1.5">
            {estimate ? (
              <>
                <FitBadge estimate={estimate} />
                <span className="text-xs text-muted">
                  {estimate.headline || `${gb(estimate.vram_mb)} VRAM + ${gb(estimate.ram_mb)} RAM`}
                </span>
              </>
            ) : guess && <FitBadge estimate={{ verdict: guess, headline: "From file size alone. Check fit includes the cache and buffers." }} />}
            {rows?.length ? (
              <Button size="sm" variant="ghost" aria-expanded={expanded} aria-controls={detailsId} onClick={() => setExpanded(!expanded)}>
                {expanded ? "Hide estimates" : "Show estimates"}
              </Button>
            ) : (!estimate || (!check.data && variant.engine === "llamacpp")) && (
              <Button size="sm" variant="ghost" busy={check.isPending} onClick={() => check.mutate()} title="Reads only the model file's header">
                <Gauge className="h-3.5 w-3.5" aria-hidden /> Check fit
              </Button>
            )}
          </div>
          {check.error && <span role="alert" className="text-xs text-bad">{check.error.message}</span>}
        </td>
        <td className="py-2 text-right">
          <Button size="sm" variant="primary" onClick={() => onGet(variant)}>
            Get &amp; run
          </Button>
        </td>
      </tr>
      {estimate && !!rows?.length && (
        <tr id={detailsId} className={expanded ? "max-sm:block" : "hidden"}>
          <td colSpan={5} className="pb-3 max-sm:block">
            <ContextEstimates selected={estimate} rows={rows} />
          </td>
        </tr>
      )}
    </>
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
    <Dialog open onOpenChange={(open) => !open && onClose()} wide title={<span className="wrap-anywhere">{model.name}</span>} description={model.description || `${model.source} · ${params(model.params_b, model.active_params_b, model.params_min_b)}`}>
      <div className="mb-3 flex flex-wrap gap-2">
        <Badge>{model.source}</Badge>
        {model.params_b ? <Badge>{params(model.params_b, model.active_params_b, model.params_min_b)}</Badge> : null}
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
        <GetAndRun variant={chosen} useCase={useCase} projector={detail.data?.projectors?.[0]} title={detail.data?.name} onClose={() => setChosen(null)} />
      ) : detail.isLoading ? (
        <Spinner label="Reading the model's files…" />
      ) : (
        <>
          <ErrorNote error={detail.error} />
          {variants.length === 0 ? (
            <Empty>No downloadable variants were found for this model.</Empty>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-sm max-sm:block" data-testid="variants">
                <caption className="sr-only">Variants</caption>
                <thead className="text-left text-xs text-muted max-sm:sr-only">
                  <tr>
                    <th className="py-1 font-medium">Quant</th>
                    <th className="font-medium">Engine</th>
                    <th className="font-medium">Size</th>
                    <th className="font-medium">On this machine</th>
                    <th />
                  </tr>
                </thead>
                <tbody className="max-sm:block">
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
    queryFn: () => api.get<Recommendations>(`/hub/recommend?use_case=${useCase}&prefer=${prefer}&limit=3`).then(ok),
    staleTime: 60 * 1000, // what fits changes with the programs that are open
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
        <Working label="Ranking models for this machine…" detail="Reads the Ollama library and the top candidates' model headers online. The first time takes up to half a minute; after that it is quick." />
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
                  {p.fits_now === false ? <Badge tone="warn">needs memory freed</Badge> : p.installed ? <Badge tone="good">on disk</Badge> : <Badge>{p.engine}</Badge>}
                </div>
                <p className="text-sm">{p.reason}</p>
                <p className="text-xs text-muted">
                  {p.latency_ms != null
                    ? `${p.get_and_run.quantize || p.variant.quant} · ${p.device === "cpu" ? `CPU, ${gb(p.estimate.ram_mb)} RAM` : `GPU, ${gb(p.estimate.vram_mb)} VRAM`} · about ${seconds(p.latency_ms)} per question`
                    : <>{p.variant.quant} · {gb(p.estimate.vram_mb)} VRAM + {gb(p.estimate.ram_mb)} RAM · {p.measured_tps ? `${tps(p.measured_tps)} ${p.measurement_source === "local" ? "measured here" : "reference"}` : p.predicted_tps ? `about ${tps(p.predicted_tps)}` : ""}</>}
                </p>
                <Button variant="primary" size="sm" className="mt-auto" onClick={() => setChosen(p)}>
                  Get &amp; run
                </Button>
              </div>
            ))}
          </div>
          {recs.data && recs.data.picks.length === 0 && <Empty>No model fits this machine for this use case.</Empty>}
          <BetterIfFreed better={recs.data?.better_if_freed} picks={recs.data?.picks || []} onOpen={setChosen} />
        </>
      )}
      {chosen && (
        <Dialog open onOpenChange={(open) => !open && setChosen(null)} title={chosen.model.name} description={chosen.reason}>
          <GetAndRun variant={chosen.variant} useCase={useCase} pick={chosen} onClose={() => setChosen(null)} />
        </Dialog>
      )}
    </div>
  );
}

export default function DiscoverPage() {
  const [query, setQuery] = useState("");
  const [submitted, setSubmitted] = useState<string | null>(null);
  const [source, setSource] = useState("");
  const [searchParams] = useSearchParams();
  // ?use=decision opens a use case (links from other pages); anything unknown falls back to coding.
  const initialUse = USE_CASES.some((u) => u.id === searchParams.get("use")) ? String(searchParams.get("use")) : "coding";
  const [useCase, setUseCase] = useState(initialUse);
  const [shelf, setShelf] = useState(initialUse);
  const [open, setOpen] = useState<CatalogCard | null>(null);
  const [showAll, setShowAll] = useState(false);
  const search = useQuery({
    queryKey: ["discover", submitted, source, useCase],
    enabled: submitted !== null,
    queryFn: () =>
      api
        .get<{ success: boolean; error?: string; results: CatalogCard[]; errors: Record<string, string> }>(
          // Decision models are a different kind of model: that use case filters the search to them. The others only
          // set what the estimate and Get & run are for.
          `/hub/discover?q=${encodeURIComponent(submitted || "")}&limit=30${source ? `&source=${source}` : ""}${useCase === "decision" ? "&use_case=decision" : ""}`,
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
        <Tabs label="Use case" value={shelf} onChange={setShelf} items={USE_CASES.map((u) => ({ id: u.id, label: u.label }))}>
          <Shelf key={shelf} useCase={shelf} />
        </Tabs>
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
                {card.params_b ? <Badge>{params(card.params_b, card.active_params_b, card.params_min_b)}</Badge> : null}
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
