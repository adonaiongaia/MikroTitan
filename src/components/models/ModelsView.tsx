import { useCallback, useEffect, useState } from "react";
import { AlertTriangle, Download, RefreshCw, Search, Sparkles } from "lucide-react";

import { useSettings } from "../../hooks/useSettings";
import { api } from "../../lib/api";
import { cn } from "../../lib/cn";
import { errorMessage } from "../../lib/format";
import type {
  CatalogEntry,
  CatalogView,
  DownloadProgress,
  DownloadRequest,
  HfFilterMode,
  HfLoraFile,
  HfMmprojFile,
  HfModel,
  HfMtpFile,
  HfQuant,
  HardwareProfile,
} from "../../types";
import { Button } from "../ui/Button";
import { DownloadDialog } from "./DownloadDialog";
import { ModelCard } from "./ModelCard";
import { ModelDetailsDrawer } from "./ModelDetailsDrawer";

interface ModelsViewProps {
  downloads: Record<string, DownloadProgress>;
  onStart: (request: DownloadRequest) => Promise<string>;
  onCancel: (id: string) => Promise<void>;
  onPause: (id: string) => Promise<void>;
  onResume: (id: string) => Promise<void>;
}

export function ModelsView({
  downloads,
  onStart,
  onCancel,
  onPause,
  onResume,
}: ModelsViewProps) {
  const { settings } = useSettings();
  const [query, setQuery] = useState("");
  const [ggufOnly, setGgufOnly] = useState(true);
  const [filterMode, setFilterMode] = useState<HfFilterMode>("all");
  const [results, setResults] = useState<HfModel[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [refreshKey, setRefreshKey] = useState(0);
  const [selected, setSelected] = useState<HfModel | null>(null);
  const [details, setDetails] = useState<HfModel | null>(null);
  const [hardware, setHardware] = useState<HardwareProfile | null>(null);
  const [catalog, setCatalog] = useState<CatalogView | null>(null);
  const [catalogLoading, setCatalogLoading] = useState(false);
  const [catalogError, setCatalogError] = useState<string | null>(null);

  // The janas-get catalog, so the current families are one click away even
  // when their repositories are not tagged `gguf`.
  useEffect(() => {
    let cancelled = false;
    api
      .janasCatalog()
      .then((view) => {
        if (!cancelled) setCatalog(view);
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    let cancelled = false;
    api
      .getHardwareProfile()
      .then((profile) => {
        if (!cancelled) setHardware(profile);
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);

    const timer = window.setTimeout(() => {
      api
        .searchModels({
          query,
          gguf_only: ggufOnly,
          limit: 24,
          filter_mode: filterMode,
        })
        .then((models) => {
          if (!cancelled) setResults(models);
        })
        .catch((err) => {
          if (!cancelled) {
            setError(errorMessage(err));
            setResults([]);
          }
        })
        .finally(() => {
          if (!cancelled) setLoading(false);
        });
      // Long enough that typing a model name is one Hub request, not one per
      // keystroke; the backend also caches search pages and repo trees.
    }, 700);

    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [query, ggufOnly, filterMode, refreshKey]);

  const activeDownload = useCallback(
    (repo: string) => {
      const matches = Object.values(downloads).filter(
        (download) => download.repo === repo,
      );
      return (
        matches.find((download) =>
          ["preparing", "downloading"].includes(download.status),
        ) ??
        matches.find((download) => download.status === "error") ??
        matches[matches.length - 1]
      );
    },
    [downloads],
  );

  const downloadQuant = useCallback(
    async (
      model: HfModel,
      quant: HfQuant,
      mmproj?: HfMmprojFile,
      mtp?: HfMtpFile,
      autoCompile = false,
      loras: HfLoraFile[] = [],
    ) => {
      const files = quant.files.map((file) => ({
        path: file.path,
        size: file.size,
      }));
      if (mmproj) files.push({ path: mmproj.path, size: mmproj.size });
      if (mtp) files.push({ path: mtp.path, size: mtp.size });
      for (const lora of loras) {
        files.push({ path: lora.path, size: lora.size });
      }
      return onStart({
        repo: model.id,
        files,
        auto_compile: autoCompile,
      });
    },
    [onStart],
  );

  // Pull a `janas-get` id directly, without waiting for the Hub search to
  // rank its pre-converted repository.
  const openCatalogEntry = useCallback(async (entry: CatalogEntry) => {
    setCatalogLoading(true);
    setCatalogError(null);
    try {
      const listing = await api.catalogQuants(entry.id);
      const repo = listing.repo;
      const [author, name] = repo.split("/");
      setSelected({
        id: repo,
        author: author ?? "prabanta-dev",
        name: name ?? entry.name,
        downloads: 0,
        likes: 0,
        pipeline_tag: "text-generation",
        tags: ["janas"],
        parameters: null,
        last_modified: null,
        quants: listing.quants,
        repo_kind: "base",
        base_model_hint: null,
        license: null,
        languages: [],
        datasets: [],
      });
    } catch (err) {
      setCatalogError(errorMessage(err));
    } finally {
      setCatalogLoading(false);
    }
  }, []);

  const catalogEntry =
    catalog?.entries.find(
      (entry) => entry.id.toLowerCase() === query.trim().toLowerCase(),
    ) ?? null;

  return (
    <div className="relative flex h-full min-h-0 flex-col">
      <div className="shrink-0 border-b border-white/5 px-6 py-5">
        <div className="flex flex-wrap items-center gap-2.5">
          <div className="relative min-w-[260px] flex-1">
            <Search className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-600" />
            <input
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder="Search Hugging Face for GGUF and .jns models…"
              className="field pl-10"
              autoComplete="off"
              spellCheck={false}
            />
          </div>

          <div
            role="group"
            aria-label="Repository type filter"
            className="inline-flex h-10 items-center gap-0.5 rounded-xl border border-white/10 bg-white/5 p-0.5"
          >
            {([
              ["all", "All GGUFs"],
              ["base", "Base Models"],
              ["lora", "LoRAs"],
            ] as const).map(([value, label]) => (
              <button
                key={value}
                type="button"
                onClick={() => setFilterMode(value)}
                aria-pressed={filterMode === value}
                className={cn(
                  "h-9 rounded-lg px-2.5 text-[10.5px] font-medium transition",
                  filterMode === value
                    ? "bg-acid-400/15 text-acid-200"
                    : "text-slate-500 hover:text-slate-200",
                )}
              >
                {label}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={() => setGgufOnly((value) => !value)}
            className={cn(
              "inline-flex h-10 items-center gap-2 rounded-xl border px-3 text-[11px] font-medium transition",
              ggufOnly
                ? "border-acid-400/30 bg-acid-400/10 text-acid-200"
                : "border-white/10 bg-white/5 text-slate-400 hover:text-slate-200",
            )}
            aria-pressed={ggufOnly}
          >
            <span
              className={cn(
                "h-1.5 w-1.5 rounded-full",
                ggufOnly ? "bg-acid-400" : "bg-slate-600",
              )}
            />
            GGUF / JNS
          </button>

          <Button
            variant="secondary"
            onClick={() => setRefreshKey((key) => key + 1)}
            icon={<RefreshCw className={cn("h-3.5 w-3.5", loading && "animate-spin")} />}
          >
            Refresh
          </Button>
        </div>

        <div className="mt-3 flex items-center justify-between text-[10px] text-slate-600">
          <span className="inline-flex items-center gap-1.5">
            <Sparkles className="h-3 w-3 text-acid-500/70" />
            Live Hugging Face Hub metadata, GGUF and pre-converted .jns builds
          </span>
          <span>
            {loading ? "Searching…" : `${results.length} models`}
          </span>
        </div>
      </div>

      {catalog && catalog.entries.length ? (
        <div className="flex shrink-0 flex-wrap items-center gap-1.5 border-b border-white/5 px-6 py-2.5">
          <span className="mr-1 text-[9px] uppercase tracking-wider text-slate-600">
            janas-get catalog
          </span>
          {catalog.entries.slice(0, 8).map((entry) => (
            <button
              key={entry.id}
              type="button"
              onClick={() => {
                setQuery(entry.id);
                // Pre-converted repositories are not tagged `gguf`.
                setGgufOnly(false);
              }}
              title={`${entry.name} · ${entry.quant} · ${
                entry.format === "jns" ? "pre-converted .jns" : "GGUF"
              }`}
              className="rounded-full border border-white/10 bg-white/[0.03] px-2 py-0.5 font-mono text-[9.5px] text-slate-400 transition hover:border-acid-400/30 hover:text-acid-200"
            >
              {entry.id}
            </button>
          ))}
          <span className="ml-auto text-[9px] text-slate-700">
            {catalog.cli_installed
              ? `janas-get detected · ${catalog.cli_count} ids`
              : "built-in list"}
          </span>
        </div>
      ) : null}

      <div className="min-h-0 flex-1 overflow-y-auto px-6 py-5">
        {catalogEntry ? (
          <div className="mb-4 flex flex-wrap items-center gap-3 rounded-xl border border-acid-400/20 bg-acid-400/5 px-4 py-3">
            <div className="min-w-0 flex-1">
              <p className="text-[11px] font-medium text-acid-200">
                {catalogEntry.name}{" "}
                <span className="ml-1 font-mono text-[9.5px] text-acid-300/70">
                  janas-get {catalogEntry.id}
                </span>
              </p>
              <p className="mt-0.5 text-[9.5px] leading-4 text-slate-500">
                {catalogEntry.format === "jns"
                  ? "Pre-converted .jns published"
                  : "Weights need a conversion"}{" "}
                · {catalogEntry.quant} · MTP{" "}
                {catalogEntry.mtp} · about{" "}
                {catalogEntry.ram_gb} GB of memory
              </p>
              <p className="mt-0.5 text-[9px] leading-4 text-slate-600">
                {catalogEntry.notes}
              </p>
            </div>
            <Button
              size="sm"
              variant="primary"
              busy={catalogLoading}
              onClick={() => void openCatalogEntry(catalogEntry)}
              icon={<Download className="h-3.5 w-3.5" />}
            >
              Pull {catalogEntry.id}
            </Button>
          </div>
        ) : null}
        {catalogError ? (
          <p className="mb-4 rounded-xl border border-amber-400/20 bg-amber-400/5 px-3 py-2 text-[10px] leading-4 text-amber-200">
            {catalogError}
          </p>
        ) : null}
        {error ? (
          <div className="mb-4 flex items-start gap-2 rounded-xl border border-rose-400/20 bg-rose-500/5 px-4 py-3 text-[11px] leading-5 text-rose-300">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
            <div>
              <p className="font-medium">Could not reach the Hub.</p>
              <p className="mt-0.5 text-rose-300/70">{error}</p>
            </div>
          </div>
        ) : null}

        {loading ? (
          <div className="grid gap-4 md:grid-cols-2 2xl:grid-cols-3">
            {Array.from({ length: 6 }).map((_, index) => (
              <div
                key={index}
                className="h-[232px] animate-pulse rounded-2xl border border-white/5 bg-ink-900/60"
              />
            ))}
          </div>
        ) : results.length ? (
          <div className="grid gap-4 md:grid-cols-2 2xl:grid-cols-3">
            {results.map((model) => (
              <ModelCard
                key={model.id}
                model={model}
                download={activeDownload(model.id)}
                onOpen={setSelected}
                onDetails={setDetails}
                onCancel={(id) => void onCancel(id)}
              />
            ))}
          </div>
        ) : (
          <div className="flex flex-col items-center py-20 text-center">
            <Search className="h-7 w-7 text-slate-700" />
            <p className="mt-3 text-sm font-medium text-slate-300">
              No models found
            </p>
            <p className="mt-1 max-w-sm text-[11px] leading-5 text-slate-600">
              Try a different search, or turn off “GGUF / JNS” to see the full
              Hub catalog. Repositories need a .gguf or pre-converted .jns file
              to download here.
            </p>
          </div>
        )}
      </div>

      {details ? (
        <ModelDetailsDrawer
          model={details}
          onClose={() => setDetails(null)}
          onDownload={(model) => {
            setDetails(null);
            setSelected(model);
          }}
        />
      ) : null}

      {selected ? (
        <DownloadDialog
          model={selected}
          modelsDir={settings?.models_dir ?? "models"}
          downloads={downloads}
          hardware={hardware}
          contextSize={settings?.llama_ctx_size ?? null}
          parallelSlots={settings?.parallel_slots ?? 1}
          onClose={() => setSelected(null)}
          onDownload={(quant, mmproj, mtp, autoCompile, loras) =>
            downloadQuant(selected, quant, mmproj, mtp, autoCompile, loras)
          }
          onPause={(id) => void onPause(id)}
          onResume={(id) => void onResume(id)}
          onCancel={(id) => void onCancel(id)}
        />
      ) : null}
    </div>
  );
}
