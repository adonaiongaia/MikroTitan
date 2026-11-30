import { useEffect, useMemo, useRef, useState } from "react";
import { listen } from "@tauri-apps/api/event";
import {
  AlertTriangle,
  CheckCircle2,
  FolderInput,
  HardDrive,
  Layers,
  Link2,
  RefreshCw,
  Search,
  X,
} from "lucide-react";

import { api, Events } from "../../lib/api";
import { cn } from "../../lib/cn";
import { errorMessage, formatBytes } from "../../lib/format";
import type {
  ImportProgress,
  ImportResult,
  ImportScan,
  ImportableModel,
} from "../../types";
import { Button } from "../ui/Button";
import { ProgressBar } from "../ui/ProgressBar";

interface ModelImportDialogProps {
  open: boolean;
  onClose: () => void;
  onImported: () => void | Promise<void>;
}

function sourceTone(source: string) {
  return source === "Ollama"
    ? "border-sky-400/20 bg-sky-400/5 text-sky-300"
    : "border-violet-400/20 bg-violet-400/5 text-violet-300";
}

export function ModelImportDialog({
  open,
  onClose,
  onImported,
}: ModelImportDialogProps) {
  const [scan, setScan] = useState<ImportScan | null>(null);
  const [selected, setSelected] = useState<string[]>([]);
  const [query, setQuery] = useState("");
  const [scanning, setScanning] = useState(false);
  const [importing, setImporting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [progress, setProgress] = useState<Record<string, ImportProgress>>({});
  const [result, setResult] = useState<ImportResult | null>(null);
  const closeRef = useRef(onClose);
  closeRef.current = onClose;
  const importingRef = useRef(importing);
  importingRef.current = importing;

  const load = async () => {
    setScanning(true);
    setError(null);
    setResult(null);
    setProgress({});
    setSelected([]);
    try {
      setScan(await api.scanImportableModels());
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setScanning(false);
    }
  };

  useEffect(() => {
    if (!open) return;
    void load();
    let disposed = false;
    let unlisten: (() => void) | undefined;
    void listen<ImportProgress>(Events.modelImportProgress, (event) => {
      if (!disposed) {
        setProgress((previous) => ({
          ...previous,
          [event.payload.id]: event.payload,
        }));
      }
    })
      .then((stop) => {
        if (disposed) stop();
        else unlisten = stop;
      })
      .catch(() => undefined);
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape" && !importingRef.current) closeRef.current();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => {
      disposed = true;
      unlisten?.();
      window.removeEventListener("keydown", onKeyDown);
    };
    // A running import must not tear down and re-establish the progress
    // listener, so the key handler reads the current flag through a ref.
  }, [open]);

  useEffect(() => {
    if (!open) {
      setScan(null);
      setSelected([]);
      setResult(null);
      setProgress({});
      setError(null);
      setQuery("");
    }
  }, [open]);

  const filtered = useMemo(() => {
    const needle = query.trim().toLowerCase();
    const candidates = scan?.candidates ?? [];
    if (!needle) return candidates;
    return candidates.filter((candidate) =>
      `${candidate.name} ${candidate.source} ${candidate.source_path}`
        .toLowerCase()
        .includes(needle),
    );
  }, [scan, query]);

  const selectable = filtered.filter((candidate) => !candidate.already_imported);
  const allSelected =
    selectable.length > 0 &&
    selectable.every((candidate) => selected.includes(candidate.id));

  const toggle = (id: string) => {
    setSelected((previous) =>
      previous.includes(id)
        ? previous.filter((value) => value !== id)
        : [...previous, id],
    );
  };

  const toggleAll = () => {
    if (allSelected) {
      const ids = new Set(selectable.map((candidate) => candidate.id));
      setSelected((previous) => previous.filter((id) => !ids.has(id)));
    } else {
      setSelected((previous) => [
        ...new Set([
          ...previous,
          ...selectable.map((candidate) => candidate.id),
        ]),
      ]);
    }
  };

  const selectedCandidates = (scan?.candidates ?? []).filter((candidate) =>
    selected.includes(candidate.id),
  );
  const selectedBytes = selectedCandidates.reduce(
    (sum, candidate) => sum + candidate.size_bytes,
    0,
  );
  const latestProgress =
    Object.values(progress).slice(-1)[0] ?? null;
  const activeProgress = selected
    .map((id) => progress[id])
    .filter((item): item is ImportProgress => Boolean(item));
  const overallPercent = activeProgress.length
    ? Math.min(
        100,
        activeProgress.reduce((sum, item) => sum + (item.percent ?? 0), 0) /
          activeProgress.length,
      )
    : 0;

  const importModels = async () => {
    if (!selected.length) return;
    setImporting(true);
    setError(null);
    setResult(null);
    try {
      const next = await api.importLocalModels(selected);
      setResult(next);
      if (next.imported.length) {
        const importedIds = new Set(next.imported.map((model) => model.id));
        setScan((previous) =>
          previous
            ? {
                ...previous,
                candidates: previous.candidates.map((candidate) =>
                  importedIds.has(candidate.id)
                    ? { ...candidate, already_imported: true }
                    : candidate,
                ),
              }
            : previous,
        );
        setSelected((previous) =>
          previous.filter((id) => !importedIds.has(id)),
        );
        await onImported();
      }
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setImporting(false);
    }
  };

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-ink-950/80 p-6 backdrop-blur-sm"
      role="dialog"
      aria-modal="true"
      aria-label="Import models from LM Studio or Ollama"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget && !importing) onClose();
      }}
    >
      <div className="panel flex max-h-[86vh] w-full max-w-3xl flex-col overflow-hidden bg-ink-900 shadow-panel animate-fade-in">
        <div className="flex items-start justify-between gap-4 border-b border-white/5 px-5 py-4">
          <div className="min-w-0">
            <p className="text-[10px] uppercase tracking-[0.14em] text-slate-500">
              Local model stores
            </p>
            <h2 className="mt-1 flex items-center gap-2 text-base font-semibold text-white">
              <FolderInput className="h-4 w-4 text-acid-300" />
              Import models
            </h2>
            <p className="mt-1 text-[10px] leading-4 text-slate-600">
              Finds GGUF files in LM Studio and Ollama, groups split shards and
              links them into your models folder. Existing files are never
              overwritten.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            disabled={importing}
            className="rounded-lg p-1 text-slate-500 transition hover:bg-white/5 hover:text-slate-200 disabled:opacity-40"
            aria-label="Close"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="min-h-0 flex-1 overflow-y-auto px-5 py-4">
          <div className="flex flex-wrap items-center gap-2">
            <div className="relative min-w-[220px] flex-1">
              <Search className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-600" />
              <input
                value={query}
                onChange={(event) => setQuery(event.target.value)}
                placeholder="Filter imported models…"
                className="field py-2 pl-9 text-[11px]"
                spellCheck={false}
              />
            </div>
            <Button
              size="sm"
              variant="secondary"
              busy={scanning}
              onClick={() => void load()}
              icon={<RefreshCw className="h-3.5 w-3.5" />}
            >
              Rescan
            </Button>
          </div>

          {error ? (
            <div className="mt-3 rounded-lg border border-rose-400/20 bg-rose-500/5 px-3 py-2 text-[10px] text-rose-300">
              {error}
            </div>
          ) : null}

          {scan?.warnings.length ? (
            <details className="mt-3 rounded-lg border border-amber-400/10 bg-amber-400/[0.02] px-3 py-2 text-[9px] leading-4 text-amber-200/70">
              <summary className="cursor-pointer select-none font-medium text-amber-200">
                {scan.warnings.length} scan warning
                {scan.warnings.length === 1 ? "" : "s"}
              </summary>
              <ul className="mt-1.5 space-y-1">
                {scan.warnings.map((warning, index) => (
                  <li key={`${index}-${warning}`}>{warning}</li>
                ))}
              </ul>
            </details>
          ) : null}

          {importing ? (
            <div className="mt-3 rounded-xl border border-acid-400/20 bg-acid-400/[0.03] px-3 py-2.5">
              <div className="flex items-center justify-between gap-2 text-[10px]">
                <span className="font-medium text-acid-200">
                  {latestProgress?.message ?? "Starting import…"}
                </span>
                <span className="font-mono text-[9px] text-acid-300/70">
                  {Math.round(overallPercent)}%
                </span>
              </div>
              <ProgressBar
                value={overallPercent}
                tone="acid"
                className="mt-2"
              />
              {latestProgress ? (
                <p className="mt-1.5 text-[9px] text-slate-600">
                  {latestProgress.file} ·{" "}
                  {formatBytes(latestProgress.current_bytes)} /{" "}
                  {formatBytes(latestProgress.total_bytes)}
                </p>
              ) : null}
            </div>
          ) : null}

          {result ? (
            <div
              className={cn(
                "mt-3 rounded-xl border px-3 py-2.5 text-[10px] leading-4",
                result.failed.length
                  ? "border-amber-400/20 bg-amber-400/5 text-amber-200/80"
                  : "border-emerald-400/20 bg-emerald-400/5 text-emerald-200/80",
              )}
            >
              <p className="flex items-center gap-1.5 font-medium">
                {result.failed.length ? (
                  <AlertTriangle className="h-3.5 w-3.5" />
                ) : (
                  <CheckCircle2 className="h-3.5 w-3.5" />
                )}
                {result.imported.length} imported
                {result.skipped.length
                  ? ` · ${result.skipped.length} already present`
                  : ""}
                {result.failed.length ? ` · ${result.failed.length} failed` : ""}
              </p>
              {result.imported.length ? (
                <ul className="mt-1 space-y-0.5 text-emerald-200/60">
                  {result.imported.map((model) => (
                    <li key={model.id} className="truncate">
                      {model.name} · {formatBytes(model.size_bytes)} ·{" "}
                      {model.method}
                    </li>
                  ))}
                </ul>
              ) : null}
              {result.failed.length ? (
                <ul className="mt-1 space-y-0.5 text-amber-200/60">
                  {result.failed.map((failure) => (
                    <li key={failure.id}>
                      {failure.name}: {failure.message}
                    </li>
                  ))}
                </ul>
              ) : null}
            </div>
          ) : null}

          {scanning && !scan ? (
            <div className="mt-4 space-y-2">
              {Array.from({ length: 4 }).map((_, index) => (
                <div
                  key={index}
                  className="h-14 animate-pulse rounded-xl border border-white/5 bg-ink-900/60"
                />
              ))}
            </div>
          ) : scan && scan.candidates.length ? (
            <>
              <div className="mt-3 flex items-center justify-between gap-2 text-[9px] text-slate-600">
                <span>
                  {scan.candidates.length} candidate
                  {scan.candidates.length === 1 ? "" : "s"} ·{" "}
                  {scan.sources.join(" + ") || "no sources"}
                </span>
                <button
                  type="button"
                  onClick={toggleAll}
                  className="rounded px-1.5 py-0.5 text-acid-300/80 transition hover:bg-white/5 hover:text-acid-200"
                >
                  {allSelected ? "Clear visible" : "Select all visible"}
                </button>
              </div>
              <div className="mt-1.5 divide-y divide-white/5 overflow-hidden rounded-xl border border-white/5">
                {filtered.map((candidate) => (
                  <CandidateRow
                    key={candidate.id}
                    candidate={candidate}
                    selected={selected.includes(candidate.id)}
                    progress={progress[candidate.id]}
                    onToggle={() => toggle(candidate.id)}
                  />
                ))}
              </div>
              {!filtered.length ? (
                <p className="mt-3 text-[10px] text-slate-600">
                  No candidates match this filter.
                </p>
              ) : null}
            </>
          ) : scan ? (
            <div className="mt-4 rounded-xl border border-white/5 bg-white/[0.02] px-4 py-5 text-center">
              <HardDrive className="mx-auto h-5 w-5 text-slate-600" />
              <p className="mt-2 text-[11px] text-slate-300">
                No importable models found.
              </p>
              <p className="mx-auto mt-1 max-w-md text-[9.5px] leading-4 text-slate-600">
                Looked in the usual LM Studio model folders and{" "}
                <code className="font-mono text-slate-500">
                  ~/.ollama/models
                </code>
                . Download a model in one of those apps, then rescan. You can
                also copy a GGUF into your models folder directly.
              </p>
            </div>
          ) : null}
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-white/5 px-5 py-3">
          <p className="text-[9px] text-slate-600">
            {selected.length
              ? `${selected.length} selected · ${formatBytes(selectedBytes)}`
              : "Choose the models to bring into this models folder."}
          </p>
          <div className="flex items-center gap-2">
            <Button
              size="sm"
              variant="ghost"
              onClick={onClose}
              disabled={importing}
            >
              Close
            </Button>
            <Button
              size="sm"
              variant="primary"
              busy={importing}
              disabled={!selected.length || scanning}
              onClick={() => void importModels()}
              icon={<Link2 className="h-3.5 w-3.5" />}
            >
              Import {selected.length || ""}
            </Button>
          </div>
        </div>
      </div>
    </div>
  );
}

function CandidateRow({
  candidate,
  selected,
  progress,
  onToggle,
}: {
  candidate: ImportableModel;
  selected: boolean;
  progress?: ImportProgress;
  onToggle: () => void;
}) {
  return (
    <label
      className={cn(
        "flex cursor-pointer items-start gap-3 px-3 py-2.5 transition hover:bg-white/[0.02]",
        candidate.already_imported && "cursor-default opacity-60",
      )}
    >
      <input
        type="checkbox"
        checked={selected}
        disabled={candidate.already_imported}
        onChange={onToggle}
        className="mt-0.5 h-3.5 w-3.5 accent-acid-400"
      />
      <div className="min-w-0 flex-1">
        <div className="flex flex-wrap items-center gap-1.5">
          <p className="truncate text-[11px] text-slate-200">{candidate.name}</p>
          <span
            className={cn(
              "rounded border px-1 py-0.5 text-[8px] uppercase tracking-wider",
              sourceTone(candidate.source),
            )}
          >
            {candidate.source}
          </span>
          {candidate.split ? (
            <span className="inline-flex items-center gap-0.5 rounded border border-white/10 bg-white/5 px-1 py-0.5 text-[8px] text-slate-400">
              <Layers className="h-2.5 w-2.5" /> {candidate.files} shards
            </span>
          ) : null}
          {candidate.has_projector ? (
            <span className="rounded border border-white/10 bg-white/5 px-1 py-0.5 text-[8px] text-slate-400">
              + projector
            </span>
          ) : null}
          {candidate.already_imported ? (
            <span className="text-[8px] uppercase tracking-wider text-emerald-300/70">
              already here
            </span>
          ) : null}
        </div>
        <p className="mt-0.5 truncate font-mono text-[8.5px] text-slate-700">
          {candidate.source_path}
        </p>
        {progress ? (
          <div className="mt-1.5 flex items-center gap-2">
            <ProgressBar
              value={progress.percent ?? 0}
              tone={progress.phase === "done" ? "acid" : "sky"}
              className="max-w-[220px] flex-1"
            />
            <span className="text-[8px] text-slate-600">
              {progress.phase === "done"
                ? "done"
                : `${Math.round(progress.percent ?? 0)}%`}
            </span>
          </div>
        ) : null}
      </div>
      <span className="shrink-0 pt-0.5 font-mono text-[9px] text-slate-500">
        {formatBytes(candidate.size_bytes)}
      </span>
    </label>
  );
}
