import { useEffect, useState } from "react";
import { FileText, Loader2, RefreshCw, Search, X } from "lucide-react";

import { useKeyboardShortcuts } from "../../hooks/useKeyboardShortcuts";
import { api } from "../../lib/api";
import { cn } from "../../lib/cn";
import { errorMessage } from "../../lib/format";
import { shortcutLabel } from "../../lib/shortcuts";
import type { SymbolEntry } from "../../types";
import { Button } from "../ui/Button";

const KIND_OPTIONS: Array<{ value: string; label: string }> = [
  { value: "", label: "All kinds" },
  { value: "function", label: "Functions" },
  { value: "method", label: "Methods" },
  { value: "struct", label: "Structs" },
  { value: "class", label: "Classes" },
  { value: "enum", label: "Enums" },
  { value: "trait", label: "Traits" },
  { value: "interface", label: "Interfaces" },
  { value: "type_alias", label: "Type aliases" },
  { value: "constant", label: "Constants" },
  { value: "module", label: "Modules" },
];

const KIND_TINT: Record<string, string> = {
  function: "border-sky-400/25 bg-sky-400/10 text-sky-200/90",
  method: "border-cyan-400/25 bg-cyan-400/10 text-cyan-200/90",
  struct: "border-violet-400/25 bg-violet-400/10 text-violet-200/90",
  class: "border-violet-400/25 bg-violet-400/10 text-violet-200/90",
  enum: "border-amber-400/25 bg-amber-400/10 text-amber-200/90",
  trait: "border-emerald-400/25 bg-emerald-400/10 text-emerald-200/90",
  interface: "border-emerald-400/25 bg-emerald-400/10 text-emerald-200/90",
  type_alias: "border-teal-400/25 bg-teal-400/10 text-teal-200/90",
  constant: "border-rose-400/25 bg-rose-400/10 text-rose-200/90",
  module: "border-slate-400/25 bg-slate-400/10 text-slate-300/90",
};

function referenceFor(entry: SymbolEntry): string {
  return `@${entry.file_path}:${entry.start_line}-${entry.end_line}`;
}

/** The compact symbol pill that sits beside the Git badge in the composer. */
export function SymbolsBadge({
  count,
  indexing,
  onClick,
}: {
  count: number;
  indexing: boolean;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      title={`Open symbol search (${shortcutLabel("symbol-search")})`}
      aria-label={
        indexing
          ? "Indexing workspace symbols"
          : `Symbols · ${count} indexed`
      }
      className="inline-flex shrink-0 items-center gap-1 rounded-md border border-white/10 bg-white/[0.04] px-1.5 py-0.5 text-[9px] font-medium text-slate-400 transition hover:border-acid-400/40 hover:bg-acid-400/10 hover:text-acid-200"
    >
      {indexing ? (
        <Loader2 className="h-2.5 w-2.5 animate-spin text-acid-500/80" />
      ) : (
        <FileText className="h-2.5 w-2.5 text-acid-500/80" />
      )}
      <span>Symbols</span>
      <span className="text-slate-600">•</span>
      <span className="tabular-nums">{indexing ? "…" : count}</span>
    </button>
  );
}

interface SymbolsDrawerProps {
  open: boolean;
  onClose: () => void;
  workspaceRoot: string;
  /** Append an `@file:start-end` reference to the active chat draft. */
  onInsert: (entry: SymbolEntry) => void;
  /** Increments after a watcher or manual index refresh; reloads open tabs. */
  indexVersion?: number;
}

type Tab = "search" | "outline";

/**
 * Quick symbol search and file outline for the pinned workspace. Definitions
 * come from the local tree-sitter index; clicking a row previews its signature
 * and location, and Insert appends `@file:start-end` to the composer draft.
 */
export function SymbolsDrawer({
  open,
  onClose,
  workspaceRoot,
  onInsert,
  indexVersion = 0,
}: SymbolsDrawerProps) {
  const [tab, setTab] = useState<Tab>("search");
  const [query, setQuery] = useState("");
  const [kind, setKind] = useState("");
  const [results, setResults] = useState<SymbolEntry[]>([]);
  const [searching, setSearching] = useState(false);
  const [searchError, setSearchError] = useState<string | null>(null);
  const [selected, setSelected] = useState<SymbolEntry | null>(null);
  const [outlineFile, setOutlineFile] = useState("");
  const [outline, setOutline] = useState<SymbolEntry[]>([]);
  const [outlineLoading, setOutlineLoading] = useState(false);
  const [outlineError, setOutlineError] = useState<string | null>(null);
  const [refreshNonce, setRefreshNonce] = useState(0);
  const [reindexing, setReindexing] = useState(false);

  // Escape closes this drawer before the global fallback can stop a stream.
  useKeyboardShortcuts({ dismiss: onClose }, { priority: 70, enabled: open });

  // Reset selection and views when the pinned workspace changes.
  useEffect(() => {
    setSelected(null);
    setResults([]);
    setQuery("");
    setKind("");
    setOutlineFile("");
    setOutline([]);
    setTab("search");
    setSearchError(null);
    setOutlineError(null);
    setSearching(false);
    setOutlineLoading(false);
  }, [workspaceRoot]);

  // A new query or kind filter invalidates the previewed symbol so Insert can
  // never target a row that is no longer visible.
  useEffect(() => {
    setSelected(null);
  }, [query, kind]);

  useEffect(() => {
    if (!open || tab !== "search" || !workspaceRoot.trim()) return;
    let cancelled = false;
    setSearching(true);
    const timer = window.setTimeout(() => {
      api
        .symbolsSearch(workspaceRoot, query, kind || undefined, 80)
        .then((entries) => {
          if (cancelled) return;
          setResults(Array.isArray(entries) ? entries : []);
          setSearchError(null);
        })
        .catch((err) => {
          if (cancelled) return;
          setResults([]);
          setSearchError(errorMessage(err));
        })
        .finally(() => {
          if (!cancelled) setSearching(false);
        });
    }, 120);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [open, workspaceRoot, query, kind, tab, refreshNonce, indexVersion]);

  useEffect(() => {
    if (!selected || tab !== "search") return;
    const present = results.some(
      (entry) =>
        entry.file_path === selected.file_path &&
        entry.start_line === selected.start_line &&
        entry.name === selected.name,
    );
    if (!present) setSelected(null);
  }, [results, selected, tab]);

  useEffect(() => {
    if (!open || tab !== "outline" || !workspaceRoot.trim() || !outlineFile.trim()) {
      // Clear a previous file's outline as soon as the path is cleared.
      setOutline([]);
      setOutlineError(null);
      setOutlineLoading(false);
      return;
    }
    let cancelled = false;
    setOutlineLoading(true);
    api
      .symbolsFileOutline(workspaceRoot, outlineFile.trim())
      .then((entries) => {
        if (cancelled) return;
        setOutline(Array.isArray(entries) ? entries : []);
        setOutlineError(null);
      })
      .catch((err) => {
        if (cancelled) return;
        setOutline([]);
        setOutlineError(errorMessage(err));
      })
      .finally(() => {
        if (!cancelled) setOutlineLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [open, workspaceRoot, tab, outlineFile, refreshNonce, indexVersion]);

  const refreshIndex = async () => {
    if (!workspaceRoot.trim() || reindexing) return;
    setReindexing(true);
    try {
      await api.symbolsIndexWorkspace(workspaceRoot, false);
      setSearchError(null);
      setOutlineError(null);
      setRefreshNonce((value) => value + 1);
    } catch (err) {
      const message = errorMessage(err);
      setSearchError(message);
      setOutlineError(message);
    } finally {
      setReindexing(false);
    }
  };

  const showOutlineFor = (file: string) => {
    setOutlineFile(file);
    setTab("outline");
  };

  if (!open) return null;

  const displayed = tab === "search" ? results : outline;
  const loading = tab === "search" ? searching : outlineLoading;
  const error = tab === "search" ? searchError : outlineError;

  return (
    <div className="fixed inset-0 z-50 flex justify-end">
      <button
        type="button"
        aria-label="Close symbol search drawer"
        onClick={onClose}
        className="absolute inset-0 bg-ink-950/60 backdrop-blur-[2px]"
      />
      <aside className="relative flex h-full w-full max-w-[460px] flex-col border-l border-white/10 bg-ink-900 shadow-panel animate-fade-in">
        <header className="shrink-0 border-b border-white/5 px-4 py-3">
          <div className="flex items-center gap-2">
            <FileText className="h-3.5 w-3.5 text-acid-400/80" />
            <span className="text-[10px] font-semibold uppercase tracking-[0.16em] text-slate-300">
              Symbols
            </span>
            <span
              className="truncate text-[9px] text-slate-600"
              title={workspaceRoot}
            >
              {workspaceRoot}
            </span>
            <div className="ml-auto flex items-center gap-1">
              <button
                type="button"
                onClick={() => void refreshIndex()}
                disabled={reindexing || !workspaceRoot.trim()}
                title="Refresh the symbol index"
                aria-label="Refresh symbol index"
                className="rounded p-1 text-slate-500 transition hover:text-slate-200 disabled:opacity-40"
              >
                <RefreshCw
                  className={cn("h-3 w-3", reindexing && "animate-spin")}
                />
              </button>
              <button
                type="button"
                onClick={onClose}
                aria-label="Close symbol search drawer"
                className="rounded p-1 text-slate-500 transition hover:text-slate-200"
              >
                <X className="h-3 w-3" />
              </button>
            </div>
          </div>

          <div className="mt-2.5 flex items-center gap-1">
            <button
              type="button"
              onClick={() => setTab("search")}
              className={cn(
                "inline-flex items-center gap-1 rounded-md px-2 py-1 text-[9px] font-semibold uppercase tracking-[0.12em] transition",
                tab === "search"
                  ? "bg-acid-400/10 text-acid-200"
                  : "text-slate-500 hover:text-slate-300",
              )}
            >
              <Search className="h-3 w-3" />
              Search
            </button>
            <button
              type="button"
              onClick={() => {
                const file =
                  selected?.file_path ||
                  results[0]?.file_path ||
                  outlineFile ||
                  "";
                setOutlineFile(file);
                setTab("outline");
              }}
              className={cn(
                "inline-flex items-center gap-1 rounded-md px-2 py-1 text-[9px] font-semibold uppercase tracking-[0.12em] transition",
                tab === "outline"
                  ? "bg-acid-400/10 text-acid-200"
                  : "text-slate-500 hover:text-slate-300",
              )}
            >
              <FileText className="h-3 w-3" />
              Outline
            </button>
          </div>

          {tab === "search" ? (
            <div className="mt-2 flex items-center gap-1.5">
              <input
                autoFocus
                value={query}
                onChange={(event) => setQuery(event.target.value)}
                placeholder="Search symbols…"
                aria-label="Search workspace symbols"
                className="min-w-0 flex-1 rounded-md border border-white/10 bg-ink-950 px-2 py-1 font-mono text-[10px] text-slate-200 outline-none placeholder:text-slate-600 focus:border-acid-400/40"
              />
              <select
                value={kind}
                onChange={(event) => setKind(event.target.value)}
                aria-label="Symbol kind filter"
                className="shrink-0 rounded-md border border-white/10 bg-ink-850 px-1.5 py-1 text-[9px] text-slate-300 outline-none focus:border-acid-400/40"
              >
                {KIND_OPTIONS.map((option) => (
                  <option key={option.value} value={option.value}>
                    {option.label}
                  </option>
                ))}
              </select>
            </div>
          ) : (
            <form
              className="mt-2 flex items-center gap-1.5"
              onSubmit={(event) => {
                event.preventDefault();
                setRefreshNonce((value) => value + 1);
              }}
            >
              <input
                value={outlineFile}
                onChange={(event) => setOutlineFile(event.target.value)}
                placeholder="src/lib.rs"
                aria-label="File path for outline"
                className="min-w-0 flex-1 rounded-md border border-white/10 bg-ink-950 px-2 py-1 font-mono text-[10px] text-slate-200 outline-none placeholder:text-slate-600 focus:border-acid-400/40"
              />
              <Button type="submit" size="sm" variant="secondary">
                Outline
              </Button>
            </form>
          )}
        </header>

        <div className="min-h-0 flex-1 overflow-y-auto px-2 py-2">
          {!workspaceRoot.trim() ? (
            <p className="px-2 py-6 text-center text-[10px] leading-5 text-slate-600">
              Pin an agent workspace to index and search its symbols.
            </p>
          ) : loading && displayed.length === 0 ? (
            <div className="flex items-center justify-center gap-2 py-8 text-[10px] text-slate-500">
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
              {tab === "search" ? "Searching symbols…" : "Reading outline…"}
            </div>
          ) : error ? (
            <p className="px-2 py-6 text-center text-[10px] leading-5 text-rose-300/80">
              {error}
            </p>
          ) : displayed.length === 0 ? (
            <p className="px-2 py-6 text-center text-[10px] leading-5 text-slate-600">
              {tab === "search"
                ? query.trim()
                  ? `No symbols match “${query.trim()}”.`
                  : "No indexed symbols in this workspace yet."
                : outlineFile.trim()
                  ? `No indexed symbols in ${outlineFile.trim()}.`
                  : "Choose a workspace file to show its outline."}
            </p>
          ) : (
            <ul className="space-y-1">
              {displayed.map((entry, index) => {
                const active =
                  selected?.file_path === entry.file_path &&
                  selected?.start_line === entry.start_line &&
                  selected?.name === entry.name;
                return (
                  <li key={`${entry.file_path}:${entry.start_line}:${entry.name}:${index}`}>
                    <button
                      type="button"
                      onClick={() => setSelected(entry)}
                      onDoubleClick={() => onInsert(entry)}
                      title="Click to preview · Double-click to insert reference"
                      className={cn(
                        "w-full rounded-lg border px-2 py-1.5 text-left transition",
                        active
                          ? "border-acid-400/35 bg-acid-400/[0.07]"
                          : "border-white/5 bg-white/[0.02] hover:border-white/15 hover:bg-white/[0.04]",
                      )}
                    >
                      <div className="flex min-w-0 items-center gap-1.5">
                        <span
                          className={cn(
                            "shrink-0 rounded border px-1 py-px text-[8px] uppercase tracking-wider",
                            KIND_TINT[entry.kind] ??
                              "border-white/10 bg-white/5 text-slate-400",
                          )}
                        >
                          {entry.kind}
                        </span>
                        <span className="min-w-0 truncate font-mono text-[10.5px] text-slate-200">
                          {entry.qualified_name || entry.name}
                        </span>
                        <span className="ml-auto shrink-0 font-mono text-[8.5px] text-slate-600">
                          {entry.file_path}:{entry.start_line}-
                          {entry.end_line}
                        </span>
                      </div>
                      <div className="mt-0.5 truncate font-mono text-[9px] text-slate-500">
                        {entry.signature}
                      </div>
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </div>

        {selected ? (
          <div className="shrink-0 border-t border-white/5 bg-ink-950/40 px-4 py-3">
            <div className="flex min-w-0 items-center gap-1.5">
              <span
                className={cn(
                  "shrink-0 rounded border px-1 py-px text-[8px] uppercase tracking-wider",
                  KIND_TINT[selected.kind] ??
                    "border-white/10 bg-white/5 text-slate-400",
                )}
              >
                {selected.kind}
              </span>
              <span className="min-w-0 truncate font-mono text-[10.5px] text-slate-200">
                {selected.qualified_name}
              </span>
            </div>
            <p className="mt-1 break-all font-mono text-[9.5px] text-slate-400">
              {selected.file_path}:{selected.start_line}-{selected.end_line}
            </p>
            <p className="mt-1 break-words font-mono text-[9.5px] text-slate-500">
              {selected.signature}
            </p>
            {selected.doc_comment ? (
              <p className="mt-1 line-clamp-2 text-[9.5px] leading-4 text-slate-500">
                {selected.doc_comment}
              </p>
            ) : null}
            <div className="mt-2 flex items-center gap-1.5">
              <Button
                size="sm"
                variant="primary"
                onClick={() => onInsert(selected)}
                title={referenceFor(selected)}
              >
                Insert {referenceFor(selected)}
              </Button>
              <Button
                size="sm"
                variant="secondary"
                onClick={() => showOutlineFor(selected.file_path)}
              >
                Outline file
              </Button>
            </div>
          </div>
        ) : (
          <p className="shrink-0 border-t border-white/5 px-4 py-2.5 text-[9px] text-slate-600">
            Click a symbol to preview it, or double-click to insert{" "}
            <span className="font-mono text-slate-500">@file:start-end</span>{" "}
            into the draft.
          </p>
        )}
      </aside>
    </div>
  );
}
