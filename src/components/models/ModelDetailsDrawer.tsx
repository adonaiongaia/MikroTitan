import { useEffect, useState } from "react";
import {
  AlertTriangle,
  Download,
  ExternalLink,
  FileText,
  RefreshCw,
  X,
} from "lucide-react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

import { useKeyboardShortcuts } from "../../hooks/useKeyboardShortcuts";
import { api } from "../../lib/api";
import { cn } from "../../lib/cn";
import {
  architectureFor,
  errorMessage,
  formatBytes,
  formatCount,
  formatParameters,
  formatRelativeDate,
  gradientFor,
  initials,
} from "../../lib/format";
import type { HfModel, HfModelCard } from "../../types";
import { Button } from "../ui/Button";

interface ModelDetailsDrawerProps {
  model: HfModel;
  onClose: () => void;
  onDownload: (model: HfModel) => void;
}

/**
 * The Hub's model card beside the facts the search already knows. The README
 * is fetched only for the model the user opens, and rendered without raw HTML.
 */
export function ModelDetailsDrawer({
  model,
  onClose,
  onDownload,
}: ModelDetailsDrawerProps) {
  const [card, setCard] = useState<HfModelCard | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    let cancelled = false;
    setCard(null);
    setLoading(true);
    setError(null);
    api
      .getModelCard(model.id)
      .then((next) => {
        if (!cancelled) setCard(next);
      })
      .catch((err) => {
        if (!cancelled) setError(errorMessage(err));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [model.id, attempt]);

  useKeyboardShortcuts(
    {
      dismiss: () => {
        onClose();
        return true;
      },
    },
    { priority: 90 },
  );

  const primary = model.quants[0];
  const repoUrl = `https://huggingface.co/${model.id}`;
  const canDownload = model.quants.length > 0 || model.repo_kind === "lora";
  const kindLabel =
    model.repo_kind === "lora"
      ? "LoRA adapter"
      : model.repo_kind === "mixed"
        ? "Base + LoRA"
        : "Base model";

  return (
    <div
      className="fixed inset-0 z-50 flex justify-end bg-ink-950/70 backdrop-blur-sm"
      role="dialog"
      aria-modal="true"
      aria-label={`Details for ${model.name}`}
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <aside className="flex h-full w-full max-w-2xl animate-fade-in flex-col border-l border-white/10 bg-ink-900 shadow-panel">
        <div className="flex shrink-0 items-start gap-3 border-b border-white/5 px-5 py-4">
          <div
            className={cn(
              "flex h-11 w-11 shrink-0 items-center justify-center rounded-xl border border-white/10 bg-gradient-to-br text-sm font-semibold text-white",
              gradientFor(model.id),
            )}
          >
            {initials(model.name)}
          </div>
          <div className="min-w-0 flex-1">
            <p className="truncate text-[10px] uppercase tracking-[0.12em] text-slate-500">
              {model.author}
            </p>
            <h2 className="mt-0.5 truncate text-base font-semibold text-white">
              {model.name}
            </h2>
            <div className="mt-2 flex flex-wrap gap-1.5">
              <span
                className={cn(
                  "rounded-md border px-1.5 py-0.5 text-[9px] font-medium",
                  model.repo_kind === "lora"
                    ? "border-violet-400/30 bg-violet-400/10 text-violet-200"
                    : model.repo_kind === "mixed"
                      ? "border-amber-400/25 bg-amber-400/10 text-amber-200"
                      : "border-white/10 bg-white/5 text-slate-400",
                )}
              >
                {kindLabel}
              </span>
              <span className="rounded-md border border-acid-400/20 bg-acid-400/10 px-1.5 py-0.5 font-mono text-[9px] font-medium text-acid-300">
                {primary?.format === "jns"
                  ? "JNS"
                  : (primary?.quant ?? (canDownload ? "GGUF" : "No files"))}
              </span>
              <span className="truncate rounded-md border border-white/10 bg-white/5 px-1.5 py-0.5 text-[9px] text-slate-400">
                {architectureFor(model)}
              </span>
              {model.parameters ? (
                <span className="rounded-md border border-white/10 bg-white/5 px-1.5 py-0.5 text-[9px] text-slate-400">
                  {formatParameters(model.parameters)}
                </span>
              ) : null}
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1 text-slate-500 transition hover:bg-white/5 hover:text-slate-200"
            aria-label="Close"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="min-h-0 flex-1 overflow-y-auto px-5 py-4">
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
            <Fact label="Downloads" value={formatCount(model.downloads)} />
            <Fact label="Likes" value={formatCount(model.likes)} />
            <Fact
              label="Updated"
              value={formatRelativeDate(model.last_modified)}
            />
            {primary ? (
              <Fact
                label="Best build"
                value={`${primary.format === "jns" ? "JNS" : primary.quant} · ${formatBytes(primary.size_bytes)}`}
              />
            ) : null}
            <Fact label="Licence" value={model.license ?? "Not stated"} />
            <Fact
              label="Languages"
              value={
                model.languages.length
                  ? model.languages.slice(0, 6).join(", ")
                  : "Not stated"
              }
            />
            {model.base_model_hint ? (
              <Fact label="Base model" value={model.base_model_hint} />
            ) : null}
            {model.datasets.length ? (
              <Fact
                label="Datasets"
                value={model.datasets.slice(0, 4).join(", ")}
              />
            ) : null}
          </div>

          {model.tags.length ? (
            <div className="mt-4 flex flex-wrap gap-1.5">
              {model.tags.slice(0, 20).map((tag) => (
                <span
                  key={tag}
                  className="max-w-full truncate rounded-md border border-white/5 bg-white/[0.03] px-1.5 py-0.5 font-mono text-[9px] text-slate-500"
                  title={tag}
                >
                  {tag}
                </span>
              ))}
              {model.tags.length > 20 ? (
                <span className="px-1.5 py-0.5 text-[9px] text-slate-600">
                  +{model.tags.length - 20} more
                </span>
              ) : null}
            </div>
          ) : null}

          <section className="mt-5">
            <h3 className="flex items-center gap-1.5 text-[10px] uppercase tracking-[0.12em] text-slate-500">
              <FileText className="h-3 w-3" />
              Model card
            </h3>

            {loading ? (
              <div className="mt-3 space-y-2 animate-pulse">
                <div className="h-3 w-11/12 rounded bg-white/5" />
                <div className="h-3 w-full rounded bg-white/5" />
                <div className="h-3 w-4/5 rounded bg-white/5" />
                <div className="h-3 w-2/3 rounded bg-white/5" />
              </div>
            ) : error ? (
              <div className="mt-3 rounded-xl border border-rose-400/20 bg-rose-500/5 px-3 py-3 text-[11px] leading-5 text-rose-300">
                <p className="flex items-center gap-1.5 font-medium">
                  <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                  Could not load the model card.
                </p>
                <p className="mt-1 text-rose-300/70">{error}</p>
                <button
                  type="button"
                  onClick={() => setAttempt((value) => value + 1)}
                  className="mt-2 inline-flex items-center gap-1 text-[10px] text-rose-200 transition hover:text-white"
                >
                  <RefreshCw className="h-3 w-3" />
                  Retry
                </button>
              </div>
            ) : card?.readme ? (
              <>
                <div className="md mt-2">
                  <ReactMarkdown
                    remarkPlugins={[remarkGfm]}
                    // Raw HTML is not enabled. Only http(s), anchors and
                    // relative Hub paths survive; relative paths point back to
                    // this repository.
                    urlTransform={safeCardUrl}
                    components={{
                      a: ({ href, children }) => {
                        const target = modelCardLink(href, model.id);
                        if (!target) return <span>{children}</span>;
                        return (
                          <a
                            href={target}
                            onClick={(event) => {
                              event.preventDefault();
                              void api
                                .openExternal(target)
                                .catch(() => undefined);
                            }}
                            rel="noreferrer noopener"
                          >
                            {children}
                          </a>
                        );
                      },
                      img: ({ src, alt }) => {
                        const target = modelCardImage(src, model.id);
                        if (!target) return null;
                        return (
                          <CardImage
                            repo={model.id}
                            src={target}
                            alt={alt ?? ""}
                          />
                        );
                      },
                    }}
                  >
                    {card.readme}
                  </ReactMarkdown>
                </div>
                {card.truncated ? (
                  <p className="mt-2 text-[10px] leading-4 text-slate-500">
                    This card is cut here. Open the full card on Hugging Face.
                  </p>
                ) : null}
              </>
            ) : (
              <p className="mt-2 text-[11px] leading-5 text-slate-500">
                This repository has no README description. The facts above and
                the file list still apply.
              </p>
            )}
          </section>
        </div>

        <div className="flex shrink-0 items-center justify-between gap-3 border-t border-white/5 bg-ink-850/60 px-5 py-3.5">
          <Button
            size="sm"
            variant="secondary"
            onClick={() =>
              void api.openExternal(repoUrl).catch(() => undefined)
            }
            icon={<ExternalLink className="h-3 w-3" />}
          >
            Open on Hugging Face
          </Button>
          <Button
            size="sm"
            variant="primary"
            disabled={!canDownload}
            onClick={() => onDownload(model)}
            icon={<Download className="h-3.5 w-3.5" />}
          >
            Download
          </Button>
        </div>
      </aside>
    </div>
  );
}

function Fact({ label, value }: { label: string; value: string }) {
  return (
    <div className="min-w-0 rounded-lg border border-white/5 bg-ink-950/50 px-2.5 py-1.5">
      <p className="text-[8px] uppercase tracking-wider text-slate-600">
        {label}
      </p>
      <p
        className="mt-0.5 truncate font-mono text-[10.5px] text-slate-300"
        title={value}
      >
        {value}
      </p>
    </div>
  );
}

/**
 * The webview's image policy blocks remote pictures, so each card image is
 * fetched by the backend and shown from the returned `data:` URL. A broken
 * badge leaves a short placeholder instead of a broken-image icon.
 */
function CardImage({
  repo,
  src,
  alt,
}: {
  repo: string;
  src: string;
  alt: string;
}) {
  const [dataUrl, setDataUrl] = useState<string | null>(
    () => cardImageCache.get(src) ?? null,
  );
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    const cached = cardImageCache.get(src);
    if (cached) {
      setDataUrl(cached);
      setFailed(false);
      return;
    }
    let cancelled = false;
    setDataUrl(null);
    setFailed(false);
    loadCardImage(repo, src)
      .then((next) => {
        if (!cancelled) setDataUrl(next);
      })
      .catch(() => {
        if (!cancelled) setFailed(true);
      });
    return () => {
      cancelled = true;
    };
  }, [repo, src]);

  if (failed) return null;
  if (!dataUrl) {
    return (
      <span
        aria-hidden
        className="mr-1 inline-block h-3.5 w-16 animate-pulse rounded bg-white/5 align-middle"
      />
    );
  }
  return (
    <img
      src={dataUrl}
      alt={alt}
      className="my-2 max-w-full rounded-lg border border-white/10"
    />
  );
}

/** A short-lived cache, so a re-render does not repeat an IPC round trip. */
const cardImageCache = new Map<string, string>();
const cardImageRequests = new Map<string, Promise<string>>();

function loadCardImage(repo: string, src: string): Promise<string> {
  const cached = cardImageCache.get(src);
  if (cached) return Promise.resolve(cached);
  const pending = cardImageRequests.get(src);
  if (pending) return pending;
  const request = api
    .getModelCardImage(repo, src)
    .then((dataUrl) => {
      if (cardImageCache.size >= 12) cardImageCache.clear();
      cardImageCache.set(src, dataUrl);
      return dataUrl;
    })
    .finally(() => {
      cardImageRequests.delete(src);
    });
  cardImageRequests.set(src, request);
  return request;
}

/** Allow Hub-relative paths and http(s); blank every other scheme. */
function safeCardUrl(url: string): string {
  const trimmed = url.trim();
  if (/^(?:https?:|#)/i.test(trimmed)) return trimmed;
  if (/^[a-z][a-z0-9+.-]*:/i.test(trimmed)) return "";
  return trimmed;
}

function modelCardLink(href: string | undefined, repo: string): string | null {
  const trimmed = href?.trim();
  if (!trimmed) return null;
  if (/^https?:\/\//i.test(trimmed)) return trimmed;
  if (trimmed.startsWith("#")) return `https://huggingface.co/${repo}${trimmed}`;
  if (/^[a-z][a-z0-9+.-]*:/i.test(trimmed)) return null;
  const path = trimmed.replace(/^\.?\//, "");
  return `https://huggingface.co/${repo}/blob/main/${path}`;
}

function modelCardImage(src: string | undefined, repo: string): string | null {
  const trimmed = src?.trim();
  if (!trimmed) return null;
  if (/^https?:\/\//i.test(trimmed)) return trimmed;
  if (/^[a-z][a-z0-9+.-]*:/i.test(trimmed)) return null;
  const path = trimmed.replace(/^\.?\//, "");
  return `https://huggingface.co/${repo}/resolve/main/${path}`;
}
