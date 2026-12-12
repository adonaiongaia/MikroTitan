import { CheckCircle2, Pause, Play, X } from "lucide-react";

import { cn } from "../../lib/cn";
import { formatBytes, mtpSidecarPath } from "../../lib/format";
import type { DownloadProgress } from "../../types";
import { ProgressBar } from "../ui/ProgressBar";

interface DownloadsTrayProps {
  downloads: Record<string, DownloadProgress>;
  onCancel: (id: string) => void;
  onPause: (id: string) => void;
  onResume: (id: string) => void;
  onClearFinished: () => void;
  /** Open the Library Pair drawer for a compatible local base model. */
  onPairBase?: (basePath: string) => void;
  /** Build `<model>-mtp.jns` from a downloaded head and its main GGUF. */
  onConvertHead?: (head: string, main: string) => void;
  /** A model conversion is already running. */
  convertBusy?: boolean;
  /** Sidecars this session wrote, keyed by their full path. */
  builtHeads?: Record<string, true>;
}

const STATUS_STYLE: Record<string, string> = {
  preparing: "text-slate-400",
  downloading: "text-acid-300",
  paused: "text-amber-300",
  complete: "text-emerald-300",
  cancelled: "text-amber-300",
  error: "text-rose-300",
};

export function DownloadsTray({
  downloads,
  onCancel,
  onPause,
  onResume,
  onClearFinished,
  onPairBase,
  onConvertHead,
  convertBusy = false,
  builtHeads = {},
}: DownloadsTrayProps) {
  const items = Object.values(downloads);
  if (!items.length) return null;

  const active = items.filter((item) =>
    ["preparing", "downloading", "paused"].includes(item.status),
  ).length;
  const finished = items.length - active;

  return (
    <div className="fixed bottom-5 right-5 z-40 w-[380px] overflow-hidden rounded-2xl border border-white/10 bg-ink-900 shadow-panel animate-fade-in">
      <div className="flex items-center justify-between border-b border-white/5 px-4 py-3">
        <div>
          <p className="text-[11px] font-semibold text-slate-200">Downloads</p>
          <p className="text-[9px] text-slate-600">
            {active} active · {finished} finished
          </p>
        </div>
        {finished > 0 ? (
          <button
            type="button"
            onClick={onClearFinished}
            className="text-[10px] text-slate-500 transition hover:text-slate-300"
          >
            Clear finished
          </button>
        ) : null}
      </div>

      <div className="max-h-[340px] divide-y divide-white/5 overflow-y-auto">
        {items.map((download) => {
          const running = ["preparing", "downloading"].includes(
            download.status,
          );
          const paused = download.status === "paused";
          // The backend writes `<model>-mtp.jns` beside the main model,
          // whether the downloaded main is a `.jns` or a `.gguf`.
          const sidecar = download.mtp_main
            ? mtpSidecarPath(download.mtp_main)
            : null;
          const headBuilt = Boolean(sidecar && builtHeads[sidecar]);
          return (
            <div key={download.id} className="px-4 py-3">
              <div className="flex items-center justify-between gap-2">
                <p className="truncate text-[11px] font-medium text-slate-300">
                  {download.repo}
                </p>
                <span
                  className={cn(
                    "shrink-0 text-[9px] uppercase tracking-wider",
                    STATUS_STYLE[download.status] ?? "text-slate-500",
                  )}
                >
                  {download.status}
                </span>
              </div>
              <p className="mt-0.5 truncate text-[10px] text-slate-600">
                {download.message}
              </p>
              <div className="mt-2 flex items-center gap-2">
                <ProgressBar
                  value={download.percent}
                  tone={
                    download.status === "error"
                      ? "rose"
                      : paused
                        ? "sky"
                        : "acid"
                  }
                  className="flex-1"
                />
                <span className="w-14 shrink-0 text-right font-mono text-[9px] text-slate-500">
                  {download.downloaded > 0
                    ? formatBytes(download.downloaded)
                    : download.percent !== null
                      ? `${download.percent.toFixed(0)}%`
                      : "—"}
                </span>
                {download.status === "complete" && download.matching_base && onPairBase ? (
                  <button
                    type="button"
                    onClick={() => onPairBase(download.matching_base as string)}
                    title={download.matching_base}
                    className="shrink-0 rounded-md border border-acid-400/25 bg-acid-400/10 px-1.5 py-0.5 text-[9px] font-medium text-acid-200 transition hover:bg-acid-400/20"
                  >
                    Pair with Base Model
                  </button>
                ) : null}
                {running || paused ? (
                  <div className="flex shrink-0 items-center gap-0.5">
                    <button
                      type="button"
                      onClick={() =>
                        paused ? onResume(download.id) : onPause(download.id)
                      }
                      className={cn(
                        "rounded p-1 transition",
                        paused
                          ? "text-acid-300 hover:bg-acid-400/10"
                          : "text-slate-500 hover:bg-white/5 hover:text-slate-200",
                      )}
                      aria-label={paused ? "Resume download" : "Pause download"}
                      title={paused ? "Resume" : "Pause"}
                    >
                      {paused ? (
                        <Play className="h-3 w-3" />
                      ) : (
                        <Pause className="h-3 w-3" />
                      )}
                    </button>
                    <button
                      type="button"
                      onClick={() => onCancel(download.id)}
                      className="rounded p-1 text-slate-600 transition hover:text-rose-300"
                      aria-label="Cancel download"
                      title="Cancel"
                    >
                      <X className="h-3 w-3" />
                    </button>
                  </div>
                ) : null}
              </div>
              {download.status === "complete" &&
              download.mtp_head &&
              download.mtp_main ? (
                headBuilt ? (
                  <div className="mt-2 flex items-center gap-2 rounded-lg border border-emerald-400/20 bg-emerald-400/5 px-2 py-1.5">
                    <CheckCircle2 className="h-3 w-3 shrink-0 text-emerald-400" />
                    <span
                      className="truncate text-[9px] leading-4 text-emerald-200/80"
                      title={sidecar ?? undefined}
                    >
                      MTP sidecar built
                    </span>
                  </div>
                ) : onConvertHead ? (
                  <div className="mt-2 flex items-center justify-between gap-2 rounded-lg border border-violet-400/20 bg-violet-400/5 px-2 py-1.5">
                    <span
                      className="truncate text-[9px] leading-4 text-violet-200/70"
                      title={download.mtp_head}
                    >
                      Detached MTP head ready
                    </span>
                    <button
                      type="button"
                      disabled={convertBusy}
                      onClick={() =>
                        onConvertHead(
                          download.mtp_head as string,
                          download.mtp_main as string,
                        )
                      }
                      title={
                        convertBusy
                          ? "A conversion is already running"
                          : `Convert ${download.mtp_head} to a sidecar beside the .jns model`
                      }
                      className="shrink-0 rounded-md border border-violet-400/30 bg-violet-400/10 px-1.5 py-0.5 text-[9px] font-medium text-violet-200 transition hover:bg-violet-400/20 disabled:cursor-not-allowed disabled:opacity-40"
                    >
                      Convert MTP head
                    </button>
                  </div>
                ) : null
              ) : null}
            </div>
          );
        })}
      </div>
    </div>
  );
}
