import { useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  Download,
  Eye,
  FolderTree,
  HardDrive,
  Layers,
  Pause,
  Play,
  Sparkles,
  X,
} from "lucide-react";

import { api } from "../../lib/api";
import { cn } from "../../lib/cn";
import { errorMessage, formatBytes } from "../../lib/format";
import type {
  DownloadProgress,
  HfDraftHint,
  HfLoraFile,
  HfMmprojFile,
  HfModel,
  HfMtpFile,
  HfQuant,
  HfRepoKind,
  HardwareProfile,
  ModelFitEstimate,
} from "../../types";
import { Button } from "../ui/Button";
import { ProgressBar } from "../ui/ProgressBar";
import { FitBadge, fitBadgeCopy } from "./FitBadge";

export type CompanionFormat = "gguf" | "jns";

/** Infer a companion's format from its format field or file extension. */
export function companionFileFormat(
  path: string,
  format?: string | null,
): CompanionFormat {
  if (format === "jns" || (!format && path.toLowerCase().endsWith(".jns"))) {
    return "jns";
  }
  return "gguf";
}

/** Keep only companion files that match the selected main model format. */
export function filterCompanionsByMainFormat<
  T extends { path: string; format?: string | null },
>(items: T[], format: CompanionFormat): T[] {
  return items.filter((item) => companionFileFormat(item.path, item.format) === format);
}

/** Prefer the backend's per-format recommendation, else the first match. */
export function pickRecommendedCompanion<
  T extends { recommended?: boolean },
>(items: T[]): T | null {
  return items.find((item) => item.recommended) ?? items[0] ?? null;
}

interface DownloadDialogProps {
  model: HfModel;
  modelsDir: string;
  downloads: Record<string, DownloadProgress>;
  /** This machine's RAM/VRAM, fetched by the explorer on mount. */
  hardware: HardwareProfile | null;
  /** The llama.cpp context to estimate the KV cache at, when configured. */
  contextSize: number | null;
  /** Concurrent batching slots (--parallel); the KV cache scales with it. */
  parallelSlots?: number | null;
  onClose: () => void;
  onDownload: (
    quant: HfQuant,
    mmproj?: HfMmprojFile,
    mtp?: HfMtpFile,
    autoCompile?: boolean,
    loras?: HfLoraFile[],
  ) => Promise<string>;
  onPause: (id: string) => void;
  onResume: (id: string) => void;
  onCancel: (id: string) => void;
}

export function DownloadDialog({
  model,
  modelsDir,
  downloads,
  hardware,
  contextSize,
  parallelSlots,
  onClose,
  onDownload,
  onPause,
  onResume,
  onCancel,
}: DownloadDialogProps) {
  const [quants, setQuants] = useState<HfQuant[]>(model.quants);
  const [selected, setSelected] = useState<string>(
    model.quants[0]?.quant ?? "",
  );
  const [projectors, setProjectors] = useState<HfMmprojFile[]>([]);
  const [selectedMmproj, setSelectedMmproj] = useState<string | null>(null);
  const [includeMmproj, setIncludeMmproj] = useState(false);
  const [mtpHeads, setMtpHeads] = useState<HfMtpFile[]>([]);
  const [selectedMtp, setSelectedMtp] = useState<string | null>(null);
  const [includeMtp, setIncludeMtp] = useState(false);
  const [draftHint, setDraftHint] = useState<HfDraftHint | null>(null);
  const [loading, setLoading] = useState(model.quants.length === 0);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [downloadId, setDownloadId] = useState<string | null>(null);
  const [freeBytes, setFreeBytes] = useState<number | null>(null);
  const [fits, setFits] = useState<Record<string, ModelFitEstimate>>({});
  const [autoCompile, setAutoCompile] = useState(false);
  const [repoKind, setRepoKind] = useState<HfRepoKind>(
    model.repo_kind ?? "base",
  );
  const [loras, setLoras] = useState<HfLoraFile[]>([]);
  const [selectedLoras, setSelectedLoras] = useState<string[]>([]);
  const [baseHint, setBaseHint] = useState<string | null>(
    model.base_model_hint ?? null,
  );
  const [localBases, setLocalBases] = useState<string[]>([]);

  useEffect(() => {
    let cancelled = false;
    api
      .libraryDisk()
      .then((disk) => {
        if (!cancelled) setFreeBytes(disk.free_bytes);
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    api
      .inspectRepoBundles(model.id)
      .then((bundles) => {
        if (cancelled) return;
        setQuants(bundles.quants);
        if (!bundles.quants.some((quant) => quant.quant === selected)) {
          setSelected(bundles.quants[0]?.quant ?? "");
        }
        setProjectors(bundles.available_mmproj);
        setDraftHint(bundles.draft_hint);
        const recommended =
          bundles.recommended_mmproj ?? bundles.available_mmproj[0]?.path ?? null;
        setSelectedMmproj(recommended);
        setIncludeMmproj(Boolean(recommended));
        const recommendedMtp =
          bundles.recommended_mtp ?? bundles.available_mtp[0]?.path ?? null;
        setMtpHeads(bundles.available_mtp);
        setSelectedMtp(recommendedMtp);
        setIncludeMtp(Boolean(recommendedMtp));
        setRepoKind(bundles.repo_kind);
        setLoras(bundles.available_loras);
        // A pure adapter repository preselects one build; the list stays
        // multi-select so an f16 and a q8_0 copy can be fetched together. In
        // a mixed repository the adapters are optional and start unchecked.
        setSelectedLoras(
          bundles.repo_kind === "lora" && bundles.available_loras.length
            ? [
                (bundles.available_loras.find((lora) => lora.recommended) ??
                  bundles.available_loras[0]).path,
              ]
            : [],
        );
        setBaseHint(bundles.base_model_hint);
        setLocalBases(bundles.matching_local_bases);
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
    // Only the repository identity should trigger a refetch.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [model.id]);

  // Every quantization row gets a hardware verdict. The Hub metadata has no
  // GGUF header, so the backend infers a block count from `parameters`.
  useEffect(() => {
    if (!quants.length) {
      setFits({});
      return;
    }
    let cancelled = false;
    void Promise.all(
      quants.map(async (quant) => {
        try {
          const estimate = await api.estimateQuantFit(
            quant.size_bytes,
            null,
            contextSize,
            model.parameters,
            parallelSlots,
          );
          return [quant.quant, estimate] as const;
        } catch {
          return null;
        }
      }),
    ).then((entries) => {
      if (cancelled) return;
      setFits(
        Object.fromEntries(
          entries.filter(
            (entry): entry is readonly [string, ModelFitEstimate] =>
              entry !== null,
          ),
        ),
      );
    });
    return () => {
      cancelled = true;
    };
  }, [quants, model.parameters, contextSize, parallelSlots]);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape" && !starting) onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [onClose, starting]);

  const active = useMemo(
    () => quants.find((quant) => quant.quant === selected) ?? quants[0],
    [quants, selected],
  );
  const activeFormat: CompanionFormat =
    active?.format === "jns" ? "jns" : "gguf";
  const formatProjectors = useMemo(
    () => filterCompanionsByMainFormat(projectors, activeFormat),
    [projectors, activeFormat],
  );
  const formatMtpHeads = useMemo(
    () => filterCompanionsByMainFormat(mtpHeads, activeFormat),
    [mtpHeads, activeFormat],
  );
  // Keep the companion selection inside the selected main format. A Janas
  // build only sees .vision.jns and .jns heads; a GGUF build only sees GGUF.
  useEffect(() => {
    const pick = pickRecommendedCompanion(formatProjectors);
    if (pick) {
      setSelectedMmproj(pick.path);
      setIncludeMmproj(true);
    } else {
      setSelectedMmproj(null);
      setIncludeMmproj(false);
    }
  }, [formatProjectors]);
  useEffect(() => {
    const pick = pickRecommendedCompanion(formatMtpHeads);
    if (pick) {
      setSelectedMtp(pick.path);
      setIncludeMtp(true);
    } else {
      setSelectedMtp(null);
      setIncludeMtp(false);
    }
  }, [formatMtpHeads]);
  const mmproj = useMemo(
    () => formatProjectors.find((projector) => projector.path === selectedMmproj),
    [formatProjectors, selectedMmproj],
  );
  const mtp = useMemo(
    () => formatMtpHeads.find((head) => head.path === selectedMtp),
    [formatMtpHeads, selectedMtp],
  );
  const chosenMmproj = includeMmproj ? mmproj : undefined;
  const chosenMtp = includeMtp ? mtp : undefined;
  const chosenLoras = loras.filter((lora) =>
    selectedLoras.includes(lora.path),
  );
  const loraBytes = chosenLoras.reduce((sum, lora) => sum + lora.size, 0);
  const combinedBytes =
    (active?.size_bytes ?? 0) +
    (chosenMmproj?.size ?? 0) +
    (chosenMtp?.size ?? 0) +
    loraBytes;
  // A LoRA repository has no runnable base, so a hardware fit verdict would
  // be misleading: the badge says what the files need instead.
  const loraOnly = repoKind === "lora";
  const activeFit = active && !loraOnly ? fits[active.quant] ?? null : null;
  const toggleLora = (path: string) =>
    setSelectedLoras((current) =>
      current.includes(path)
        ? current.filter((entry) => entry !== path)
        : [...current, path],
    );
  // Both streaming tiers above the RAM budget need a .jns before anything can
  // stream; the slow one is the same situation with a drive warning attached.
  const exceedsRam =
    activeFit?.tier === "requires_ssd_streaming" ||
    activeFit?.tier === "tight_or_slow";

  const job = downloadId ? downloads[downloadId] : undefined;
  const running = job ? ["preparing", "downloading"].includes(job.status) : false;
  const paused = job?.status === "paused";
  const finished = job?.status === "complete";

  const destination = `${modelsDir.replace(/\/+$/, "")}/${model.id}`;
  const hasSelection = active != null || chosenLoras.length > 0;
  const insufficient =
    hasSelection && freeBytes != null && combinedBytes > freeBytes;

  const start = async () => {
    if (!hasSelection) return;
    setStarting(true);
    setError(null);
    try {
      const id = await onDownload(
        active ?? { quant: "LoRA", files: [], size_bytes: 0, format: "gguf" },
        chosenMmproj,
        chosenMtp,
        Boolean(active) && autoCompile && exceedsRam && active?.format !== "jns",
        chosenLoras,
      );
      setDownloadId(id);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setStarting(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-ink-950/80 p-6 backdrop-blur-sm"
      role="dialog"
      aria-modal="true"
      aria-label={`Download ${model.name}`}
      onMouseDown={(event) => {
        if (event.target === event.currentTarget && !starting) onClose();
      }}
    >
      <div className="panel w-full max-w-xl overflow-hidden bg-ink-900 shadow-panel animate-fade-in">
        <div className="flex items-start justify-between gap-4 border-b border-white/5 px-5 py-4">
          <div className="min-w-0">
            <p className="text-[10px] uppercase tracking-[0.14em] text-slate-500">
              {model.author}
            </p>
            <h2 className="mt-1 truncate text-base font-semibold text-white">
              {model.name}
            </h2>
            {loraOnly ? (
              <span className="mt-1.5 inline-flex items-center gap-1 rounded border border-violet-400/30 bg-violet-400/10 px-1.5 py-0.5 text-[9px] font-medium text-violet-200">
                <Layers className="h-2.5 w-2.5" /> LoRA adapter · needs a base model
              </span>
            ) : repoKind === "mixed" ? (
              <span className="mt-1.5 inline-flex items-center gap-1 rounded border border-amber-400/25 bg-amber-400/10 px-1.5 py-0.5 text-[9px] font-medium text-amber-200">
                Base + LoRA repository
              </span>
            ) : null}
            {baseHint ? (
              <p className="mt-1 truncate text-[9.5px] text-slate-500" title={baseHint}>
                Base: <span className="text-slate-400">{baseHint}</span>
              </p>
            ) : null}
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

        <div className="max-h-[70vh] space-y-4 overflow-y-auto px-5 py-4">
          {job ? (
            <div className="rounded-xl border border-white/10 bg-ink-950/60 p-3.5">
              <div className="flex items-center justify-between gap-2">
                <p className="truncate text-[11px] font-medium text-slate-200">
                  {job.repo}
                </p>
                <span
                  className={cn(
                    "text-[9px] uppercase tracking-wider",
                    paused
                      ? "text-amber-300"
                      : finished
                        ? "text-emerald-300"
                        : job.status === "error"
                          ? "text-rose-300"
                          : "text-acid-300",
                  )}
                >
                  {job.status}
                </span>
              </div>
              <p className="mt-0.5 truncate text-[10px] text-slate-600">
                {job.message}
              </p>
              <div className="mt-2 flex items-center gap-2">
                <ProgressBar
                  value={job.percent}
                  tone={
                    job.status === "error"
                      ? "rose"
                      : paused
                        ? "sky"
                        : "acid"
                  }
                  className="flex-1"
                />
                <span className="w-20 text-right font-mono text-[9px] text-slate-500">
                  {formatBytes(job.downloaded)} / {formatBytes(job.total)}
                </span>
              </div>
              <div className="mt-2.5 flex items-center gap-2">
                {running || paused ? (
                  <>
                    <Button
                      size="sm"
                      variant={paused ? "primary" : "secondary"}
                      onClick={() =>
                        paused ? onResume(job.id) : onPause(job.id)
                      }
                      icon={
                        paused ? (
                          <Play className="h-3 w-3" />
                        ) : (
                          <Pause className="h-3 w-3" />
                        )
                      }
                    >
                      {paused ? "Resume" : "Pause"}
                    </Button>
                    <Button
                      size="sm"
                      variant="ghost"
                      onClick={() => onCancel(job.id)}
                    >
                      Cancel
                    </Button>
                  </>
                ) : null}
                {finished ? (
                  <div className="space-y-1">
                    <p className="text-[10px] leading-4 text-emerald-300/80">
                      {job?.message || "Download complete."}
                    </p>
                    {job?.vision_projector ? (
                      <p className="text-[10px] leading-4 text-sky-200/70">
                        The Janas projector is ready. Use “Pair projector” in
                        the downloads tray to copy it beside its .jns model.
                      </p>
                    ) : null}
                    {job?.mtp_head ? (
                      <p className="text-[10px] leading-4 text-violet-200/70">
                        {job.mtp_head.toLowerCase().endsWith(".jns")
                          ? "The native .jns MTP head is ready. Use “Pair MTP” in the downloads tray."
                          : "The detached MTP head is ready. Use “Convert MTP head” in the downloads tray to build the sidecar."}
                      </p>
                    ) : null}
                  </div>
                ) : null}
                {job.status === "error" ? (
                  <p className="text-[10px] leading-4 text-rose-300/80">
                    {job.message}
                  </p>
                ) : null}
              </div>
            </div>
          ) : null}

          {!job ? (
            <>
              <div className="flex items-center justify-between">
                <span className="label">
                  {loraOnly ? "Adapter build" : "Quantization"}
                </span>
                {loading ? (
                  <span className="text-[10px] text-slate-500">
                    inspecting the repository tree…
                  </span>
                ) : (
                  <span className="text-[10px] text-slate-500">
                    {loraOnly
                      ? `${loras.length} adapter build${loras.length === 1 ? "" : "s"}`
                      : `${quants.length} main build${quants.length === 1 ? "" : "s"}`}
                  </span>
                )}
              </div>

              {error ? (
                <div className="flex items-start gap-2 rounded-xl border border-amber-400/20 bg-amber-400/5 px-3 py-2 text-[10px] leading-4 text-amber-200">
                  <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                  <span>{error}</span>
                </div>
              ) : null}

              {loraOnly && loras.length ? (
                <LoraChecklist
                  loras={loras}
                  selected={selectedLoras}
                  onToggle={toggleLora}
                  title="LoRA adapter files"
                  note="These files change a base model's weights. They cannot run on their own, and they are not counted as a base-model memory fit."
                />
              ) : null}

              <div className="max-h-48 space-y-1.5 overflow-y-auto pr-1">
                {quants.length ? (
                  quants.map((quant) => (
                    <button
                      key={quant.quant}
                      type="button"
                      onClick={() => setSelected(quant.quant)}
                      className={cn(
                        "flex w-full items-center justify-between gap-3 rounded-xl border px-3 py-2.5 text-left transition",
                        active?.quant === quant.quant
                          ? "border-acid-400/40 bg-acid-400/5"
                          : "border-white/10 bg-white/[0.02] hover:bg-white/5",
                      )}
                    >
                      <div className="min-w-0">
                        <p className="text-xs font-medium text-slate-200">
                          {quant.quant}
                          {quant.format === "jns" ? (
                            <span className="ml-1.5 rounded border border-violet-400/25 bg-violet-400/10 px-1 py-0.5 align-middle text-[8.5px] font-medium uppercase tracking-wider text-violet-300">
                              Janas .jns
                            </span>
                          ) : null}
                          {quantKind(quant.quant) ? (
                            <span className="ml-1.5 rounded border border-acid-400/25 bg-acid-400/10 px-1 py-0.5 align-middle text-[8.5px] font-medium uppercase tracking-wider text-acid-200">
                              {quantKind(quant.quant)}
                            </span>
                          ) : null}
                        </p>
                        <p className="text-[10px] text-slate-500">
                          {quant.files.length} file
                          {quant.files.length === 1 ? "" : "s"}
                        </p>
                      </div>
                      <div className="flex shrink-0 flex-col items-end gap-1">
                        <span className="font-mono text-[10px] text-slate-400">
                          {formatBytes(quant.size_bytes)}
                        </span>
                        <FitBadge
                          fit={fits[quant.quant] ?? null}
                          format={quant.format}
                        />
                      </div>
                    </button>
                  ))
                ) : (
                  <p className="rounded-xl border border-white/5 bg-white/[0.02] px-3 py-6 text-center text-[11px] text-slate-500">
                    {loading
                      ? "Looking for GGUF and .jns files…"
                      : loraOnly
                        ? "This repository holds LoRA adapters only. Choose an adapter build above."
                        : "This repository has no GGUF or .jns model files."}
                  </p>
                )}
              </div>

              {active?.format === "jns" ? (
                <p className="rounded-lg border border-violet-400/15 bg-violet-400/5 px-2.5 py-2 text-[9.5px] leading-4 text-violet-200/80">
                  A pre-converted Janas build. It downloads as it is and needs
                  no conversion, so the GGUF pre-flight does not apply.
                </p>
              ) : null}

              <div className="space-y-2 rounded-xl border border-white/5 bg-white/[0.02] p-3">
                <div className="flex items-start justify-between gap-3">
                  <label
                    className={cn(
                      "flex min-w-0 items-start gap-2",
                      !formatProjectors.length && "opacity-50",
                    )}
                  >
                    <input
                      type="checkbox"
                      checked={includeMmproj && formatProjectors.length > 0}
                      disabled={!formatProjectors.length}
                      onChange={(event) => setIncludeMmproj(event.target.checked)}
                      className="mt-0.5 h-3.5 w-3.5 accent-current text-acid-400"
                    />
                    <span className="min-w-0">
                      <span className="flex items-center gap-1.5 text-[11px] font-medium text-slate-200">
                        <Eye className="h-3 w-3 text-sky-300" />
                        {activeFormat === "jns"
                          ? "Include Vision Projector (.vision.jns)"
                          : "Include Vision Projector (mmproj)"}
                      </span>
                      <span className="mt-0.5 block text-[9.5px] leading-4 text-slate-500">
                        {formatProjectors.length
                          ? `${formatProjectors.length} ${activeFormat === "jns" ? ".vision.jns" : "mmproj"} file${formatProjectors.length === 1 ? "" : "s"} in this repo. ${activeFormat === "jns" ? "Janas finds it beside the .jns model." : "f16 or bf16 keeps the vision tower at reference quality."}`
                          : activeFormat === "jns"
                            ? "This repository has no .vision.jns projector for this .jns build. Image input will stay unavailable."
                            : "This repository has no mmproj file for this GGUF build. Image input will stay unavailable."}
                      </span>
                    </span>
                  </label>
                  {chosenMmproj ? (
                    <span className="shrink-0 font-mono text-[10px] text-slate-400">
                      +{formatBytes(chosenMmproj.size)}
                    </span>
                  ) : null}
                </div>

                {formatProjectors.length ? (
                  <select
                    value={selectedMmproj ?? ""}
                    onChange={(event) => setSelectedMmproj(event.target.value)}
                    disabled={!includeMmproj}
                    className="field !py-1.5 font-mono text-[10.5px] disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    {formatProjectors.map((projector) => (
                      <option key={projector.path} value={projector.path}>
                        {projector.path} · {projector.quant} ·{" "}
                        {formatBytes(projector.size)}
                        {projector.recommended ? " · recommended" : ""}
                      </option>
                    ))}
                  </select>
                ) : null}

                <div className="border-t border-white/5 pt-2">
                  <div className="flex items-start justify-between gap-3">
                    <label
                      className={cn(
                        "flex min-w-0 items-start gap-2",
                        !formatMtpHeads.length && "opacity-50",
                      )}
                    >
                      <input
                        type="checkbox"
                        checked={includeMtp && formatMtpHeads.length > 0}
                        disabled={!formatMtpHeads.length}
                        onChange={(event) => setIncludeMtp(event.target.checked)}
                        className="mt-0.5 h-3.5 w-3.5 accent-current text-acid-400"
                      />
                      <span className="min-w-0">
                        <span className="flex items-center gap-1.5 text-[11px] font-medium text-slate-200">
                          <Sparkles className="h-3 w-3 text-violet-300" />
                          Include MTP head
                        </span>
                        <span className="mt-0.5 block text-[9.5px] leading-4 text-slate-500">
                          {formatMtpHeads.length
                            ? activeFormat === "jns"
                              ? `${formatMtpHeads.length} native .jns MTP head${formatMtpHeads.length === 1 ? "" : "s"} in this repo. Pair it in the downloads tray to copy it to <model>-mtp.jns.`
                              : `${formatMtpHeads.length} detached GGUF MTP head${formatMtpHeads.length === 1 ? "" : "s"} in this repo. A head is its own file. When the download finishes, the tray can convert it to <model>-mtp.jns in one click. A block bundled inside the main GGUF is split out automatically.`
                            : activeFormat === "jns"
                              ? "This repository has no native .jns MTP head. Janas can also use a block inside the model or auto-discover <model>-mtp.jns."
                              : "This repository has no detached GGUF MTP head. The block may sit inside the model file, which converts with it."}
                        </span>
                      </span>
                    </label>
                    {chosenMtp ? (
                      <span className="shrink-0 font-mono text-[10px] text-slate-400">
                        +{formatBytes(chosenMtp.size)}
                      </span>
                    ) : null}
                  </div>

                  {formatMtpHeads.length ? (
                    <select
                      value={selectedMtp ?? ""}
                      onChange={(event) => setSelectedMtp(event.target.value)}
                      disabled={!includeMtp}
                      className="field !py-1.5 font-mono text-[10.5px] disabled:cursor-not-allowed disabled:opacity-50"
                    >
                      {formatMtpHeads.map((head) => (
                        <option key={head.path} value={head.path}>
                          {head.path} · {head.quant} · {formatBytes(head.size)}
                          {head.recommended ? " · recommended" : ""}
                        </option>
                      ))}
                    </select>
                  ) : null}
                </div>

                {draftHint ? (
                  <div className="flex items-start gap-2 rounded-lg border border-violet-400/15 bg-violet-400/5 px-2.5 py-2 text-[9.5px] leading-4 text-violet-200/80">
                    <Sparkles className="mt-0.5 h-3 w-3 shrink-0" />
                    <span>
                      <span className="font-medium text-violet-200">
                        {draftHint.size_label} draft hint:
                      </span>{" "}
                      {draftHint.reason} Download{" "}
                      <span className="font-mono text-violet-200/90">
                        {draftHint.repo_id}
                      </span>{" "}
                      separately and pair it in Library.
                    </span>
                  </div>
                ) : null}
              </div>

              {!loraOnly && loras.length ? (
                <LoraChecklist
                  loras={loras}
                  selected={selectedLoras}
                  onToggle={toggleLora}
                  title="Bundled LoRA Adapters (optional)"
                  note="Queue adapters from this repository with the base model. They stay separate files and are paired in Library."
                />
              ) : null}

              {exceedsRam && active?.format !== "jns" ? (
                <label className="flex items-start gap-2 rounded-xl border border-amber-400/25 bg-amber-400/5 px-3 py-2.5">
                  <input
                    type="checkbox"
                    checked={autoCompile}
                    onChange={(event) => setAutoCompile(event.target.checked)}
                    className="mt-0.5 h-3.5 w-3.5 accent-current text-amber-300"
                  />
                  <span className="min-w-0">
                    <span className="flex items-center gap-1.5 text-[11px] font-medium text-amber-200">
                      <HardDrive className="h-3 w-3" />
                      Auto-compile to .jns after download for Janas SSD streaming
                    </span>
                    <span className="mt-0.5 block text-[9.5px] leading-4 text-slate-500">
                      This build needs {formatBytes(activeFit?.total_needed_bytes ?? 0)} of
                      working memory and exceeds system RAM. When the download
                      finishes it is compiled with the Janas converter so
                      janas-server can stream it from the SSD.
                    </span>
                  </span>
                </label>
              ) : null}

              {hasSelection ? (
                <>
                  <div className="rounded-xl border border-white/5 bg-ink-950/50 px-3 py-2.5">
                    <div className="flex items-center gap-2 text-[10px] text-slate-500">
                      <FolderTree className="h-3 w-3" />
                      <span className="truncate">{destination}</span>
                    </div>
                    <div className="mt-2 max-h-20 overflow-y-auto font-mono text-[9px] leading-4 text-slate-600">
                      {(active?.files ?? []).map((file) => (
                        <p key={file.path} className="truncate">
                          {file.path}{" "}
                          <span className="text-slate-700">
                            ({formatBytes(file.size)})
                          </span>
                        </p>
                      ))}
                      {chosenMmproj ? (
                        <p className="truncate text-sky-300/60">
                          {chosenMmproj.path}{" "}
                          <span className="text-slate-700">
                            ({formatBytes(chosenMmproj.size)})
                          </span>
                        </p>
                      ) : null}
                      {chosenMtp ? (
                        <p className="truncate text-violet-300/60">
                          {chosenMtp.path}{" "}
                          <span className="text-slate-700">
                            ({formatBytes(chosenMtp.size)})
                          </span>
                        </p>
                      ) : null}
                      {chosenLoras.map((lora) => (
                        <p key={lora.path} className="truncate text-violet-300/60">
                          {lora.path}{" "}
                          <span className="text-slate-700">
                            ({formatBytes(lora.size)})
                          </span>
                        </p>
                      ))}
                    </div>
                  </div>

                  {insufficient ? (
                    <div className="flex items-start gap-2 rounded-xl border border-rose-400/20 bg-rose-500/5 px-3 py-2 text-[10px] leading-4 text-rose-300">
                      <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                      <span>
                        This download needs {formatBytes(combinedBytes)} but only{" "}
                        {formatBytes(freeBytes ?? 0)} is free in the models
                        folder. Free space before downloading.
                      </span>
                    </div>
                  ) : freeBytes != null ? (
                    <p className="px-1 text-[9px] text-slate-600">
                      {formatBytes(freeBytes)} free in the models folder.
                    </p>
                  ) : null}

                  {loraOnly ? (
                    localBases.length ? (
                      <div className="flex items-start gap-2 rounded-xl border border-emerald-400/20 bg-emerald-400/5 px-3 py-2 text-[10px] leading-4 text-emerald-200/90">
                        <Sparkles className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                        <span>
                          Compatible local base found:{" "}
                          <span className="font-medium">
                            {localBases.join(", ")}
                          </span>
                          . Download the adapter, then pair it in Library.
                        </span>
                      </div>
                    ) : (
                      <div className="flex items-start gap-2 rounded-xl border border-sky-400/20 bg-sky-400/5 px-3 py-2 text-[10px] leading-4 text-sky-200/80">
                        <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                        <span>
                          No matching local base model detected in Library — you
                          will need a compatible{" "}
                          <span className="font-medium">
                            {baseHint ?? "base model"}
                          </span>{" "}
                          GGUF to run this adapter.
                        </span>
                      </div>
                    )
                  ) : null}

                  <div className="rounded-xl border border-white/5 bg-white/[0.02] px-3 py-2.5">
                    <div className="flex items-center justify-between">
                      <p className="label">Memory estimate</p>
                      <span className="font-mono text-[10px] text-slate-400">
                        {formatBytes(combinedBytes)} on disk
                      </span>
                    </div>
                    {loraOnly ? (
                      <div className="mt-2 flex items-start gap-2">
                        <span className="shrink-0 rounded border border-violet-400/30 bg-violet-400/10 px-1.5 py-0.5 text-[9px] font-medium text-violet-200">
                          LoRA Adapter · Requires Base Model
                        </span>
                        <p className="text-[9.5px] leading-4 text-slate-500">
                          The adapter stays resident beside its base model. No
                          RAM or VRAM verdict applies to a file that cannot run
                          alone.
                        </p>
                      </div>
                    ) : activeFit ? (
                      <div className="mt-2 flex items-start gap-2">
                        <FitBadge fit={activeFit} format={active?.format} />
                        <p className="text-[9.5px] leading-4 text-slate-500">
                          {fitBadgeCopy(activeFit, active?.format).reason}
                        </p>
                      </div>
                    ) : null}
                    {hardware ? (
                      <p className="mt-1.5 text-[9px] leading-4 text-slate-600">
                        Detected:{" "}
                        {hardware.vram_total_bytes > 0
                          ? `${formatBytes(hardware.vram_total_bytes)} VRAM`
                          : hardware.gpu_backend === "none"
                            ? "no GPU"
                            : "VRAM unknown"}
                        {` · ${formatBytes(hardware.ram_total_bytes)} RAM`}
                        {hardware.storage_mb_s != null
                          ? ` · ${Math.round(hardware.storage_mb_s)} MB/s storage`
                          : ""}
                      </p>
                    ) : null}
                    {activeFit || loraOnly ? null : (
                      <>
                        <div className="mt-2 grid grid-cols-2 gap-2">
                          <MemoryStat
                            label="System RAM"
                            value={formatBytes(
                              combinedBytes * 1.15 + 1.5 * 1024 ** 3,
                            )}
                            hint="working set at load"
                          />
                          <MemoryStat
                            label="VRAM"
                            value={formatBytes(combinedBytes * 1.05)}
                            hint="if fully offloaded"
                          />
                        </div>
                        <p className="mt-1.5 text-[9px] leading-4 text-slate-600">
                          Rough estimate: weights
                          {chosenMmproj ? ", projector" : ""}
                          {chosenMtp ? ", MTP head" : ""} and a 1.5 GiB
                          margin for the KV cache and runtime. A
                          mixture-of-experts model streams unused experts from
                          disk, so resident RAM can be far lower.
                        </p>
                      </>
                    )}
                  </div>
                </>
              ) : null}

              {starting ? <ProgressBar value={null} /> : null}
            </>
          ) : null}
        </div>

        <div className="flex items-center justify-between gap-3 border-t border-white/5 bg-ink-850/60 px-5 py-3.5">
          <p className="text-[10px] text-slate-600">
            Pause keeps the stream open; resume continues at the same byte.
          </p>
          <div className="flex items-center gap-2">
            <Button size="sm" variant="ghost" onClick={onClose}>
              {job && !finished ? "Run in background" : "Close"}
            </Button>
            {!job || job.status === "error" ? (
              <Button
                size="sm"
                variant="primary"
                busy={starting}
                disabled={!hasSelection || insufficient}
                onClick={() => void start()}
                icon={<Download className="h-3.5 w-3.5" />}
              >
                {hasSelection
                  ? loraOnly && !active
                    ? `Download LoRA ${formatBytes(combinedBytes)}`
                    : `Download ${formatBytes(combinedBytes)}`
                  : "Download"}
              </Button>
            ) : null}
          </div>
        </div>
      </div>
    </div>
  );
}

function LoraChecklist({
  loras,
  selected,
  onToggle,
  title,
  note,
}: {
  loras: HfLoraFile[];
  selected: string[];
  onToggle: (path: string) => void;
  title: string;
  note: string;
}) {
  const total = loras
    .filter((lora) => selected.includes(lora.path))
    .reduce((sum, lora) => sum + lora.size, 0);
  return (
    <div className="space-y-1.5 rounded-xl border border-violet-400/15 bg-violet-400/[0.03] p-3">
      <div className="flex items-center justify-between gap-2">
        <p className="flex items-center gap-1.5 text-[11px] font-medium text-slate-200">
          <Layers className="h-3 w-3 text-violet-300" /> {title}
        </p>
        <span className="font-mono text-[9.5px] text-slate-500">
          {selected.length ? `+${formatBytes(total)}` : "none selected"}
        </span>
      </div>
      <p className="text-[9px] leading-4 text-slate-600">{note}</p>
      <div className="max-h-36 space-y-1 overflow-y-auto pr-1">
        {loras.map((lora) => (
          <label
            key={lora.path}
            className="flex items-center justify-between gap-2 rounded-lg border border-white/5 bg-ink-950/50 px-2 py-1.5"
          >
            <span className="flex min-w-0 items-center gap-2">
              <input
                type="checkbox"
                checked={selected.includes(lora.path)}
                onChange={() => onToggle(lora.path)}
                className="h-3 w-3 shrink-0 accent-current text-violet-300"
              />
              <span className="min-w-0">
                <span className="block truncate font-mono text-[10px] text-slate-300">
                  {lora.path}
                </span>
                <span className="text-[8.5px] text-slate-600">
                  {lora.quant}
                  {lora.recommended ? " · recommended" : ""}
                </span>
              </span>
            </span>
            <span className="shrink-0 font-mono text-[9.5px] text-slate-500">
              {formatBytes(lora.size)}
            </span>
          </label>
        ))}
      </div>
    </div>
  );
}

function MemoryStat({
  label,
  value,
  hint,
}: {
  label: string;
  value: string;
  hint: string;
}) {
  return (
    <div className="rounded-lg border border-white/5 bg-ink-950/60 px-2.5 py-1.5">
      <p className="text-[9px] uppercase tracking-wider text-slate-600">
        {label}
      </p>
      <p className="mt-0.5 font-mono text-[11px] text-slate-300">{value}</p>
      <p className="text-[8px] text-slate-700">{hint}</p>
    </div>
  );
}

/// A short badge for the weight formats the 2026 releases added. The engine
/// reads each of these; the label says which one a build uses.
function quantKind(quant: string | undefined): string | null {
  if (!quant) return null;
  const upper = quant.toUpperCase();
  if (upper.includes("LAMQ") || upper.includes("LOOKATMYQUANT")) return "LAMQ";
  if (
    upper.includes("PTQ1_0") ||
    upper.includes("TERNARY") ||
    upper.includes("BONSAI")
  ) {
    return "Ternary";
  }
  if (upper.includes("GSQ")) return "GSQ";
  if (upper.includes("IQ1_") || upper.includes("IQ2_")) return "Low-bit";
  return null;
}
