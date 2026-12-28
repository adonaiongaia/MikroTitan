import { useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  Boxes,
  Check,
  Download,
  Eye,
  Layers,
  Link2,
  Loader2,
  Sparkles,
  Trash2,
  X,
} from "lucide-react";
import { ask } from "@tauri-apps/plugin-dialog";

import { useKeyboardShortcuts } from "../../hooks/useKeyboardShortcuts";
import { api } from "../../lib/api";
import { cn } from "../../lib/cn";
import { isPathInRepoFolder } from "../../lib/companion-paths";
import { errorMessage, formatBytes, formatParameters } from "../../lib/format";
import type {
  BundleCheck,
  CompanionCandidate,
  CompanionPairing,
  DownloadRequest,
  GgufCompanionInfo,
  HfRepoBundles,
  LoraAttachment,
  ModelBundle,
} from "../../types";
import { Button } from "../ui/Button";
import { MoeBadge } from "./MoeBadge";

interface CompanionDrawerProps {
  pairing: CompanionPairing;
  models: GgufCompanionInfo[];
  onClose: () => void;
  onUse: (mainPath: string) => Promise<void>;
  onChanged: () => void;
  onStartDownload: (request: DownloadRequest) => Promise<string>;
  /** Page-level toast, used when a scale change stays live. */
  onNotify?: (message: string) => void;
}

export function CompanionDrawer({
  pairing,
  models,
  onClose,
  onUse,
  onChanged,
  onStartDownload,
  onNotify,
}: CompanionDrawerProps) {
  const [mmproj, setMmproj] = useState(
    pairing.vision.bound_path ?? pairing.vision.recommended?.path ?? "",
  );
  const [draft, setDraft] = useState(
    pairing.draft.bound_path ?? pairing.draft.recommended?.path ?? "",
  );
  const [mtp, setMtp] = useState(
    pairing.mtp.bound_path ?? pairing.mtp.recommended?.path ?? "",
  );
  const [loras, setLoras] = useState<LoraAttachment[]>(
    pairing.lora.bound.map((lora) => ({ ...lora })),
  );
  const [draftMax, setDraftMax] = useState(8);
  const [initialDraftMax] = useState(draftMax);
  const [name, setName] = useState(
    pairing.main.file_name.replace(/\.(gguf|jns)$/i, ""),
  );
  const [cleanup, setCleanup] = useState(pairing.cleanup ?? []);
  const [cleaningPath, setCleaningPath] = useState<string | null>(null);
  const isJanas =
    pairing.engine === "janas" || pairing.main.path.toLowerCase().endsWith(".jns");
  const isJanasFile = (path: string) =>
    path.toLowerCase().endsWith(".jns");
  const [check, setCheck] = useState<BundleCheck | null>(null);
  const [testing, setTesting] = useState(false);
  const [using, setUsing] = useState(false);
  const [repoInput, setRepoInput] = useState(pairing.repo ?? "");
  const [remote, setRemote] = useState<HfRepoBundles | null>(null);
  const [remoteBusy, setRemoteBusy] = useState(false);
  const [remoteError, setRemoteError] = useState<string | null>(null);
  const [downloadingPath, setDownloadingPath] = useState<string | null>(null);
  const [startedLabels, setStartedLabels] = useState<Set<string>>(
    () => new Set(),
  );
  const [draftBundles, setDraftBundles] = useState<HfRepoBundles | null>(null);
  const [draftRepoInput, setDraftRepoInput] = useState("");
  const [draftQuant, setDraftQuant] = useState("");
  const [draftBusy, setDraftBusy] = useState(false);
  const [downloadNote, setDownloadNote] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  // The pairing already knows the source repository for models downloaded by
  // the app. Load its sidecars immediately so the download options are visible
  // without re-downloading the weights first.
  useEffect(() => {
    const repo = pairing.repo?.trim();
    if (!repo) return;
    let cancelled = false;
    setRemoteBusy(true);
    api
      .inspectRepoBundles(repo)
      .then((bundles) => {
        if (!cancelled) setRemote(bundles);
      })
      .catch((err) => {
        if (!cancelled) setRemoteError(errorMessage(err));
      })
      .finally(() => {
        if (!cancelled) setRemoteBusy(false);
      });
    return () => {
      cancelled = true;
    };
  }, [pairing.repo]);

  // Escape closes this drawer before the global shortcut fallback can cancel
  // a background chat stream. Activation is not interrupted.
  useKeyboardShortcuts(
    {
      dismiss: () => {
        if (!using) onClose();
        return true;
      },
    },
    { priority: 90 },
  );

  const visionCandidates = useMemo(() => {
    const map = new Map<string, CompanionCandidate>();
    for (const candidate of pairing.vision.candidates) {
      map.set(candidate.path, candidate);
    }
    return models
      .filter(
        (model) =>
          model.role === "mmproj" &&
          isJanasFile(model.path) === isJanas,
      )
      .map((model) => ({
        info: model,
        compatibility: map.get(model.path) ?? null,
      }));
  }, [models, pairing.vision.candidates, isJanas]);

  const draftCandidates = useMemo(() => {
    const map = new Map<string, CompanionCandidate>();
    for (const candidate of pairing.draft.candidates) {
      map.set(candidate.path, candidate);
    }
    return models
      .filter((model) => model.role === "draft_candidate")
      .map((model) => ({
        info: model,
        compatibility: map.get(model.path) ?? null,
      }));
  }, [models, pairing.draft.candidates]);

  const loraCandidates = useMemo(() => {
    const map = new Map<string, CompanionCandidate>();
    for (const candidate of pairing.lora.candidates) {
      map.set(candidate.path, candidate);
    }
    return models
      .filter((model) => model.role === "lora_adapter")
      .map((model) => ({
        info: model,
        compatibility: map.get(model.path) ?? null,
      }))
      .sort(
        (a, b) =>
          Number(Boolean(b.compatibility?.compatible)) -
          Number(Boolean(a.compatibility?.compatible)),
      );
  }, [models, pairing.lora.candidates]);

  const mmprojInfo =
    models.find((model) => model.path === mmproj) ??
    (() => {
      const candidate = pairing.vision.candidates.find((entry) => entry.path === mmproj);
      return candidate
        ? ({
            path: candidate.path,
            file_name: candidate.file_name,
            role: "mmproj" as const,
            architecture: candidate.architecture,
            name: null,
            tokenizer_model: null,
            vocab_size: candidate.vocab_size,
            context_length: null,
            projection_dim: null,
            moe: false,
            expert_count: null,
            expert_used_count: null,
            parameter_estimate: candidate.parameter_estimate,
            byte_size: candidate.size_bytes,
            quant: candidate.quant,
            tensor_count: 0,
            vision_tensor_count: 0,
            vision_markers: [],
            vision_family: null,
            nextn_layers: 0,
            mtp_head: null,
            general_type: null,
            adapter_alpha: null,
          } satisfies GgufCompanionInfo)
        : null;
    })();
  const draftInfo = models.find((model) => model.path === draft) ?? null;
  const mtpCandidates = useMemo(
    () =>
      pairing.mtp.candidates.filter((candidate) =>
        isJanas ? isJanasFile(candidate.path) : !isJanasFile(candidate.path),
      ),
    [pairing.mtp.candidates, isJanas],
  );
  const mtpInfo =
    models.find((model) => model.path === mtp) ??
    mtpCandidates.find((candidate) => candidate.path === mtp) ??
    null;
  const mtpBytes = mtpInfo
    ? "byte_size" in mtpInfo
      ? mtpInfo.byte_size
      : mtpInfo.size_bytes
    : 0;
  const loraBytes = loras.reduce(
    (sum, attachment) =>
      sum +
      (models.find((model) => model.path === attachment.path)?.byte_size ?? 0),
    0,
  );
  const combined =
    pairing.main.byte_size +
    (mmprojInfo?.byte_size ?? 0) +
    (draftInfo?.byte_size ?? 0) +
    mtpBytes +
    loraBytes;

  const toggleLora = (path: string, enabled: boolean) => {
    setLoras((current) =>
      enabled
        ? current.some((attachment) => attachment.path === path)
          ? current
          : [...current, { path, scale: 1 }]
        : current.filter((attachment) => attachment.path !== path),
    );
  };

  const setLoraScale = (path: string, scale: number) => {
    const clamped = Number.isFinite(scale) ? Math.min(2, Math.max(0, scale)) : 1;
    setLoras((current) =>
      current.map((attachment) =>
        attachment.path === path
          ? { ...attachment, scale: Math.round(clamped * 20) / 20 }
          : attachment,
      ),
    );
  };

  const draftHint = isJanas ? null : (remote?.draft_hint ?? null);
  const remoteProjectors =
    remote?.available_mmproj.filter((projector) =>
      isJanas
        ? (projector.format ?? (isJanasFile(projector.path) ? "jns" : "gguf")) === "jns"
        : (projector.format ?? "gguf") === "gguf",
    ) ?? [];
  const pairedMtpHeads = (remote?.available_mtp ?? []).filter((head) =>
    isJanas
      ? (head.format ?? (isJanasFile(head.path) ? "jns" : "gguf")) === "jns"
      : (head.format ?? "gguf") === "gguf",
  );
  const draftQuants =
    draftBundles?.quants.filter((quant) => quant.format !== "jns") ?? [];
  const selectedDraft =
    draftQuants.find((quant) => quant.quant === draftQuant) ??
    draftQuants[0] ??
    null;
  const draftLabel =
    draftBundles && selectedDraft
      ? `${draftBundles.repo} · ${selectedDraft.quant}`
      : "";
  const draftStarted = Boolean(draftLabel) && startedLabels.has(draftLabel);

  const bundle: ModelBundle = {
    id: pairing.active_bundle_id ?? "",
    name,
    main_model_path: pairing.main.path,
    mmproj_path: mmproj,
    draft_model_path: draft,
    mtp_path: mtp,
    loras,
    draft_max_tokens: draftMax,
    draft_min_tokens: 0,
    draft_p_min: 0.75,
    created_at_ms: 0,
    updated_at_ms: 0,
  };

  const testPair = async () => {
    setTesting(true);
    setError(null);
    try {
      setCheck(await api.validateModelBundle(bundle));
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setTesting(false);
    }
  };

  // A filename alone is not enough: another model's projector or head may
  // share the same basename. A downloaded companion only counts when its local
  // path is inside this repository's folder.
  const inRepoFolder = (repo: string, path: string) =>
    models.some((model) => isPathInRepoFolder(model.path, repo, path));

  const inspectRepo = async () => {
    const repo = repoInput.trim();
    if (!repo.includes("/")) {
      setRemoteError(
        "Use publisher/repository, for example Chungulus/Qwen4-35B-A3B-Uncensored-MTP-GGUF.",
      );
      return;
    }
    setRemoteBusy(true);
    setRemoteError(null);
    setDraftBundles(null);
    setDraftQuant("");
    try {
      setRemote(await api.inspectRepoBundles(repo));
    } catch (err) {
      setRemote(null);
      setRemoteError(errorMessage(err));
    } finally {
      setRemoteBusy(false);
    }
  };

  const downloadFiles = async (
    repo: string,
    files: { path: string; size: number }[],
    label: string,
  ) => {
    if (!files.length || startedLabels.has(label)) return;
    setDownloadingPath(label);
    setError(null);
    setDownloadNote(null);
    try {
      await onStartDownload({ repo, files });
      setStartedLabels((current) => new Set(current).add(label));
      setDownloadNote(
        `${label} is downloading. Rescan the library when it finishes, then pair it here.`,
      );
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setDownloadingPath(null);
    }
  };

  const loadDraftRepo = async (repo: string) => {
    const trimmed = repo.trim();
    if (!trimmed.includes("/")) {
      setError(
        "Use publisher/repository for the draft model, for example satellitedown/Qwen3.5-9B-RANA-abliterated-drafter-GGUF.",
      );
      return;
    }
    setDraftBusy(true);
    setError(null);
    setDraftBundles(null);
    try {
      const bundles = await api.inspectRepoBundles(trimmed);
      const quants = bundles.quants.filter((quant) => quant.format !== "jns");
      setDraftRepoInput(trimmed);
      setDraftBundles(bundles);
      setDraftQuant(quants[0]?.quant ?? "");
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setDraftBusy(false);
    }
  };

  /// True only for a scale-only edit on the model llama.cpp already runs with
  /// the same adapters. Anything else (a new adapter, a projector, a draft or
  /// MTP change) still needs the supervised restart below.
  const canApplyLive = async (): Promise<boolean> => {
    // No adapters means no scale change to apply live; Janas has no live LoRA path.
    if (isJanas || loras.length === 0) return false;
    if (mmproj !== (pairing.vision.bound_path ?? "")) return false;
    if (draft !== (pairing.draft.bound_path ?? "")) return false;
    if (mtp !== (pairing.mtp.bound_path ?? "")) return false;
    if (draftMax !== initialDraftMax) return false;
    const bound = pairing.lora.bound;
    if (bound.length !== loras.length) return false;
    if (!bound.every((lora) => loras.some((entry) => entry.path === lora.path))) {
      return false;
    }
    const active = await api.getActiveEngine().catch(() => null);
    if (!active || active.kind !== "llama") return false;
    if (active.model.trim() !== pairing.main.path.trim()) return false;
    try {
      return (await api.updateLiveLoraScales(loras)) === "AppliedLive";
    } catch {
      return false;
    }
  };

  const unpairOrDelete = async (item: (typeof cleanup)[number]) => {
    const confirmed = await ask(
      item.paired
        ? `Unpair ${item.label}?\n\nThis removes the sidecar and clears its saved bundle entry for this model. It does not affect another model. This cannot be undone.`
        : `Delete ${item.label}?\n\nThis removes ${item.path} from disk. This cannot be undone.`,
      {
        title: item.paired ? "Unpair companion" : "Delete companion file",
        kind: "warning",
      },
    );
    if (!confirmed) return;
    setCleaningPath(item.path);
    setError(null);
    try {
      if (item.paired) {
        const kind: "projector" | "mtp" =
          item.kind === "projector" || item.path.toLowerCase().includes(".vision.")
            ? "projector"
            : "mtp";
        const result = await api.unpairJnsCompanion(pairing.main.path, kind);
        if (kind === "projector" && mmproj === item.path) setMmproj("");
        if (kind === "mtp" && mtp === item.path) setMtp("");
        if (result.warnings.length) setError(result.warnings.join(" "));
      } else {
        await api.deleteLocalModel(item.path);
      }
      setCleanup((current) =>
        current.filter((entry) => entry.path !== item.path),
      );
      setCheck(null);
      onChanged();
      onNotify?.(
        item.paired
          ? "Companion unpaired. Use bundle or restart the model to apply."
          : "Companion file deleted.",
      );
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setCleaningPath(null);
    }
  };

  const useBundle = async () => {
    setUsing(true);
    setError(null);
    try {
      const result = await api.validateModelBundle(bundle);
      setCheck(result);
      if (!result.ok) {
        setError(result.errors.join(" "));
        return;
      }
      if (await canApplyLive()) {
        await api.saveModelBundle(bundle);
        onChanged();
        onNotify?.("Updated LoRA scales live");
        onClose();
        return;
      }
      await api.saveModelBundle(bundle);
      onChanged();
      await onUse(pairing.main.path);
      onClose();
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setUsing(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-ink-950/80 p-6 backdrop-blur-sm"
      role="dialog"
      aria-modal="true"
      aria-label={`Companions for ${pairing.main.file_name}`}
      onMouseDown={(event) => {
        if (event.target === event.currentTarget && !using) onClose();
      }}
    >
      <div className="panel flex max-h-[86vh] w-full max-w-3xl flex-col overflow-hidden bg-ink-900 shadow-panel animate-fade-in">
        <div className="flex items-start justify-between gap-4 border-b border-white/5 px-5 py-4">
          <div className="min-w-0">
            <p className="text-[10px] uppercase tracking-[0.14em] text-slate-500">
              Companion bundling
            </p>
            <h2 className="mt-1 truncate text-base font-semibold text-white">
              {pairing.main.file_name}
            </h2>
            <div className="mt-1.5 flex flex-wrap items-center gap-1.5">
              <RoleBadge role={pairing.main.role} />
              {pairing.main.vision_family ? (
                <span className="rounded border border-sky-400/20 bg-sky-400/5 px-1.5 py-0.5 text-[8px] text-sky-300">
                  {pairing.main.vision_family}
                </span>
              ) : null}
              {pairing.main.architecture ? (
                <span className="rounded border border-white/10 bg-white/5 px-1.5 py-0.5 font-mono text-[8px] text-slate-400">
                  {pairing.main.architecture}
                </span>
              ) : null}
              <MoeBadge
                moe={pairing.main.moe}
                expertCount={pairing.main.expert_count}
                expertUsedCount={pairing.main.expert_used_count}
              />
              {pairing.main.vocab_size ? (
                <span className="rounded border border-white/10 bg-white/5 px-1.5 py-0.5 font-mono text-[8px] text-slate-400">
                  {pairing.main.vocab_size.toLocaleString()} vocab
                </span>
              ) : null}
              {pairing.main.parameter_estimate ? (
                <span className="rounded border border-white/10 bg-white/5 px-1.5 py-0.5 font-mono text-[8px] text-slate-400">
                  {formatParameters(pairing.main.parameter_estimate)}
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

        <div className="min-h-0 flex-1 space-y-4 overflow-y-auto px-5 py-4">
          {error ? (
            <div className="flex items-start gap-2 rounded-xl border border-rose-400/20 bg-rose-500/5 px-3 py-2 text-[10px] leading-4 text-rose-300">
              <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
              <span>{error}</span>
            </div>
          ) : null}

          {downloadNote ? (
            <p className="rounded-xl border border-sky-400/20 bg-sky-400/5 px-3 py-2 text-[10px] leading-4 text-sky-200/80">
              {downloadNote}
            </p>
          ) : null}

          {pairing.main.moe ? (
            <p className="flex items-start gap-2 rounded-xl border border-cyan-400/20 bg-cyan-400/5 px-3 py-2 text-[10px] leading-4 text-cyan-100/80">
              <Boxes className="mt-0.5 h-3.5 w-3.5 shrink-0" />
              <span>
                Mixture-of-Experts
                {pairing.main.expert_count
                  ? ` with ${pairing.main.expert_count} routed experts`
                  : ""}
                {pairing.main.expert_count && pairing.main.expert_used_count
                  ? ` and ${pairing.main.expert_used_count} active per token`
                  : pairing.main.expert_used_count
                    ? ` with ${pairing.main.expert_used_count} active per token`
                    : ""}
                . Auto-Tune turns on Direct CPU MoE when this model needs a RAM
                + GPU split.
              </span>
            </p>
          ) : null}

          <div className="rounded-xl border border-white/5 bg-white/[0.02] p-3">
            <p className="label">Bundle name</p>
            <input
              value={name}
              onChange={(event) => setName(event.target.value)}
              className="field mt-1.5 !py-1.5 text-[11px]"
              placeholder="My smart bundle"
            />
          </div>

          <section className="space-y-2.5 rounded-xl border border-sky-400/15 bg-sky-400/[0.03] p-3">
            <div className="flex items-start gap-2">
              <Download className="mt-0.5 h-3.5 w-3.5 shrink-0 text-sky-300" />
              <div className="min-w-0">
                <p className="text-[11px] font-medium text-slate-200">
                  Download missing companions
                </p>
                <p className="mt-0.5 text-[9px] leading-4 text-slate-500">
                  {isJanas
                    ? "Add a .vision.jns projector or a native .jns MTP head without re-downloading the weights."
                    : "Add a projector, MTP head or spec-decode draft without re-downloading this model's weights."}
                </p>
              </div>
            </div>
            <div className="flex gap-2">
              <input
                value={repoInput}
                onChange={(event) => setRepoInput(event.target.value)}
                className="field !py-1.5 font-mono text-[10px]"
                placeholder="publisher/model-GGUF"
                aria-label="Hugging Face repository"
              />
              <Button
                size="sm"
                variant="secondary"
                busy={remoteBusy}
                onClick={() => void inspectRepo()}
                icon={<Link2 className="h-3 w-3" />}
              >
                Inspect
              </Button>
            </div>
            {remoteError ? (
              <p className="text-[9.5px] leading-4 text-rose-300">
                {remoteError}
              </p>
            ) : null}
            {remote && repoInput.trim() !== remote.repo ? (
              <p className="text-[9px] leading-4 text-amber-300/80">
                Press Inspect to load the repository in the field; the files
                below still belong to {remote.repo}.
              </p>
            ) : null}
            {remote ? (
              <div className="space-y-2.5">
                <div className="space-y-1">
                  <p className="text-[8.5px] uppercase tracking-wider text-slate-600">
                    Vision projectors
                  </p>
                  {remoteProjectors.length ? (
                    remoteProjectors.map((projector) => (
                      <RemoteAssetRow
                        key={projector.path}
                        path={projector.path}
                        quant={projector.quant}
                        size={projector.size}
                        downloaded={inRepoFolder(
                          remote.repo,
                          projector.path,
                        )}
                        busy={downloadingPath === projector.path}
                        started={startedLabels.has(projector.path)}
                        onDownload={() =>
                          void downloadFiles(
                            remote.repo,
                            [{ path: projector.path, size: projector.size }],
                            projector.path,
                          )
                        }
                      />
                    ))
                  ) : (
                    <p className="text-[9px] text-slate-600">
                      No projector in this repository.
                    </p>
                  )}
                </div>

                <div className="space-y-1">
                  <p className="text-[8.5px] uppercase tracking-wider text-slate-600">
                    MTP heads
                  </p>
                  {pairedMtpHeads.length ? (
                    pairedMtpHeads.map((head) => (
                      <RemoteAssetRow
                        key={head.path}
                        path={head.path}
                        quant={head.quant}
                        size={head.size}
                        downloaded={inRepoFolder(remote.repo, head.path)}
                        busy={downloadingPath === head.path}
                        started={startedLabels.has(head.path)}
                        onDownload={() =>
                          void downloadFiles(
                            remote.repo,
                            [{ path: head.path, size: head.size }],
                            head.path,
                          )
                        }
                      />
                    ))
                  ) : (
                    <p className="text-[9px] text-slate-600">
                      No separate MTP head in this repository.
                    </p>
                  )}
                </div>

                {!isJanas ? (
                <div className="space-y-1.5 border-t border-white/5 pt-2">
                  <p className="text-[8.5px] uppercase tracking-wider text-slate-600">
                    Spec-decode draft model
                  </p>
                  {draftHint ? (
                    <p className="text-[9px] leading-4 text-slate-500">
                      {draftHint.reason}{" "}
                      <span className="font-mono text-slate-400">
                        {draftHint.repo_id}
                      </span>{" "}
                      · {draftHint.size_label}
                    </p>
                  ) : (
                    <p className="text-[9px] leading-4 text-slate-600">
                      No same-publisher draft was found. Load a draft
                      repository below, or search for one in Models.
                    </p>
                  )}
                  <div className="flex flex-wrap items-center gap-2">
                    <input
                      value={draftRepoInput}
                      onChange={(event) =>
                        setDraftRepoInput(event.target.value)
                      }
                      className="field min-w-0 flex-1 !py-1.5 font-mono text-[10px]"
                      placeholder={draftHint?.repo_id ?? "publisher/draft-GGUF"}
                      aria-label="Draft model repository"
                    />
                    <Button
                      size="sm"
                      variant="secondary"
                      busy={draftBusy}
                      onClick={() => void loadDraftRepo(draftRepoInput)}
                    >
                      Load
                    </Button>
                    {draftHint ? (
                      <Button
                        size="sm"
                        variant="secondary"
                        busy={draftBusy}
                        onClick={() => void loadDraftRepo(draftHint.repo_id)}
                      >
                        Use suggestion
                      </Button>
                    ) : null}
                  </div>
                  {draftBundles ? (
                    draftQuants.length ? (
                      <div className="flex flex-wrap items-center gap-2">
                        <select
                          value={draftQuant}
                          onChange={(event) =>
                            setDraftQuant(event.target.value)
                          }
                          className="field !w-auto !py-1.5 font-mono text-[10px]"
                        >
                          {draftQuants.map((quant) => (
                            <option key={quant.quant} value={quant.quant}>
                              {quant.quant} · {formatBytes(quant.size_bytes)}
                            </option>
                          ))}
                        </select>
                        <Button
                          size="sm"
                          variant="secondary"
                          disabled={!selectedDraft || draftStarted}
                          busy={downloadingPath === draftLabel}
                          onClick={() => {
                            if (!selectedDraft) return;
                            void downloadFiles(
                              draftBundles.repo,
                              selectedDraft.files,
                              draftLabel,
                            );
                          }}
                          icon={<Download className="h-3 w-3" />}
                        >
                          {draftStarted ? "Started" : "Download draft"}
                        </Button>
                      </div>
                    ) : (
                      <p className="text-[9px] text-slate-600">
                        No GGUF build in {draftBundles.repo}.
                      </p>
                    )
                  ) : null}
                </div>
                ) : null}
              </div>
            ) : remoteBusy ? (
              <p className="text-[9px] text-slate-600">
                Reading {repoInput}…
              </p>
            ) : null}
          </section>

          <section className="space-y-2">
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-1.5 text-[11px] font-medium text-slate-200">
                <Eye className="h-3.5 w-3.5 text-sky-300" /> Vision projector
              </span>
              <span className="text-[9.5px] text-slate-600">
                {visionCandidates.length} local {isJanas ? ".vision.jns" : "mmproj"}
              </span>
            </div>
            {pairing.main.role === "vision_main" ? (
              <p
                className={cn(
                  "rounded-lg border px-2.5 py-2 text-[9.5px] leading-4",
                  pairing.vision.bound_path
                    ? "border-emerald-400/20 bg-emerald-400/5 text-emerald-200/80"
                    : "border-amber-400/20 bg-amber-400/5 text-amber-200/80",
                )}
              >
                {pairing.vision.message}
              </p>
            ) : (
              <p className="text-[9.5px] leading-4 text-slate-600">
                Text-only model: a projector is not required. Overriding is
                allowed for testing but will fail at launch on a text model.
              </p>
            )}
            <select
              value={mmproj}
              onChange={(event) => setMmproj(event.target.value)}
              className="field !py-1.5 font-mono text-[10.5px]"
            >
              <option value="">No projector</option>
              {visionCandidates.map(({ info, compatibility }) => (
                <option key={info.path} value={info.path}>
                  {info.file_name} · {info.quant} ·{" "}
                  {info.vision_family ?? "unknown family"}
                  {compatibility
                    ? compatibility.compatible
                      ? " · compatible"
                      : ` · ${compatibility.reasons[0] ?? "check family"}`
                    : " · not scored"}
                </option>
              ))}
            </select>
            {mmprojInfo && mmprojInfo.vision_markers.length ? (
              <p className="truncate text-[9px] text-slate-600">
                Markers:{" "}
                <span className="font-mono text-slate-500">
                  {mmprojInfo.vision_markers.slice(0, 4).join(", ")}
                </span>
              </p>
            ) : null}
            {isJanas ? (
              <p className="text-[9px] leading-4 text-slate-600">
                Janas discovers &lt;model&gt;.vision.jns beside the .jns model by
                longest prefix. Use bundle copies the chosen projector to that
                exact sidecar; no --mmproj flag is sent.
              </p>
            ) : null}
          </section>

          {!isJanas ? (
          <section className="space-y-2">
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-1.5 text-[11px] font-medium text-slate-200">
                <Sparkles className="h-3.5 w-3.5 text-violet-300" /> Speculative
                draft model
              </span>
              <span className="text-[9.5px] text-slate-600">
                {draftCandidates.length} draft-sized model
                {draftCandidates.length === 1 ? "" : "s"}
              </span>
            </div>
            <p
              className={cn(
                "rounded-lg border px-2.5 py-2 text-[9.5px] leading-4",
                draftCandidates.some(
                  (candidate) => candidate.compatibility?.compatible,
                )
                  ? "border-violet-400/20 bg-violet-400/5 text-violet-200/80"
                  : "border-white/5 bg-white/[0.02] text-slate-500",
              )}
            >
              {pairing.draft.message}
            </p>
            <select
              value={draft}
              onChange={(event) => {
                setDraft(event.target.value);
                if (event.target.value) setMtp("");
              }}
              className="field !py-1.5 font-mono text-[10.5px]"
            >
              <option value="">No draft model</option>
              {draftCandidates.map(({ info, compatibility }) => (
                <option key={info.path} value={info.path}>
                  {info.file_name} · {info.quant}
                  {info.parameter_estimate
                    ? ` · ${formatParameters(info.parameter_estimate)}`
                    : ""}
                  {compatibility
                    ? compatibility.compatible
                      ? " · exact vocab + architecture"
                      : ` · ${compatibility.reasons[0] ?? "incompatible"}`
                    : " · unchecked"}
                </option>
              ))}
            </select>
            <label className="flex items-center justify-between gap-3 rounded-lg border border-white/5 bg-ink-950/50 px-2.5 py-2">
              <span className="text-[10px] text-slate-500">
                Draft max tokens{" "}
                <span className="font-mono text-slate-600">
                  --spec-draft-n-max
                </span>
              </span>
              <input
                type="number"
                min={1}
                max={64}
                step={1}
                value={draftMax}
                onChange={(event) =>
                  setDraftMax(Number(event.target.value) || 8)
                }
                className="field !w-20 !py-1 font-mono text-[10.5px]"
              />
            </label>
            <p className="text-[9px] leading-4 text-slate-600">
              A draft is only offered when its architecture and vocabulary size
              match the main model exactly. A mismatch aborts llama-server.
            </p>
          </section>
          ) : null}

          <section className="space-y-2">
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-1.5 text-[11px] font-medium text-slate-200">
                <Sparkles className="h-3.5 w-3.5 text-violet-300" /> MTP head
              </span>
              <span className="text-[9.5px] text-slate-600">
                {mtpCandidates.length} {isJanas ? "native .jns head" : "mtp-*.gguf"}
              </span>
            </div>
            <p
              className={cn(
                "rounded-lg border px-2.5 py-2 text-[9.5px] leading-4",
                pairing.mtp.bound_path || pairing.main.nextn_layers > 0
                  ? "border-violet-400/20 bg-violet-400/5 text-violet-200/80"
                  : "border-white/5 bg-white/[0.02] text-slate-500",
              )}
            >
              {pairing.mtp.message}
            </p>
            <select
              value={mtp}
              onChange={(event) => {
                setMtp(event.target.value);
                if (event.target.value) setDraft("");
              }}
              className="field !py-1.5 font-mono text-[10.5px]"
            >
              <option value="">
                {pairing.main.nextn_layers > 0
                  ? "Built-in MTP layers (no file)"
                  : "No MTP head"}
              </option>
              {mtpCandidates.map((candidate) => (
                <option key={candidate.path} value={candidate.path}>
                  {candidate.file_name} · {candidate.quant}
                  {candidate.compatible
                    ? " · usable MTP head"
                    : ` · ${candidate.reasons[0] ?? "not usable"}`}
                </option>
              ))}
            </select>
            <p className="text-[9px] leading-4 text-slate-600">
              {isJanas
                ? "Janas auto-discovers <model>-mtp.jns beside the model. Use bundle copies the chosen native head to that exact sidecar."
                : "A detached MTP head shares llama.cpp's speculative slot with a draft model. Selecting one clears the other."}
            </p>
          </section>

          {!isJanas ? (
          <section className="space-y-2">
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-1.5 text-[11px] font-medium text-slate-200">
                <Layers className="h-3.5 w-3.5 text-acid-300" /> LoRA adapters
              </span>
              <span className="text-[9.5px] text-slate-600">
                {loraCandidates.length} local LoRA
              </span>
            </div>
            <p
              className={cn(
                "rounded-lg border px-2.5 py-2 text-[9.5px] leading-4",
                loras.length
                  ? "border-acid-400/20 bg-acid-400/5 text-acid-200/80"
                  : "border-white/5 bg-white/[0.02] text-slate-500",
              )}
            >
              {pairing.lora.message}
            </p>
            {loraCandidates.length ? (
              <div className="space-y-1.5">
                {loraCandidates.map(({ info, compatibility }) => {
                  const attached = loras.find(
                    (attachment) => attachment.path === info.path,
                  );
                  const compatible = Boolean(compatibility?.compatible);
                  const reason =
                    compatibility?.reasons[0] ??
                    "Architecture is not proven, so it cannot be attached.";
                  return (
                    <div
                      key={info.path}
                      className={cn(
                        "rounded-lg border px-2.5 py-2 transition",
                        attached
                          ? "border-acid-400/25 bg-acid-400/[0.05]"
                          : "border-white/5 bg-ink-950/50",
                        !compatible && "opacity-60",
                      )}
                    >
                      <label className="flex items-start justify-between gap-2">
                        <span className="min-w-0">
                          <span className="block truncate font-mono text-[10px] text-slate-300">
                            {info.file_name}
                          </span>
                          <span className="mt-0.5 block text-[9px] leading-4 text-slate-600">
                            {info.architecture ?? "architecture unknown"} ·{" "}
                            {formatBytes(info.byte_size)}
                            {info.adapter_alpha != null
                              ? ` · alpha ${info.adapter_alpha}`
                              : ""}
                            {compatibility && !compatibility.compatible
                              ? ` · ${reason}`
                              : ""}
                          </span>
                        </span>
                        <input
                          type="checkbox"
                          checked={Boolean(attached)}
                          disabled={!compatible}
                          onChange={(event) =>
                            toggleLora(info.path, event.target.checked)
                          }
                          title={
                            compatible
                              ? "Attach this adapter to the bundle"
                              : reason
                          }
                          aria-label={`Attach ${info.file_name}`}
                          className="mt-1 h-3 w-3 shrink-0 accent-acid-400"
                        />
                      </label>
                      {attached ? (
                        <label className="mt-2 flex items-center gap-2">
                          <span className="text-[8px] uppercase tracking-wider text-slate-600">
                            Scale
                          </span>
                          <input
                            type="range"
                            min={0}
                            max={2}
                            step={0.05}
                            value={attached.scale}
                            onChange={(event) =>
                              setLoraScale(
                                info.path,
                                Number(event.target.value),
                              )
                            }
                            className="h-1 flex-1 accent-acid-400"
                            aria-label={`Scale for ${info.file_name}`}
                          />
                          <span className="w-9 text-right font-mono text-[10px] text-slate-300">
                            {attached.scale.toFixed(2)}
                          </span>
                        </label>
                      ) : null}
                    </div>
                  );
                })}
              </div>
            ) : (
              <p className="text-[9px] leading-4 text-slate-600">
                No LoRA GGUF in the library. Download a .lora.gguf file, then
                rescan the library.
              </p>
            )}
            <p className="text-[9px] leading-4 text-slate-600">
              A LoRA adapter is offered only for a base model with the same
              architecture. Scale 1.00 applies it as trained; a lower value
              softens it. Older llama-server builds apply every adapter at
              1.00.
            </p>
          </section>
          ) : null}

          {cleanup.length ? (
            <section className="space-y-2">
              <div className="flex items-center justify-between">
                <span className="flex items-center gap-1.5 text-[11px] font-medium text-slate-200">
                  <Layers className="h-3.5 w-3.5 text-slate-400" /> Companion
                  files and cleanup
                </span>
                <span className="text-[9.5px] text-slate-600">
                  {cleanup.length} file{cleanup.length === 1 ? "" : "s"}
                </span>
              </div>
              <div className="space-y-1.5">
                {cleanup.map((item) => (
                  <div
                    key={`${item.kind}:${item.path}`}
                    className="flex items-center justify-between gap-2 rounded-lg border border-white/5 bg-ink-950/50 px-2.5 py-1.5"
                  >
                    <span className="min-w-0">
                      <span className="block truncate font-mono text-[9.5px] text-slate-400">
                        {item.label}
                      </span>
                      <span className="block text-[8.5px] text-slate-600">
                        {item.paired
                          ? "Paired sidecar"
                          : item.kind === "projector"
                            ? "Vision projector"
                            : item.kind === "sidecar"
                              ? "MTP sidecar"
                              : "Companion head"}
                        {item.size_bytes ? ` · ${formatBytes(item.size_bytes)}` : ""}
                        {item.exists ? "" : " · missing"}
                      </span>
                    </span>
                    <button
                      type="button"
                      disabled={cleaningPath === item.path}
                      onClick={() => void unpairOrDelete(item)}
                      className="shrink-0 rounded-md border border-rose-400/20 bg-rose-500/5 px-1.5 py-0.5 text-[9px] text-rose-300 transition hover:bg-rose-500/10 disabled:opacity-40"
                    >
                      {cleaningPath === item.path ? (
                        <Loader2 className="h-3 w-3 animate-spin" />
                      ) : item.paired ? (
                        "Unpair"
                      ) : (
                        <span className="inline-flex items-center gap-1">
                          <Trash2 className="h-2.5 w-2.5" /> Delete
                        </span>
                      )}
                    </button>
                  </div>
                ))}
              </div>
            </section>
          ) : null}

          {check ? (
            <div
              className={cn(
                "space-y-1.5 rounded-xl border px-3 py-2.5 text-[10px] leading-4",
                check.ok
                  ? "border-emerald-400/20 bg-emerald-400/5 text-emerald-200/80"
                  : "border-rose-400/25 bg-rose-500/5 text-rose-200/90",
              )}
            >
              <p className="flex items-center gap-1.5 font-medium">
                {check.ok ? (
                  <Check className="h-3 w-3" />
                ) : (
                  <AlertTriangle className="h-3 w-3" />
                )}
                {check.ok ? "Bundle checks out" : "Bundle cannot launch"}
              </p>
              {check.errors.map((message) => (
                <p key={message}>• {message}</p>
              ))}
              {check.warnings.map((message) => (
                <p key={message} className="text-amber-200/80">
                  • {message}
                </p>
              ))}
            </div>
          ) : null}

          <div className="rounded-xl border border-white/5 bg-white/[0.02] p-3">
            <p className="label">Combined memory footprint</p>
            <div className="mt-2 grid grid-cols-2 gap-2 text-[10px] sm:grid-cols-4">
              <Footprint
                label="Main"
                value={formatBytes(pairing.main.byte_size)}
              />
              <Footprint
                label={isJanas ? "Projector" : "MMPROJ"}
                value={mmprojInfo ? formatBytes(mmprojInfo.byte_size) : "—"}
                accent={Boolean(mmprojInfo)}
              />
              {!isJanas ? (
                <>
                  <Footprint
                    label="Draft"
                    value={draftInfo ? formatBytes(draftInfo.byte_size) : "—"}
                    accent={Boolean(draftInfo)}
                  />
                  <Footprint
                    label="MTP head"
                    value={mtpInfo ? formatBytes(mtpBytes) : "—"}
                    accent={Boolean(mtpInfo)}
                  />
                  <Footprint
                    label={
                      loras.length ? `LoRA ×${loras.length}` : "LoRA"
                    }
                    value={loraBytes ? formatBytes(loraBytes) : "—"}
                    accent={loraBytes > 0}
                  />
                </>
              ) : (
                <Footprint
                  label="MTP head"
                  value={mtpInfo ? formatBytes(mtpBytes) : "—"}
                  accent={Boolean(mtpInfo)}
                />
              )}
            </div>
            <div className="mt-2 flex items-center justify-between border-t border-white/5 pt-2">
              <span className="text-[10px] text-slate-500">
                {isJanas
                  ? "Main + Janas projector + MTP"
                  : "Main + MMPROJ + Draft + MTP + LoRA"}
              </span>
              <span className="font-mono text-[11px] text-slate-200">
                {formatBytes(combined)}
              </span>
            </div>
            <p className="mt-1 text-[9px] leading-4 text-slate-600">
              About {formatBytes(pairing.estimated_ram_bytes)} system RAM with
              the KV cache and runtime headroom ·{" "}
              {formatBytes(pairing.estimated_vram_bytes)} VRAM if fully
              offloaded.
            </p>
          </div>
        </div>

        <div className="flex items-center justify-between gap-3 border-t border-white/5 bg-ink-850/60 px-5 py-3.5">
          <p className="text-[9.5px] text-slate-600">
            {isJanas
              ? "Use bundle sets the Janas model and its sidecars, then restarts janas-server."
              : "Activation sets the llama.cpp model, projector, draft, MTP head and LoRA adapters, then restarts the engine."}
          </p>
          <div className="flex items-center gap-2">
            <Button
              size="sm"
              variant="secondary"
              busy={testing}
              onClick={() => void testPair()}
              icon={
                testing ? (
                  <Loader2 className="h-3 w-3 animate-spin" />
                ) : (
                  <Link2 className="h-3 w-3" />
                )
              }
            >
              Test pair
            </Button>
            <Button
              size="sm"
              variant="primary"
              busy={using}
              onClick={() => void useBundle()}
              icon={<Check className="h-3.5 w-3.5" />}
            >
              Use bundle
            </Button>
          </div>
        </div>
      </div>
    </div>
  );
}

function RemoteAssetRow({
  path,
  quant,
  size,
  busy,
  downloaded,
  started,
  onDownload,
}: {
  path: string;
  quant: string;
  size: number;
  busy: boolean;
  downloaded: boolean;
  started: boolean;
  onDownload: () => void;
}) {
  return (
    <div className="flex items-center justify-between gap-2 rounded-lg border border-white/5 bg-ink-950/50 px-2 py-1.5">
      <span className="min-w-0 truncate font-mono text-[9.5px] text-slate-400">
        {path} · {quant} · {formatBytes(size)}
      </span>
      {downloaded ? (
        <span className="shrink-0 text-[9px] text-emerald-300/80">
          In library
        </span>
      ) : started ? (
        <span className="shrink-0 text-[9px] text-sky-300/80">Started</span>
      ) : (
        <Button
          size="sm"
          variant="secondary"
          busy={busy}
          onClick={onDownload}
          icon={<Download className="h-3 w-3" />}
        >
          Download
        </Button>
      )}
    </div>
  );
}

function Footprint({
  label,
  value,
  accent,
}: {
  label: string;
  value: string;
  accent?: boolean;
}) {
  return (
    <div className="rounded-lg border border-white/5 bg-ink-950/60 px-2.5 py-1.5">
      <p className="text-[8px] uppercase tracking-wider text-slate-600">
        {label}
      </p>
      <p
        className={cn(
          "mt-0.5 font-mono text-[10.5px]",
          accent ? "text-acid-300" : "text-slate-400",
        )}
      >
        {value}
      </p>
    </div>
  );
}

function RoleBadge({ role }: { role: GgufCompanionInfo["role"] }) {
  const label =
    role === "vision_main"
      ? "Vision model"
      : role === "mmproj"
        ? "Projector"
        : role === "draft_candidate"
          ? "Draft-sized"
          : role === "lora_adapter"
            ? "LoRA adapter"
            : "Text model";
  return (
    <span
      className={cn(
        "rounded border px-1.5 py-0.5 text-[8px] font-medium uppercase tracking-wider",
        role === "vision_main"
          ? "border-sky-400/25 bg-sky-400/10 text-sky-200"
          : role === "mmproj"
            ? "border-sky-400/20 bg-sky-400/5 text-sky-300/80"
            : role === "draft_candidate"
              ? "border-violet-400/20 bg-violet-400/5 text-violet-300/80"
              : role === "lora_adapter"
                ? "border-acid-400/20 bg-acid-400/5 text-acid-300/80"
                : "border-white/10 bg-white/5 text-slate-400",
      )}
    >
      {label}
    </span>
  );
}
