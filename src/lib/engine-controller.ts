import { api } from "./api";
import type {
  ActiveEngineInfo,
  AppSettings,
  EngineKind,
  EnginePreferences,
  EngineSnapshot,
} from "../types";

export const ENGINE_LABELS: Record<EngineKind, string> = {
  janas: "Janas",
  llama: "llama.cpp",
  remote: "Link",
};

export function engineLabel(
  kind: EngineKind | null | undefined,
  fallback = "No engine",
): string {
  return kind ? ENGINE_LABELS[kind] : fallback;
}

/** Label for the main engine control in the header, sidebar and chat notice. */
export function engineActionLabel(
  selected: EngineKind,
  running: boolean,
): string {
  if (selected === "remote") return running ? "Disconnect" : "Connect";
  return running ? "Stop engine" : "Start engine";
}

/**
 * The running launch that belongs to the selected engine, if any. A
 * cross-engine switch records the target before the old child exits, so a
 * snapshot counts only while its kind matches the selection. Null means there
 * is no launch to describe, and surfaces should use the configured model.
 */
export function selectedLaunch(
  selected: EngineKind,
  active: ActiveEngineInfo | null,
  snapshot: EngineSnapshot,
): ActiveEngineInfo | null {
  if (!active || active.kind !== selected) return null;
  // A Remote Link has no child process, so its snapshot keeps pid null while
  // it is connected; readiness is carried by the status instead.
  const running =
    selected === "remote"
      ? snapshot.status !== "disconnected"
      : snapshot.pid !== null;
  return running ? active : null;
}

/** The sampling block the Rust proxy forwards to either engine. Both engines
 * accept the OpenAI-compatible fields plus the integer `top_k`. */
export function samplingForRequest(preferences: EnginePreferences) {
  return {
    temperature: preferences.temperature,
    top_p: preferences.topP,
    top_k: Math.round(Math.min(100, Math.max(1, preferences.topK ?? 40))),
    min_p: preferences.minP,
    repeat_penalty: preferences.repeatPenalty,
  };
}

/** A drafter architecture that runs through its own `--spec-type` mode.
 * Mirrors `companions::draft_spec_type` in Rust. */
export function draftSpecType(
  architecture: string | null | undefined,
): string | null {
  switch ((architecture ?? "").trim().toLowerCase()) {
    case "dflash":
      return "draft-dflash";
    case "dflash2":
      return "draft-dflash2";
    case "eagle3":
      return "draft-eagle3";
    case "dspark":
      return "draft-dspark";
    case "lilicorr":
      return "draft-lilicorr";
    default:
      return null;
  }
}

/**
 * The `--spec-type` the adapter will launch. A file in the MTP head slot is
 * native MTP; a file in the draft slot keeps the drafter's own mode even when
 * Speculation is MTP, because llama.cpp exits if a drafter is sent as
 * `draft-mtp`.
 *
 * `mtpAvailable` mirrors the Rust launch guard: MTP mode with no head file is
 * only `draft-mtp` when the model carries built-in NextN layers or a sibling
 * `mtp-*.gguf` exists. Otherwise the launch falls back to no speculation.
 */
export function effectiveSpecType(
  mode: string,
  draftPath: string,
  mtpPath: string,
  draftMode?: string | null,
  mtpAvailable = true,
): string | null {
  if (mode === "off") return "none";
  if (draftPath.trim()) return draftMode ?? "draft-simple";
  if (mtpPath.trim()) return "draft-mtp";
  if (mode === "mtp") return mtpAvailable ? "draft-mtp" : null;
  return null;
}

/** Runtime flags surfaced in the panel. The authoritative mapping lives in
 * Rust; this preview keeps the UI honest about what will be launched. */
export function llamaRuntimePreview(
  settings: AppSettings,
  draftMode?: string | null,
): string[] {
  const args = [
    "--n-gpu-layers",
    settings.llama_gpu_layers < 0 ? "auto" : String(settings.llama_gpu_layers),
    "--ctx-size",
    String(settings.llama_ctx_size),
    "--cache-type-k",
    settings.llama_kv_cache_k,
    "--cache-type-v",
    settings.llama_kv_cache_v,
  ];
  if (settings.llama_flash_attn !== "auto") {
    args.push("--flash-attn", settings.llama_flash_attn);
  }
  if (settings.llama_mmproj_path.trim()) {
    args.push("--mmproj", settings.llama_mmproj_path.trim());
  }
  const draftModel =
    settings.llama_mtp_mode === "mtp"
      ? settings.llama_mtp_path.trim() || settings.llama_draft_path.trim()
      : settings.llama_draft_path.trim() || settings.llama_mtp_path.trim();
  const specType = effectiveSpecType(
    settings.llama_mtp_mode,
    settings.llama_draft_path,
    settings.llama_mtp_path,
    draftMode,
  );
  if (specType) args.push("--spec-type", specType);
  // Off disables speculation even when a draft model is still selected.
  if (draftModel && settings.llama_mtp_mode !== "off") {
    args.push("--spec-draft-model", draftModel);
    args.push("--spec-draft-n-max", String(settings.llama_draft_max ?? 8));
    if ((settings.llama_draft_min ?? 0) > 0) {
      args.push("--spec-draft-n-min", String(settings.llama_draft_min));
    }
    if (
      settings.llama_draft_p_min != null &&
      settings.llama_draft_p_min > 0 &&
      settings.llama_draft_p_min < 1
    ) {
      args.push("--spec-draft-p-min", settings.llama_draft_p_min.toFixed(2));
    }
    if (settings.llama_drafts_on === "cpu") {
      args.push("--spec-draft-device", "none");
    } else if (settings.llama_drafts_on === "gpu") {
      args.push("--spec-draft-ngl", "all");
    }
  }
  if (settings.llama_direct_cpu_moe) {
    args.push(
      "--cpu-moe",
      "--moe-cache-mib",
      "2048",
      "--moe-cache-cpu-share",
      "1.0",
    );
    if (settings.llama_cpu_threads > 0) {
      args.push("--threads", String(settings.llama_cpu_threads));
    }
  }
  return args;
}

export const engineController = {
  current: (): Promise<ActiveEngineInfo | null> => api.getActiveEngine(),
  currentStatus: (): Promise<EngineSnapshot> => api.getEngineStatus(),
  stop: (): Promise<void> => api.stopEngine(),
  switchTo: (kind: EngineKind | "none"): Promise<EngineSnapshot> =>
    api.switchEngine(kind),
  installBinary: (kind: EngineKind, downloadUrl: string) =>
    api.downloadAndExtractBinary(kind, downloadUrl),
  rollbackBinary: (kind: EngineKind) => api.rollbackBinary(kind),
  probeManaged: (kind: EngineKind) => api.probeManagedBinary(kind),
};
