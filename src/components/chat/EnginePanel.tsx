import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ask } from "@tauri-apps/plugin-dialog";
import {
  Activity,
  AlertTriangle,
  Bot,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Cpu,
  FolderOpen,
  HardDrive,
  Layers,
  Link2,
  Loader2,
  MemoryStick,
  Pencil,
  Play,
  Plus,
  Save,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Trash2,
  X,
  Zap,
} from "lucide-react";

import { api } from "../../lib/api";
import { cn } from "../../lib/cn";
import {
  draftSpecType,
  effectiveSpecType,
} from "../../lib/engine-controller";
import {
  basename,
  errorMessage,
  formatBytes,
  janasKvLabel,
} from "../../lib/format";
import {
  isSamplingKey,
  profileMaxTokens,
  profileSampling,
  SAMPLING_KEYS,
} from "../../lib/modelSampling";
import {
  compressionPreset,
  IMAGE_COMPRESSION_PRESETS,
} from "../../lib/imagePrep";
import {
  adapterWarningView,
  fallbackLabel,
} from "../../lib/llamaHardening";
import { activeRemoteProfile } from "../../lib/remoteLink";
import { shortcutLabel } from "../../lib/shortcuts";
import { useBackendCapabilities } from "../../hooks/useBackendCapabilities";
import {
  SAMPLING_PARAMETERS,
  supportsLiveLora,
} from "../../lib/backendCapabilities";
import type {
  ActiveEngineInfo,
  AdapterWarningEvent,
  AgentPreferences,
  AppSettings,
  ChatUsage,
  EngineKind,
  EnginePreferences,
  EngineStatus,
  EngineTelemetry,
  CompanionPairing,
  LoraAttachment,
  ModelPresetResult,
  ModelProfile,
  Persona,
  SamplingOverrides,
} from "../../types";
import { Slider } from "../ui/Slider";
import { GpuOffloadControl } from "../ui/GpuOffloadControl";
import { EngineStatusPill } from "../ui/EngineStatusPill";
import { Toggle } from "../ui/Toggle";
import { TokenTicker } from "./TokenTicker";
import { JanasCalibrationCard } from "./JanasCalibrationCard";
import { LinkConnectionCard } from "./LinkConnectionCard";

interface EnginePanelProps {
  collapsed: boolean;
  onToggle: () => void;
  preferences: EnginePreferences;
  /** The global values the profile overrides layer on top of. */
  globalPreferences: EnginePreferences;
  onUpdate: <K extends keyof EnginePreferences>(
    key: K,
    value: EnginePreferences[K],
  ) => void;
  settings: AppSettings | null;
  activeEngine: EngineKind | null;
  /** Metadata for the running engine, including a connected Remote Link. */
  activeInfo?: ActiveEngineInfo | null;
  engineTelemetry: EngineTelemetry | null;
  engineRunning: boolean;
  engineBusy: boolean;
  engineStatus: EngineStatus;
  /** The active engine is Janas, has a process and is Ready. */
  janasCalibrationReady: boolean;
  /** The active Janas build advertises `--calibrate`. */
  janasCalibrationSupported: boolean;
  /** Adapter defaults, GPU fallbacks and auto-rollbacks raised by the backend. */
  adapterWarning: AdapterWarningEvent | null;
  onDismissAdapterWarning: () => void;
  onOpenEngineSetup: () => void;
  /** Open the Model Library so a bundle's LoRA adapters can be paired. */
  onOpenModelLibrary: () => void;
  onSwitchEngine: (engine: EngineKind) => Promise<void>;
  /** Stop the running engine; Link mode uses it for Disconnect. */
  onStopEngine?: () => Promise<void>;
  onApplyEngineSettings: (patch: Partial<AppSettings>) => Promise<void>;
  /** Adopt a full settings document a command already persisted. */
  onAdoptSettings: (next: AppSettings) => void;
  /** Sampling overrides from the active model's profile; null means none. */
  samplingOverrides: SamplingOverrides | null;
  onSamplingOverridesChange: (next: SamplingOverrides | null) => void;
  /** Copy the effective sampling values into the global defaults. */
  onPromoteGlobalSampling: () => void;
  /** Re-read settings.json after a command wrote it outside the UI queue. */
  onRefreshSettings: () => Promise<void>;
  onRestartEngine: () => Promise<void>;
  onReset: (runtime: Partial<AppSettings>) => Promise<void>;
  agentPreferences: AgentPreferences;
  onAgentUpdate: <K extends keyof AgentPreferences>(
    key: K,
    value: AgentPreferences[K],
  ) => void;
  onPickWorkspace: () => Promise<void>;
  onClearWorkspace: () => void;
  workspaceLocked: boolean;
  systemPrompt: string;
  onSystemPromptChange: (value: string) => void;
  explicitArtifactTags: boolean;
  onExplicitArtifactTagsChange: (value: boolean) => void;
  usingDefaultPrompt: boolean;
  onUseDefaultPrompt: () => void;
  onMakeDefaultPrompt: () => void;
  personas: Persona[];
  onAddPersona: (name: string, prompt: string) => Persona | null;
  onUpdatePersona: (id: string, name: string, prompt: string) => Persona | null;
  onDeletePersona: (id: string) => void;
  workspaceRoot: string;
  approvalRulesVersion: number;
  usage: ChatUsage | null;
  elapsedMs: number | null;
  firstTokenMs: number | null;
  liveBytes: number;
  streaming: boolean;
  startedAtMs: number | null;
}

/** The persona form is either closed (null) or adding (id null) or editing one. */
interface PersonaDraft {
  id: string | null;
  name: string;
  prompt: string;
}

interface EngineForm {
  ctx_size: number;
  parallel_slots: number;
  cache_gib: number;
  mtp_mode: string;
  mtp_path: string;
  draft_path: string;
  prompt_on: string;
  reply_on: string;
  drafts_on: string;
  think: string;
  npu_int8: boolean;
  engine_mode: string;
  janas_attention: string;
  janas_kv_cache: string;
  llama_gpu_layers: number;
  llama_ctx_size: number;
  llama_mmproj_path: string;
  llama_loras: LoraAttachment[];
  llama_mtp_mode: string;
  llama_mtp_path: string;
  llama_draft_path: string;
  llama_draft_max: number;
  llama_draft_min: number;
  llama_draft_p_min: number;
  llama_drafts_on: string;
  llama_flash_attn: string;
  llama_kv_cache_k: string;
  llama_kv_cache_v: string;
  llama_direct_cpu_moe: boolean;
  llama_cpu_threads: number;
  llama_extra_args: string;
  janas_cache_dir: string;
}

function formFrom(settings: AppSettings | null): EngineForm {
  return {
    ctx_size: settings?.ctx_size ?? 16384,
    parallel_slots: settings?.parallel_slots ?? 1,
    cache_gib: settings?.cache_gib ?? 0,
    mtp_mode: settings?.mtp_mode ?? "auto",
    mtp_path: settings?.mtp_path ?? "",
    draft_path: settings?.draft_path ?? "",
    prompt_on: settings?.prompt_on ?? "auto",
    reply_on: settings?.reply_on ?? "auto",
    drafts_on: settings?.drafts_on ?? "auto",
    think: settings?.think ?? "auto",
    npu_int8: settings?.npu_int8 ?? false,
    engine_mode: settings?.engine_mode ?? "auto",
    janas_attention: settings?.janas_attention ?? "auto",
    janas_kv_cache: settings?.janas_kv_cache ?? "auto",
    llama_gpu_layers: settings?.llama_gpu_layers ?? -1,
    llama_ctx_size: settings?.llama_ctx_size ?? 16384,
    llama_mmproj_path: settings?.llama_mmproj_path ?? "",
    llama_loras: settings?.llama_loras ?? [],
    llama_mtp_mode: settings?.llama_mtp_mode ?? "auto",
    llama_mtp_path: settings?.llama_mtp_path ?? "",
    llama_draft_path: settings?.llama_draft_path ?? "",
    llama_draft_max: settings?.llama_draft_max ?? 8,
    llama_draft_min: settings?.llama_draft_min ?? 0,
    llama_draft_p_min: settings?.llama_draft_p_min ?? 0.75,
    llama_drafts_on: settings?.llama_drafts_on ?? "auto",
    llama_flash_attn: settings?.llama_flash_attn ?? "auto",
    llama_kv_cache_k: settings?.llama_kv_cache_k ?? "f16",
    llama_kv_cache_v: settings?.llama_kv_cache_v ?? "f16",
    llama_direct_cpu_moe: settings?.llama_direct_cpu_moe ?? false,
    llama_cpu_threads: settings?.llama_cpu_threads ?? 0,
    llama_extra_args: settings?.llama_extra_args ?? "",
    janas_cache_dir: settings?.janas_cache_dir ?? "",
  };
}

export function EnginePanel({
  collapsed,
  onToggle,
  preferences,
  globalPreferences,
  onUpdate,
  settings,
  activeEngine,
  activeInfo = null,
  engineTelemetry,
  engineRunning,
  engineBusy,
  engineStatus,
  janasCalibrationReady,
  janasCalibrationSupported,
  adapterWarning,
  onDismissAdapterWarning,
  onOpenEngineSetup,
  onOpenModelLibrary,
  onSwitchEngine,
  onStopEngine,
  onApplyEngineSettings,
  onAdoptSettings,
  samplingOverrides,
  onSamplingOverridesChange,
  onPromoteGlobalSampling,
  onRefreshSettings,
  onRestartEngine,
  onReset,
  agentPreferences,
  onAgentUpdate,
  onPickWorkspace,
  onClearWorkspace,
  workspaceLocked,
  systemPrompt,
  onSystemPromptChange,
  explicitArtifactTags,
  onExplicitArtifactTagsChange,
  usingDefaultPrompt,
  onUseDefaultPrompt,
  onMakeDefaultPrompt,
  personas,
  onAddPersona,
  onUpdatePersona,
  onDeletePersona,
  workspaceRoot,
  approvalRulesVersion,
  usage,
  elapsedMs,
  firstTokenMs,
  liveBytes,
  streaming,
  startedAtMs,
}: EnginePanelProps) {
  const [form, setForm] = useState<EngineForm>(() => formFrom(settings));
  const [saving, setSaving] = useState(false);
  const [saved, setSaved] = useState(false);
  const [resetting, setResetting] = useState(false);
  const [tuning, setTuning] = useState(false);
  const [tuneNotice, setTuneNotice] = useState<string | null>(null);
  const [tuneSwitch, setTuneSwitch] = useState(false);
  const [personaId, setPersonaId] = useState("");
  const [personaDraft, setPersonaDraft] = useState<PersonaDraft | null>(null);
  // The saved settings profile for the active model. `null` means the model
  // uses the global values.
  const [profile, setProfile] = useState<ModelProfile | null>(null);
  const [profileBusy, setProfileBusy] = useState(false);
  const [profileDirty, setProfileDirty] = useState(false);
  // A sampling edit belongs to the profile only when the model has one.
  const [samplingDirty, setSamplingDirty] = useState(false);
  const [profileNotice, setProfileNotice] = useState<string | null>(null);
  // Named variants for the active model, such as "fast" or "long context".
  const [presetNames, setPresetNames] = useState<string[]>([]);
  const [activePreset, setActivePreset] = useState<string | null>(null);
  const [presetDraft, setPresetDraft] = useState("");
  const [presetBusy, setPresetBusy] = useState(false);
  // The last edit that is waiting for the debounce to save it.
  const pendingProfile = useRef<ModelProfile | null>(null);
  const pendingTimer = useRef<number | null>(null);
  // The saved profile this editing session started from. Auto-save edits the
  // live profile, so "Save as preset" uses this snapshot to restore the source
  // when the user forks a new preset from it.
  const sourcePreset = useRef<string | null>(null);
  const sourceProfile = useRef<ModelProfile | null>(null);
  // The picker keeps its own selection, so a persona stays editable after the
  // chat prompt has been changed away from its text.
  const selectedPersona = personas.find((persona) => persona.id === personaId);

  useEffect(() => {
    setForm(formFrom(settings));
  }, [settings]);

  const dirty = useMemo(() => {
    if (!settings) return false;
    const current = formFrom(settings);
    return (Object.keys(current) as Array<keyof EngineForm>).some(
      (key) => current[key] !== form[key],
    );
  }, [form, settings]);

  // The selected engine decides which runtime controls exist at all. With no
  // child running the panel follows the last selection, so a stopped llama.cpp
  // keeps showing llama.cpp settings instead of falling back to Janas. The
  // other engine's values stay in `form` (and in settings.json) untouched, so a
  // switch never discards them; only the visible subtree changes.
  const isRemote = activeEngine === "remote";
  const isLlama = activeEngine === "llama";
  // Link mode has no local model profile; keep the path empty so the profile
  // loads and debounced saves stay idle.
  const activeModelPath = (
    isRemote
      ? ""
      : isLlama
        ? (settings?.llama_model_path ?? "")
        : (settings?.model_path ?? "")
  ).trim();
  const activeModelName = activeModelPath
    ? basename(activeModelPath)
    : "No model selected";
  // Badge a sampling slider only when the model's profile sets a value that is
  // different from the global default. A value equal to the global adds no
  // information, and a null (Unlimited) counts only when the global differs.
  const differsFromGlobal = (key: keyof SamplingOverrides) => {
    const value = samplingOverrides?.[key];
    return value !== undefined && value !== globalPreferences[key];
  };
  const profileOverrideCount = SAMPLING_KEYS.filter(differsFromGlobal).length;
  const overrideBadge = (key: keyof SamplingOverrides) =>
    differsFromGlobal(key) ? "from profile" : undefined;
  const overrideTitle =
    "This model's profile sets a different value. Clear the profile to use the global value again.";

  /** A sampling edit belongs to the model's profile when it has one. The
   * chat view owns the merge with the global values. */
  const updateSampling = <K extends keyof EnginePreferences>(
    key: K,
    value: EnginePreferences[K],
  ) => {
    if (profile !== null && isSamplingKey(key)) setSamplingDirty(true);
    onUpdate(key, value);
  };

  // Load the profile status for the bar. The backend already applied its
  // engine and companion values when the model was selected.
  useEffect(() => {
    setProfile(null);
    setProfileNotice(null);
    setProfileDirty(false);
    setSamplingDirty(false);
    setPresetNames([]);
    setActivePreset(null);
    setPresetDraft("");
    sourcePreset.current = null;
    sourceProfile.current = null;
    if (!activeModelPath) return;
    let cancelled = false;
    void Promise.all([
      api.getModelProfile(activeModelPath).catch(() => null),
      api
        .listModelPresets(activeModelPath)
        .catch(() => ({ names: [], active: null })),
    ]).then(([found, state]) => {
      if (cancelled) return;
      sourcePreset.current = state.active;
      sourceProfile.current = found ?? null;
      setProfile(found ?? null);
      setPresetNames(state.names);
      setActivePreset(state.active);
    });
    return () => {
      cancelled = true;
    };
  }, [activeModelPath]);

  /** Build the profile payload from the current form and sampling values. */
  const buildProfile = useCallback(
    (path: string, captureEffectiveSampling = false): ModelProfile => {
      const gguf = path.toLowerCase().endsWith(".gguf");
      // A named preset must carry the sampler values the user sees. The
      // automatic save keeps null = "global value" instead.
      const sampling = captureEffectiveSampling
        ? {
            temperature: preferences.temperature,
            topP: preferences.topP,
            topK: preferences.topK,
            minP: preferences.minP,
            repeatPenalty: preferences.repeatPenalty,
            maxTokens: preferences.maxTokens,
          }
        : samplingOverrides;
      return {
        model_path: path,
        updated_at: Date.now(),
        preferred_engine: gguf ? "llama" : "janas",
        n_gpu_layers: gguf ? String(form.llama_gpu_layers) : null,
        ctx_size: gguf ? form.llama_ctx_size : null,
        parallel_slots: form.parallel_slots,
        flash_attn: gguf ? form.llama_flash_attn : null,
        cache_type_k: gguf ? form.llama_kv_cache_k : null,
        cache_type_v: gguf ? form.llama_kv_cache_v : null,
        direct_cpu_moe: gguf ? form.llama_direct_cpu_moe : null,
        max_cpu_moe_threads: gguf ? form.llama_cpu_threads : null,
        extra_llama_args: gguf ? form.llama_extra_args : null,
        janas_ctx: gguf ? null : form.ctx_size,
        janas_attn: gguf ? null : form.janas_attention,
        janas_kv: gguf ? null : form.janas_kv_cache,
        janas_ssd_streaming: gguf ? null : form.cache_gib > 0,
        janas_cache_gib: gguf ? null : form.cache_gib,
        janas_extra_args: gguf ? null : (settings?.extra_args ?? ""),
        temperature: sampling?.temperature ?? null,
        top_p: sampling?.topP ?? null,
        top_k: sampling?.topK ?? null,
        repeat_penalty: sampling?.repeatPenalty ?? null,
        min_p: sampling?.minP ?? null,
        max_tokens: profileMaxTokens(sampling),
        mmproj_path: gguf ? form.llama_mmproj_path : null,
        draft_model_path: gguf
          ? form.llama_draft_path
          : (settings?.draft_path ?? ""),
        lora_adapters: gguf ? form.llama_loras : null,
      };
    },
    [form, preferences, samplingOverrides, settings],
  );

  // Debounced write: a slider drag or a typed context size updates the model's
  // profile once the user stops moving.
  useEffect(() => {
    if (!activeModelPath || profileBusy) return;
    // A sampling edit is saved to the profile only when the model has one;
    // otherwise the chat view already wrote it to the global values.
    if (!profileDirty && !(samplingDirty && profile !== null)) return;
    const next = buildProfile(activeModelPath);
    // Keep the last unsaved profile, so a model switch flushes it.
    pendingProfile.current = next;
    const timer = window.setTimeout(() => {
      if (pendingTimer.current === timer) pendingTimer.current = null;
      setProfileDirty(false);
      setSamplingDirty(false);
      pendingProfile.current = null;
      void (async () => {
        // Save the profile first: when this is the model's first profile, the
        // backend remembers the pre-edit settings as the global baseline for
        // untuned models. The edited settings are written after that.
        try {
          await api.saveModelProfile(next);
          setProfile(next);
          // A model that had no profile now has one, so later sampling edits
          // belong to it. The values themselves still come from the globals.
          if (samplingOverrides === null) onSamplingOverridesChange({});
        } catch (err) {
          setProfileNotice(`Could not save the profile: ${errorMessage(err)}`);
        }
        try {
          await onApplyEngineSettings(form);
        } catch {
          // Settings stay in the panel; the next edit retries.
        }
      })();
    }, 700);
    pendingTimer.current = timer;
    return () => {
      window.clearTimeout(timer);
      if (pendingTimer.current === timer) pendingTimer.current = null;
    };
  }, [
    activeModelPath,
    buildProfile,
    form,
    onApplyEngineSettings,
    onSamplingOverridesChange,
    profile,
    profileBusy,
    profileDirty,
    samplingDirty,
    samplingOverrides,
  ]);

  // A model switch must not drop the last 700 ms of edits. Save the pending
  // profile to the model that owned it before the next model loads.
  useEffect(() => {
    return () => {
      const pending = pendingProfile.current;
      if (!pending) return;
      pendingProfile.current = null;
      void api.saveModelProfile(pending).catch(() => undefined);
    };
  }, [activeModelPath]);

  const capabilities = useBackendCapabilities(
    `${activeEngine ?? "none"}:${engineStatus}`,
  );
  const hiddenParameters = SAMPLING_PARAMETERS.filter(
    (parameter) => capabilities[parameter.key] === false,
  );
  const adapterNotice =
    adapterWarning && adapterWarning.engine === activeEngine
      ? adapterWarningView(adapterWarning)
      : null;
  const fallbackStep =
    adapterNotice?.kind === "fallback" ? (adapterWarning?.step ?? null) : null;

  if (collapsed) {
    return (
      <aside className="flex w-10 shrink-0 flex-col items-center gap-3 border-l border-white/5 bg-ink-900/40 py-3">
        <button
          type="button"
          onClick={onToggle}
          className="rounded-lg p-1.5 text-slate-500 transition hover:bg-white/5 hover:text-slate-200"
          title={`Expand engine settings (${shortcutLabel("toggle-engine")})`}
          aria-label="Expand engine settings"
        >
          <ChevronLeft className="h-4 w-4" />
        </button>
        <SlidersHorizontal className="h-4 w-4 text-slate-600" />
        <span className="mt-1 text-[8px] uppercase tracking-[0.2em] text-slate-600 [writing-mode:vertical-rl]">
          engine settings
        </span>
      </aside>
    );
  }

  const update = <K extends keyof EngineForm>(key: K, value: EngineForm[K]) => {
    setProfileDirty(true);
    setForm((previous) => ({ ...previous, [key]: value }));
  };

  const apply = async () => {
    if (!settings) return;
    setSaving(true);
    try {
      // An explicit save also stores this model's profile, so the values come
      // back the next time the model is selected. The profile goes first, so
      // its creation keeps the pre-edit values as the global baseline.
      if (activeModelPath) {
        const next = buildProfile(activeModelPath);
        try {
          await api.saveModelProfile(next);
          setProfile(next);
          // Apply runtime commits the edits to the selected profile, so a
          // later new preset restores this saved version.
          sourcePreset.current = activePreset;
          sourceProfile.current = next;
          if (samplingOverrides === null) onSamplingOverridesChange({});
        } catch (err) {
          setProfileNotice(`Could not save the profile: ${errorMessage(err)}`);
        }
        setProfileDirty(false);
        setSamplingDirty(false);
      }
      await onApplyEngineSettings(form);
      setSaved(true);
      window.setTimeout(() => setSaved(false), 2_000);
    } finally {
      setSaving(false);
    }
  };

  /** Drop an edit that has not been saved yet. A preset action owns the
   * values from here on, so a late debounce cannot recreate or overwrite it. */
  const cancelPendingProfile = () => {
    if (pendingTimer.current !== null) {
      window.clearTimeout(pendingTimer.current);
      pendingTimer.current = null;
    }
    pendingProfile.current = null;
  };

  /** Put a preset command's answer on screen and in the profile bar. */
  const adoptPreset = (result: ModelPresetResult) => {
    onAdoptSettings(result.settings);
    setForm(formFrom(result.settings));
    sourcePreset.current = result.active;
    sourceProfile.current = result.profile;
    setProfile(result.profile);
    setPresetNames(result.names);
    setActivePreset(result.active);
    setPresetDraft("");
    setProfileDirty(false);
    setSamplingDirty(false);
    onSamplingOverridesChange(profileSampling(result.profile));
    const restart = engineRunning
      ? " Restart the engine to use its engine values."
      : "";
    setProfileNotice(
      result.active
        ? `Using the "${result.active}" profile.${restart}`
        : `Using the model's default profile.${restart}`,
    );
  };

  const selectPreset = async (name: string | null) => {
    if (!activeModelPath || presetBusy) return;
    cancelPendingProfile();
    setPresetBusy(true);
    try {
      adoptPreset(await api.activateModelPreset(activeModelPath, name));
    } catch (err) {
      setProfileNotice(errorMessage(err));
    } finally {
      setPresetBusy(false);
    }
  };

  const savePreset = async () => {
    if (!activeModelPath || presetBusy) return;
    const name = presetDraft.trim();
    if (!name) return;
    cancelPendingProfile();
    setPresetBusy(true);
    try {
      adoptPreset(
        await api.saveModelPreset(
          activeModelPath,
          name,
          buildProfile(activeModelPath, true),
          {
            name: sourcePreset.current,
            profile: sourceProfile.current,
          },
        ),
      );
    } catch (err) {
      setProfileNotice(errorMessage(err));
    } finally {
      setPresetBusy(false);
    }
  };

  const deletePreset = async () => {
    if (!activeModelPath || !activePreset || presetBusy) return;
    const confirmed = await ask(
      `Delete the "${activePreset}" profile for ${activeModelName}?`,
      { title: "Delete profile", kind: "warning" },
    );
    if (!confirmed) return;
    cancelPendingProfile();
    setPresetBusy(true);
    try {
      adoptPreset(await api.deleteModelPreset(activeModelPath, activePreset));
    } catch (err) {
      setProfileNotice(errorMessage(err));
    } finally {
      setPresetBusy(false);
    }
  };

  const resetProfile = async () => {
    if (!activeModelPath || profileBusy) return;
    const hadProfile = profile !== null;
    const confirmed = await ask(
      hadProfile
        ? `Reset the saved profile for ${activeModelName}?\n\nIts engine and sampling settings go back to the global defaults. This cannot be undone.`
        : `Restore the global defaults for ${activeModelName}?\n\nIt has no saved profile. Its engine settings go back to the global defaults.`,
      { title: "Reset to defaults", kind: "warning" },
    );
    if (!confirmed) return;
    cancelPendingProfile();
    setProfileBusy(true);
    setProfileNotice(null);
    try {
      const next = await api.resetModelProfile(activeModelPath);
      onAdoptSettings(next);
      setForm(formFrom(next));
      setProfile(null);
      sourcePreset.current = null;
      sourceProfile.current = null;
      setProfileDirty(false);
      setSamplingDirty(false);
      // Drop the profile's sampling layer, so the global values show again.
      onSamplingOverridesChange(null);
      setPresetNames([]);
      setActivePreset(null);
      setPresetDraft("");
      setProfileNotice(
        hadProfile
          ? "Profile cleared. This model uses the global defaults."
          : "Global defaults restored.",
      );
    } catch (err) {
      setProfileNotice(errorMessage(err));
    } finally {
      setProfileBusy(false);
    }
  };

  const promoteProfile = async () => {
    if (!activeModelPath || profileBusy) return;
    setProfileBusy(true);
    setProfileNotice(null);
    try {
      const next = await api.saveGlobalDefaultProfile(activeModelPath);
      onAdoptSettings(next);
      // The tuned sampling values become the global baseline too.
      onPromoteGlobalSampling();
      setProfileNotice(
        "Saved as the global default. New models and Reset to Defaults use these values.",
      );
    } catch (err) {
      setProfileNotice(errorMessage(err));
    } finally {
      setProfileBusy(false);
    }
  };

  const reset = async () => {
    if (!settings || resetting) return;
    const defaults = formFrom(null);
    setResetting(true);
    setForm(defaults);
    try {
      await onReset(defaults);
    } finally {
      setResetting(false);
    }
  };

  /**
   * One click: measure the active model against this machine and set the
   * context, Flash Attention and GPU offload it can actually sustain. Offload
   * stays on Auto so llama.cpp's own fitting is not disabled. A MoE GGUF that
   * does not fit in VRAM gets Direct CPU MoE with its threads set to the
   * physical P-cores. A model above system RAM is left untouched and the
   * notice offers Janas instead.
   */
  const autoTune = async () => {
    if (!settings || tuning) return;
    const modelPath =
      activeEngine === "llama" ? settings.llama_model_path : settings.model_path;
    setTuning(true);
    setTuneNotice(null);
    setTuneSwitch(false);
    try {
      const result = await api.autoTuneForModel(modelPath || null);
      setForm(formFrom(result.settings));
      setTuneNotice(result.notice);
      setTuneSwitch(result.requires_engine_switch);
      await onApplyEngineSettings(result.settings);
    } catch (err) {
      setTuneNotice(errorMessage(err));
    } finally {
      setTuning(false);
    }
  };

  return (
    <aside className="flex w-[320px] shrink-0 flex-col border-l border-white/5 bg-ink-900/40">
      <div className="flex h-12 shrink-0 items-center gap-2 border-b border-white/5 px-4">
        <SlidersHorizontal className="h-3.5 w-3.5 text-slate-500" />
        <span className="text-[11px] font-semibold uppercase tracking-[0.14em] text-slate-300">
          Engine settings
        </span>
        <button
          type="button"
          onClick={() => void reset()}
          disabled={resetting}
          className="ml-auto rounded-lg p-1 text-slate-500 transition hover:bg-rose-500/10 hover:text-rose-300 disabled:opacity-40"
          aria-label="Reset engine settings and clear the system prompt"
          title="Reset sampling, context and runtime settings, and clear the system prompt"
        >
          {resetting ? (
            <Loader2 className="h-3.5 w-3.5 animate-spin" />
          ) : (
            <Trash2 className="h-3.5 w-3.5" />
          )}
        </button>
        <button
          type="button"
          onClick={onToggle}
          className="rounded-lg p-1 text-slate-500 transition hover:bg-white/5 hover:text-slate-200"
          title={`Collapse engine settings (${shortcutLabel("toggle-engine")})`}
          aria-label="Collapse engine settings"
        >
          <ChevronRight className="h-3.5 w-3.5" />
        </button>
      </div>

      <div className="min-h-0 flex-1 space-y-5 overflow-y-auto px-4 py-4">
        {adapterNotice ? (
          <div
            className={cn(
              "rounded-xl border px-3 py-2.5",
              adapterNotice.kind === "auto-rollback"
                ? "border-rose-400/25 bg-rose-500/5"
                : "border-amber-400/20 bg-amber-400/5",
            )}
            role="status"
          >
            <div className="flex items-start gap-2">
              <AlertTriangle
                className={cn(
                  "mt-0.5 h-3.5 w-3.5 shrink-0",
                  adapterNotice.kind === "auto-rollback"
                    ? "text-rose-300"
                    : "text-amber-300",
                )}
              />
              <div className="min-w-0 flex-1">
                <p
                  className={cn(
                    "text-[10.5px] font-medium",
                    adapterNotice.kind === "auto-rollback"
                      ? "text-rose-200"
                      : "text-amber-200",
                  )}
                >
                  {adapterNotice.title}
                </p>
                <p className="mt-1 text-[9.5px] leading-4 text-slate-400">
                  {adapterNotice.detail}
                </p>
                {adapterNotice.hint ? (
                  <p className="mt-1 text-[9px] leading-4 text-slate-600">
                    {adapterNotice.hint}
                  </p>
                ) : null}
                {adapterNotice.showSettings ? (
                  <button
                    type="button"
                    onClick={onOpenEngineSetup}
                    className="mt-1.5 text-[9px] font-medium text-acid-300 underline-offset-2 transition hover:underline"
                  >
                    Open Automatic engine setup
                  </button>
                ) : null}
              </div>
              {adapterNotice.dismissible ? (
                <button
                  type="button"
                  onClick={onDismissAdapterWarning}
                  aria-label="Dismiss engine warning"
                  className="rounded p-0.5 text-slate-500 transition hover:bg-white/5 hover:text-slate-200"
                >
                  <X className="h-3 w-3" />
                </button>
              ) : null}
            </div>
          </div>
        ) : null}

        <TokenTicker
          usage={usage}
          elapsedMs={elapsedMs}
          firstTokenMs={firstTokenMs}
          liveBytes={liveBytes}
          streaming={streaming}
          startedAtMs={startedAtMs}
        />

        {/* Per-model profile: what this model remembers. */}
        {!isRemote ? (
        <section className="space-y-1.5">
          <SectionTitle>Model profile</SectionTitle>
          <div className="rounded-xl border border-white/[0.06] bg-white/[0.02] px-2.5 py-2">
            <div className="flex items-center gap-1.5">
              {profile ? (
                <ShieldCheck className="h-3 w-3 shrink-0 text-sky-300" />
              ) : (
                <Sparkles className="h-3 w-3 shrink-0 text-slate-500" />
              )}
              <span
                className={cn(
                  "min-w-0 flex-1 truncate text-[10.5px] font-medium",
                  profile ? "text-sky-200" : "text-slate-300",
                )}
                title={
                  profile
                    ? `Last updated ${new Date(
                        profile.updated_at,
                      ).toLocaleString()}`
                    : "This model uses the global engine, sampling and companion settings."
                }
              >
                {activePreset
                  ? `Profile: ${activePreset}`
                  : profile
                    ? "Custom Profile Active"
                    : "Using Global Defaults"}
              </span>
            </div>
            <p
              className="mt-0.5 truncate text-[9px] text-slate-600"
              title={activeModelPath || undefined}
            >
              {activeModelPath
                ? activeModelName
                : "Select a model to start a profile"}
            </p>
            {activeModelPath ? (
              <div className="mt-1.5 space-y-1">
                <div className="flex items-center gap-1">
                  <select
                    value={activePreset ?? ""}
                    onChange={(event) =>
                      void selectPreset(event.target.value || null)
                    }
                    disabled={presetBusy}
                    className="field min-w-0 flex-1 !py-1 text-[10px]"
                    aria-label="Model profile preset"
                  >
                    <option value="">Default</option>
                    {presetNames.map((name) => (
                      <option key={name} value={name}>
                        {name}
                      </option>
                    ))}
                  </select>
                  {activePreset ? (
                    <button
                      type="button"
                      onClick={() => void deletePreset()}
                      disabled={presetBusy}
                      className="rounded-md border border-white/10 bg-white/5 p-1 text-slate-400 transition hover:bg-rose-500/10 hover:text-rose-300 disabled:opacity-40"
                      aria-label="Delete this profile preset"
                      title="Delete this preset"
                    >
                      <Trash2 className="h-2.5 w-2.5" />
                    </button>
                  ) : null}
                </div>
                <div className="flex items-center gap-1">
                  <input
                    value={presetDraft}
                    onChange={(event) => setPresetDraft(event.target.value)}
                    onKeyDown={(event) => {
                      if (event.key === "Enter") void savePreset();
                    }}
                    maxLength={40}
                    placeholder="New preset name"
                    aria-label="New preset name"
                    className="field min-w-0 flex-1 !py-1 text-[10px]"
                  />
                  <button
                    type="button"
                    onClick={() => void savePreset()}
                    disabled={presetBusy || !presetDraft.trim()}
                    className="rounded-md border border-white/10 bg-white/5 px-1.5 py-1 text-[9px] text-slate-300 transition hover:bg-white/10 disabled:opacity-40"
                    title="Save the current values under this name"
                  >
                    Save as preset
                  </button>
                </div>
              </div>
            ) : null}
            <div className="mt-1.5 flex flex-wrap items-center gap-1">
              <button
                type="button"
                onClick={() => void resetProfile()}
                disabled={profileBusy || !activeModelPath}
                className="inline-flex items-center gap-1 rounded-md border border-white/10 bg-white/5 px-1.5 py-0.5 text-[9px] text-slate-300 transition hover:bg-white/10 disabled:cursor-not-allowed disabled:opacity-40"
                title={
                  profile
                    ? "Delete this model's profile and restore the global defaults"
                    : "Restore the global defaults for this model"
                }
              >
                {profileBusy ? (
                  <Loader2 className="h-2.5 w-2.5 animate-spin" />
                ) : (
                  <Trash2 className="h-2.5 w-2.5" />
                )}
                Reset to Defaults
              </button>
              <button
                type="button"
                onClick={() => void promoteProfile()}
                disabled={!activeModelPath || profileBusy}
                className="inline-flex items-center gap-1 rounded-md border border-acid-400/20 bg-acid-400/5 px-1.5 py-0.5 text-[9px] text-acid-200 transition hover:bg-acid-400/10 disabled:cursor-not-allowed disabled:opacity-40"
                title="Make these values the baseline for new models"
              >
                <Save className="h-2.5 w-2.5" />
                Save as Global Default
              </button>
            </div>
            {profileNotice ? (
              <p
                className="mt-1.5 text-[9px] leading-4 text-slate-400"
                role="status"
              >
                {profileNotice}
              </p>
            ) : null}
          </div>
        </section>
        ) : null}

        {/* Shared: engine switch and live status. */}
        <section className="space-y-2">
          <SectionTitle>Engine</SectionTitle>
          <div className="grid grid-cols-3 gap-2">
            {(["janas", "llama", "remote"] as const).map((kind) => (
              <button
                key={kind}
                type="button"
                disabled={
                  engineBusy || (engineRunning && activeEngine === kind)
                }
                onClick={() => void onSwitchEngine(kind)}
                className={cn(
                  "rounded-lg border px-2 py-2 text-left transition",
                  activeEngine === kind
                    ? "border-acid-400/40 bg-acid-400/10"
                    : "border-white/10 bg-white/[0.02] hover:bg-white/[0.05] disabled:opacity-50",
                )}
              >
                <span className="flex items-center gap-1.5 text-[10.5px] font-medium text-slate-200">
                  {kind === "janas" ? (
                    <HardDrive className="h-3 w-3 text-slate-500" />
                  ) : kind === "llama" ? (
                    <Zap className="h-3 w-3 text-slate-500" />
                  ) : (
                    <Link2 className="h-3 w-3 text-slate-500" />
                  )}
                  {kind === "janas"
                    ? "Janas"
                    : kind === "llama"
                      ? "Llama"
                      : "Link"}
                </span>
                <span className="mt-0.5 block text-[9px] text-slate-600">
                  {activeEngine === kind
                    ? engineRunning
                      ? "active"
                      : kind === "remote"
                        ? "selected · click to connect"
                        : "selected · click to start"
                    : kind === "remote"
                      ? "connect remote"
                      : "switch & restart"}
                </span>
              </button>
            ))}
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            <EngineStatusPill
              kind={activeEngine}
              status={engineStatus}
              detail={
                engineRunning
                  ? "The engine process is running."
                  : "No engine process is running."
              }
              profileName={activeRemoteProfile(settings)?.name}
              baseUrl={
                activeInfo?.kind === "remote" && activeInfo.base_url
                  ? activeInfo.base_url
                  : activeRemoteProfile(settings)?.base_url
              }
            />
            {fallbackStep ? (
              <span className="inline-flex items-center gap-1 rounded-full border border-amber-400/25 bg-amber-400/5 px-2 py-0.5 text-[9px] text-amber-200">
                <Zap className="h-2.5 w-2.5" />
                {fallbackLabel(fallbackStep)}
              </span>
            ) : null}
          </div>
          <p className="text-[10px] leading-4 text-slate-600">
            Starting an engine or connecting a Link stops the others first, so
            they never contend for the same GPU or model lock.
          </p>
        </section>

        {/* Shared: the model the active engine will launch. */}
        {!isRemote ? (
        <section className="space-y-1.5">
          <SectionTitle>Active model</SectionTitle>
          <div className="rounded-xl border border-white/[0.06] bg-white/[0.02] px-2.5 py-2">
            <div className="flex items-center gap-1.5">
              <Cpu className="h-3 w-3 shrink-0 text-slate-500" />
              <span className="min-w-0 flex-1 truncate text-[11px] text-slate-200">
                {activeModelName}
              </span>
              <button
                type="button"
                onClick={onOpenEngineSetup}
                className="shrink-0 text-[9px] font-medium text-acid-300 underline-offset-2 transition hover:underline"
              >
                Change
              </button>
            </div>
            <p
              className="mt-1 truncate font-mono text-[9px] text-slate-600"
              title={activeModelPath || undefined}
            >
              {activeModelPath || "No path selected for this engine"}
            </p>
          </div>
        </section>
        ) : null}

        {/* Shared: capability-aware sampling. */}
        <section className="space-y-3">
          <SectionTitle>Sampling</SectionTitle>
          {profileOverrideCount > 0 ? (
            <p className="text-[9px] leading-4 text-sky-300/80" role="status">
              {profileOverrideCount} value
              {profileOverrideCount === 1 ? "" : "s"} come from this model's
              profile. The others use your global sampling.
            </p>
          ) : null}
          <div className="sampling-stack">
            <div className="param-slot" data-param="temperature">
              <Slider
                label="Temperature"
                value={preferences.temperature}
                min={0}
                max={2}
                step={0.05}
                onChange={(value) => updateSampling("temperature", value)}
                leftHint="0 · greedy"
                rightHint="2 · wild"
                badge={overrideBadge("temperature")}
                badgeTitle={overrideTitle}
              />
            </div>
            <div className="param-slot" data-param="top_p">
              <Slider
                label="Top-P"
                value={preferences.topP}
                min={0}
                max={1}
                step={0.01}
                onChange={(value) => updateSampling("topP", value)}
                leftHint="0 · narrow"
                rightHint="1 · full"
                badge={overrideBadge("topP")}
                badgeTitle={overrideTitle}
              />
            </div>
            <div className="param-slot" data-param="top_k">
              <Slider
                label="Top-K"
                value={preferences.topK ?? 40}
                min={1}
                max={100}
                step={1}
                formatValue={(value) => String(Math.round(value))}
                onChange={(value) => updateSampling("topK", Math.round(value))}
                leftHint="1 · narrowest"
                rightHint="100 · widest"
                description="How many of the most likely tokens survive sampling. Sent as the integer top_k field."
                badge={overrideBadge("topK")}
                badgeTitle={overrideTitle}
              />
            </div>
            <div className="param-slot" data-param="min_p">
              <Slider
                label="Min-P"
                value={preferences.minP}
                min={0}
                max={0.5}
                step={0.005}
                onChange={(value) => updateSampling("minP", value)}
                formatValue={(value) => value.toFixed(3)}
                leftHint="0 · keep all"
                rightHint="0.5 · keep likely"
                description="Drops tokens below this fraction of the top token's probability."
                badge={overrideBadge("minP")}
                badgeTitle={overrideTitle}
              />
            </div>
            <div className="param-slot" data-param="repeat_penalty">
              <Slider
                label="Repeat penalty"
                value={preferences.repeatPenalty}
                min={0.8}
                max={1.8}
                step={0.01}
                onChange={(value) => updateSampling("repeatPenalty", value)}
                leftHint="0.8 · permissive"
                rightHint="1.8 · strict"
                badge={overrideBadge("repeatPenalty")}
                badgeTitle={overrideTitle}
              />
            </div>
            <div
              className="param-slot flex items-center justify-between gap-2"
              data-param="max_tokens"
            >
              <span className="flex items-center gap-1.5">
                <span className="text-xs font-medium text-slate-300">
                  Max reply
                </span>
                {overrideBadge("maxTokens") ? (
                  <span
                    title={overrideTitle}
                    className="rounded border border-sky-400/25 bg-sky-400/10 px-1 py-0.5 text-[8px] text-sky-300"
                  >
                    from profile
                  </span>
                ) : null}
              </span>
              <select
                value={preferences.maxTokens ?? 0}
                onChange={(event) =>
                  updateSampling(
                    "maxTokens",
                    Number(event.target.value) > 0
                      ? Number(event.target.value)
                      : null,
                  )
                }
                className="field !w-28 !py-1.5 text-[11px]"
              >
                <option value={0}>Unlimited</option>
                {[256, 512, 1024, 2048, 4096, 8192].map((value) => (
                  <option key={value} value={value}>
                    {value}
                  </option>
                ))}
              </select>
            </div>
          </div>
          {hiddenParameters.length ? (
            <p
              className="rounded-lg border border-white/5 bg-white/[0.02] px-2.5 py-2 text-[10px] leading-4 text-slate-600"
              role="status"
              aria-live="polite"
            >
              Not exposed by the active engine:{" "}
              <span className="text-slate-400">
                {hiddenParameters
                  .map((parameter) => parameter.label)
                  .join(", ")}
              </span>
              .
            </p>
          ) : null}
          <Toggle
            checked={preferences.thinking}
            onChange={(value) => onUpdate("thinking", value)}
            label="Thinking mode"
            description="Ask reasoning models to think before replying. Sent as chat_template_kwargs."
          />
          <Toggle
            checked={preferences.structuredOutput}
            onChange={(value) => onUpdate("structuredOutput", value)}
            label="Structured output"
            description="Request response_format: json_object so the reply is valid JSON."
          />
        </section>

        {/* Only the active engine's runtime controls are mounted. */}
        {isRemote ? (
          <LinkConnectionCard
            settings={settings}
            activeInfo={activeInfo}
            activeEngine={activeEngine}
            engineRunning={engineRunning}
            engineStatus={engineStatus}
            engineBusy={engineBusy}
            onSwitchEngine={onSwitchEngine}
            onStopEngine={onStopEngine ?? (async () => undefined)}
            onRefreshSettings={onRefreshSettings}
            onApplyEngineSettings={onApplyEngineSettings}
          />
        ) : isLlama ? (
          <LlamaEngineSection
            form={form}
            update={update}
            telemetry={engineTelemetry}
            modelPath={activeModelPath}
            canTune={Boolean(settings)}
            tuning={tuning}
            tuneNotice={tuneNotice}
            tuneSwitch={tuneSwitch}
            supportsLiveLora={supportsLiveLora(capabilities)}
            onLiveLoras={(loras) => onApplyEngineSettings({ llama_loras: loras })}
            onRefreshSettings={onRefreshSettings}
            onRestartEngine={onRestartEngine}
            onAutoTune={() => void autoTune()}
            onSwitchEngine={onSwitchEngine}
            onOpenModelLibrary={onOpenModelLibrary}
          />
        ) : (
          <JanasEngineSection
            form={form}
            update={update}
            telemetry={engineTelemetry}
            modelPath={activeModelPath}
            calibrationReady={janasCalibrationReady}
            calibrationSupported={janasCalibrationSupported}
            streaming={streaming}
            onOpenModelLibrary={onOpenModelLibrary}
          />
        )}

        <AgentConfiguration
          preferences={agentPreferences}
          onUpdate={onAgentUpdate}
          settings={settings}
          onApplyEngineSettings={onApplyEngineSettings}
          onPickWorkspace={onPickWorkspace}
          onClearWorkspace={onClearWorkspace}
          workspaceLocked={workspaceLocked}
          workspaceRoot={workspaceRoot}
          approvalRulesVersion={approvalRulesVersion}
        />

        <section className="space-y-3">
          <SectionTitle>Context</SectionTitle>
          <Slider
            label="Prefetch window"
            value={preferences.contextPrefetch}
            min={1}
            max={40}
            step={1}
            onChange={(value) => onUpdate("contextPrefetch", value)}
            formatValue={(value) => `${value} turns`}
            leftHint="last turn only"
            rightHint="40 turns"
            description="How many earlier turns are bundled and re-read with each prompt."
          />
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-medium text-slate-300">
              Cache eviction
            </span>
            <select
              value={preferences.eviction}
              onChange={(event) =>
                onUpdate("eviction", event.target.value as "lru" | "lfu")
              }
              className="field !w-28 !py-1.5 text-[11px]"
            >
              <option value="lru">LRU</option>
              <option value="lfu">LFU</option>
            </select>
          </div>
          <p className="text-[10px] leading-4 text-slate-600">
            Eviction applies to the studio's local memory index (recalled facts).
            The engine keeps its own worker cache.
          </p>
          <label className="block space-y-1">
            <span className="block text-[10px] text-slate-500">
              Image compression
            </span>
            <select
              value={preferences.imageCompression ?? "balanced"}
              onChange={(event) =>
                onUpdate(
                  "imageCompression",
                  event.target.value as EnginePreferences["imageCompression"],
                )
              }
              className="field !px-2 !py-1.5 text-[10.5px]"
            >
              {IMAGE_COMPRESSION_PRESETS.map((preset) => (
                <option key={preset.id} value={preset.id}>
                  {preset.name}
                </option>
              ))}
            </select>
            <span className="block text-[9px] leading-4 text-slate-600">
              {compressionPreset(preferences.imageCompression).description}{" "}
              Applied to images and rendered PDF pages before they are attached.
            </span>
          </label>
        </section>

        <section className="space-y-2">
          <div className="flex items-center gap-2">
            <SectionTitle>System prompt</SectionTitle>
            <span
              className={cn(
                "ml-auto rounded-full border px-1.5 py-0.5 text-[8px] uppercase tracking-wider",
                usingDefaultPrompt
                  ? "border-white/10 bg-white/[0.03] text-slate-500"
                  : "border-acid-400/25 bg-acid-400/10 text-acid-300/90",
              )}
              title={
                usingDefaultPrompt
                  ? "This chat follows the saved default prompt."
                  : "This chat has its own system prompt."
              }
            >
              {usingDefaultPrompt ? "default" : "this chat"}
            </span>
          </div>
          <textarea
            rows={4}
            value={systemPrompt}
            onChange={(event) => onSystemPromptChange(event.target.value)}
            placeholder="Persistent instructions sent before every conversation…"
            className="field resize-none text-[11px] leading-5"
          />
          <div className="flex items-center gap-1.5">
            <select
              value={selectedPersona?.id ?? ""}
              onChange={(event) => {
                setPersonaId(event.target.value);
                setPersonaDraft(null);
              }}
              className="field min-w-0 flex-1 !px-2 !py-1.5 text-[10px]"
            >
              <option value="">Pick a persona…</option>
              {personas.map((persona) => (
                <option key={persona.id} value={persona.id}>
                  {persona.name}
                </option>
              ))}
            </select>
            {selectedPersona ? (
              <>
                {selectedPersona.prompt !== systemPrompt ? (
                  <button
                    type="button"
                    onClick={() => onSystemPromptChange(selectedPersona.prompt)}
                    className="inline-flex h-7 shrink-0 items-center rounded-lg bg-acid-400 px-2 text-[10px] font-medium text-ink-950 transition hover:bg-acid-300"
                    aria-label={`Insert ${selectedPersona.name} into the system prompt`}
                    title="Insert this persona's prompt"
                  >
                    Insert
                  </button>
                ) : null}
                <button
                  type="button"
                  onClick={() =>
                    setPersonaDraft({
                      id: selectedPersona.id,
                      name: selectedPersona.name,
                      prompt: selectedPersona.prompt,
                    })
                  }
                  className="inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border border-white/10 bg-white/5 text-slate-500 transition hover:text-acid-300"
                  aria-label={`Edit ${selectedPersona.name}`}
                  title="Edit this persona"
                >
                  <Pencil className="h-3 w-3" />
                </button>
                <button
                  type="button"
                  onClick={() => {
                    onDeletePersona(selectedPersona.id);
                    setPersonaId("");
                    if (personaDraft?.id === selectedPersona.id) {
                      setPersonaDraft(null);
                    }
                  }}
                  className="inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border border-white/10 bg-white/5 text-slate-500 transition hover:text-rose-300"
                  aria-label={`Delete ${selectedPersona.name}`}
                  title="Delete this persona"
                >
                  <Trash2 className="h-3 w-3" />
                </button>
              </>
            ) : null}
            <button
              type="button"
              onClick={() =>
                setPersonaDraft({ id: null, name: "", prompt: systemPrompt })
              }
              className="inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border border-white/10 bg-white/5 text-slate-400 transition hover:text-slate-200"
              aria-label="Add a persona"
              title="Add a persona"
            >
              <Plus className="h-3 w-3" />
            </button>
          </div>
          {personaDraft ? (
            <div className="space-y-1.5 rounded-lg border border-white/5 bg-white/[0.02] p-2">
              <input
                value={personaDraft.name}
                onChange={(event) =>
                  setPersonaDraft({ ...personaDraft, name: event.target.value })
                }
                placeholder="Persona name"
                className="field w-full min-w-0 !px-2 !py-1.5 text-[10px]"
              />
              <textarea
                rows={3}
                value={personaDraft.prompt}
                onChange={(event) =>
                  setPersonaDraft({
                    ...personaDraft,
                    prompt: event.target.value,
                  })
                }
                placeholder="System prompt for this persona…"
                className="field resize-none text-[10px] leading-4"
              />
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => {
                    const persona = personaDraft.id
                      ? onUpdatePersona(
                          personaDraft.id,
                          personaDraft.name,
                          personaDraft.prompt,
                        )
                      : onAddPersona(personaDraft.name, personaDraft.prompt);
                    if (persona) setPersonaId(persona.id);
                    setPersonaDraft(null);
                  }}
                  disabled={!personaDraft.prompt.trim()}
                  className="inline-flex h-7 shrink-0 items-center rounded-lg bg-acid-400 px-2 text-[10px] font-medium text-ink-950 transition hover:bg-acid-300 disabled:opacity-40"
                >
                  {personaDraft.id ? "Save changes" : "Save"}
                </button>
                <button
                  type="button"
                  onClick={() => setPersonaDraft(null)}
                  className="inline-flex h-7 shrink-0 items-center rounded-lg border border-white/10 bg-white/5 px-2 text-[10px] text-slate-400 transition hover:text-slate-200"
                >
                  Cancel
                </button>
                <span className="text-[9px] text-slate-600">
                  Saved locally.
                </span>
              </div>
            </div>
          ) : null}
          <div className="flex items-center gap-2">
            {!usingDefaultPrompt ? (
              <>
                <button
                  type="button"
                  onClick={onUseDefaultPrompt}
                  className="text-[9.5px] text-slate-500 underline-offset-2 transition hover:text-slate-300 hover:underline"
                >
                  Use default
                </button>
                <button
                  type="button"
                  onClick={onMakeDefaultPrompt}
                  disabled={!systemPrompt.trim()}
                  className="text-[9.5px] text-slate-500 underline-offset-2 transition hover:text-slate-300 hover:underline disabled:opacity-40"
                >
                  Make default
                </button>
              </>
            ) : null}
          </div>
          <p className="text-[10px] leading-4 text-slate-600">
            {usingDefaultPrompt
              ? "This chat follows the saved default. Editing here gives it its own prompt; new chats keep the default."
              : "This chat has its own prompt. Other chats and new chats keep the saved default."}
          </p>
          <div className="rounded-lg border border-white/5 bg-white/[0.02] p-2.5">
            <Toggle
              checked={explicitArtifactTags}
              onChange={onExplicitArtifactTagsChange}
              label="Explicit artifact tags"
              description="Append an instruction asking the model to wrap complete HTML, SVG, Mermaid, Markdown, JSON and CSV documents in <artifact> tags. It does not edit your prompt; fenced blocks still preview automatically."
            />
          </div>
        </section>

        {!isRemote ? (
        <div className="space-y-2 rounded-xl border border-white/5 bg-white/[0.02] p-2.5">
          <p className="flex items-center gap-1.5 text-[10px] leading-4 text-slate-500">
            <Sparkles className="h-3 w-3 text-acid-500/70" />
            Runtime flags require a restart; sampling applies to the next
            message.
          </p>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => void apply()}
              disabled={!dirty || saving}
              className={cn(
                "inline-flex h-7 flex-1 items-center justify-center gap-1.5 rounded-lg px-2 text-[10px] font-medium transition",
                dirty
                  ? "bg-acid-400 text-ink-950 hover:bg-acid-300"
                  : "border border-white/10 bg-white/5 text-slate-500",
              )}
            >
              {saving ? (
                <Loader2 className="h-3 w-3 animate-spin" />
              ) : saved ? (
                <Save className="h-3 w-3" />
              ) : (
                <MemoryStick className="h-3 w-3" />
              )}
              {saved ? "Saved" : "Apply runtime"}
            </button>
            {engineRunning ? (
              <button
                type="button"
                onClick={() => void onRestartEngine()}
                disabled={engineBusy}
                className="inline-flex h-7 items-center gap-1 rounded-lg border border-white/10 bg-white/5 px-2 text-[10px] text-slate-300 transition hover:bg-white/10 disabled:opacity-40"
                title="Restart the engine with the saved runtime flags"
              >
                {engineBusy ? (
                  <Loader2 className="h-3 w-3 animate-spin" />
                ) : (
                  <Play className="h-3 w-3" />
                )}
                Restart
              </button>
            ) : null}
          </div>
          {settings ? (
            <p className="flex items-center gap-1.5 truncate font-mono text-[9px] text-slate-600">
              <Cpu className="h-2.5 w-2.5" />
              {isLlama
                ? `${form.llama_ctx_size.toLocaleString()} ctx · ${
                    form.llama_gpu_layers < 0
                      ? "Auto GPU layers"
                      : `${form.llama_gpu_layers} GPU layers`
                  }`
                : `${form.ctx_size.toLocaleString()} ctx · ${form.janas_attention} attn · ${janasKvLabel(form.janas_kv_cache)} KV`}
            </p>
          ) : null}
        </div>
        ) : null}
      </div>
    </aside>
  );
}

/**
 * A collapsible sub-card. Each engine owns exactly one parameters card and one
 * telemetry card, so switching engines replaces the whole subtree instead of
 * leaving hidden fields, stray dividers or empty grid cells behind.
 */
function EngineCard({
  title,
  icon,
  children,
  tone = "acid",
  defaultOpen = true,
}: {
  title: string;
  icon: React.ReactNode;
  children: React.ReactNode;
  tone?: "acid" | "neutral";
  defaultOpen?: boolean;
}) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <section
      className={cn(
        "overflow-hidden rounded-xl border",
        tone === "acid"
          ? "border-acid-400/15 bg-acid-400/[0.03]"
          : "border-white/[0.06] bg-white/[0.015]",
      )}
    >
      <button
        type="button"
        onClick={() => setOpen((value) => !value)}
        aria-expanded={open}
        className="flex w-full items-center gap-2 px-3 py-2 text-left transition hover:bg-white/[0.03]"
      >
        <span
          className={cn(
            "shrink-0",
            tone === "acid" ? "text-acid-300/80" : "text-slate-500",
          )}
        >
          {icon}
        </span>
        <span className="text-[9px] font-semibold uppercase tracking-[0.16em] text-slate-300">
          {title}
        </span>
        <ChevronDown
          className={cn(
            "ml-auto h-3 w-3 shrink-0 text-slate-600 transition",
            !open && "-rotate-90",
          )}
        />
      </button>
      {open ? (
        <div className="space-y-3 border-t border-white/[0.06] px-3 py-3">
          {children}
        </div>
      ) : null}
    </section>
  );
}

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <p className="font-mono text-[10px] text-slate-300">{value}</p>
      <p className="mt-0.5 text-[8px] uppercase tracking-wider text-slate-600">
        {label}
      </p>
    </div>
  );
}

function TelemetryCard({
  icon,
  metrics,
  empty,
}: {
  icon: React.ReactNode;
  metrics: Array<{ label: string; value: string }> | null;
  empty: string;
}) {
  return (
    <EngineCard title="Live telemetry" icon={icon} tone="neutral">
      {metrics ? (
        <div className="grid grid-cols-3 gap-2 rounded-lg border border-white/[0.06] bg-ink-950/40 px-2 py-2 text-center">
          {metrics.map((metric) => (
            <Metric key={metric.label} label={metric.label} value={metric.value} />
          ))}
        </div>
      ) : (
        <p className="text-[9px] leading-4 text-slate-600">{empty}</p>
      )}
    </EngineCard>
  );
}

const KV_CACHE_OPTIONS = [
  ["f16", "f16 · balanced"],
  ["q8_0", "q8_0 · 8-bit"],
  ["q5_1", "q5_1 · 5-bit"],
  ["q5_0", "q5_0 · 5-bit"],
  ["q4_1", "q4_1 · 4-bit"],
  ["q4_0", "q4_0 · 4-bit"],
  ["iq4_nl", "iq4_nl · 4-bit"],
  ["f32", "f32 · full"],
];

const DEVICE_OPTIONS = [
  ["auto", "Auto"],
  ["cpu", "CPU"],
  ["gpu", "GPU"],
  ["npu", "NPU"],
  ["npu+gpu", "NPU + GPU"],
];

/// Per-adapter scale rows. A build that answers `/lora-adapters` applies a
/// slider change in place; an older build, a stopped engine or a rejected
/// request offers one explicit Apply & Restart instead of interrupting the
/// session on its own.
function LoraLiveControls({
  loras,
  onChange,
  supportsLive,
  onLiveLoras,
  onRefreshSettings,
  onRestartEngine,
}: {
  loras: LoraAttachment[];
  onChange: (loras: LoraAttachment[]) => void;
  supportsLive: boolean;
  onLiveLoras: (loras: LoraAttachment[]) => Promise<void>;
  onRefreshSettings: () => Promise<void>;
  onRestartEngine: () => Promise<void>;
}) {
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [restartNeeded, setRestartNeeded] = useState(false);
  const timer = useRef<number | null>(null);
  // The shared settings copy is re-read after the user stops moving a slider,
  // not between requests, so a drag is never reset under the thumb.
  const refreshTimer = useRef<number | null>(null);
  // The newest scale list waits here while a POST is in flight, so a slow
  // answer for an older scale can never land after a newer one.
  const queued = useRef<LoraAttachment[] | null>(null);
  const inFlight = useRef(false);
  // A toggle-off keeps the user's tuned scale so toggling back on restores it
  // instead of jumping to 1.0.
  const lastEnabled = useRef(new Map<string, number>());

  useEffect(
    () => () => {
      if (timer.current !== null) window.clearTimeout(timer.current);
      if (refreshTimer.current !== null) {
        window.clearTimeout(refreshTimer.current);
      }
    },
    [],
  );

  const scheduleRefresh = () => {
    if (refreshTimer.current !== null) {
      window.clearTimeout(refreshTimer.current);
    }
    refreshTimer.current = window.setTimeout(() => {
      refreshTimer.current = null;
      void onRefreshSettings();
    }, 300);
  };

  const stopRefresh = () => {
    if (refreshTimer.current !== null) {
      window.clearTimeout(refreshTimer.current);
      refreshTimer.current = null;
    }
  };

  const send = async (next: LoraAttachment[]) => {
    queued.current = next;
    if (inFlight.current) return;
    inFlight.current = true;
    setBusy(true);
    setNotice(null);
    try {
      while (queued.current) {
        const target = queued.current;
        queued.current = null;
        const result = await api.updateLiveLoraScales(target);
        // A newer list arrived while this POST ran: skip its notice and let
        // the loop send the newest state instead.
        if (queued.current) continue;
        if (result === "AppliedLive") {
          setRestartNeeded(false);
          setNotice("Updated LoRA scales live");
          // The command wrote settings.json outside the UI save queue, so
          // re-read the shared copy instead of saving a stale document. The
          // delay keeps this refresh from resetting an active drag.
          scheduleRefresh();
        } else {
          setRestartNeeded(true);
          setNotice("Restart llama.cpp to apply these adapter changes.");
        }
      }
    } catch (err) {
      queued.current = null;
      setRestartNeeded(true);
      setNotice(errorMessage(err));
    } finally {
      inFlight.current = false;
      setBusy(false);
    }
  };

  const setScale = (path: string, scale: number) => {
    stopRefresh();
    const next = loras.map((lora) =>
      lora.path === path ? { ...lora, scale } : lora,
    );
    onChange(next);
    if (scale > 0) lastEnabled.current.set(path, scale);
    if (!supportsLive) {
      setRestartNeeded(true);
      return;
    }
    if (timer.current !== null) window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => {
      timer.current = null;
      void send(next);
    }, 150);
  };

  const toggle = (path: string) => {
    const current = loras.find((lora) => lora.path === path);
    if (!current) return;
    stopRefresh();
    // A pending slider send from before the toggle would put the old scale
    // back, so it is dropped; the toggle sends the full new list instead.
    if (timer.current !== null) {
      window.clearTimeout(timer.current);
      timer.current = null;
    }
    const enabled = current.scale > 0;
    if (enabled) lastEnabled.current.set(path, current.scale);
    const restored = lastEnabled.current.get(path) ?? 1;
    const next = loras.map((lora) =>
      lora.path === path ? { ...lora, scale: enabled ? 0 : restored } : lora,
    );
    onChange(next);
    if (supportsLive) void send(next);
    else setRestartNeeded(true);
  };

  const applyAndRestart = async () => {
    setBusy(true);
    setNotice(null);
    try {
      await onLiveLoras(loras);
      await onRestartEngine();
      setRestartNeeded(false);
      // Restart errors surface through the engine status and chat error area,
      // so this message only claims the save it performed.
      setNotice("Adapter scales saved.");
    } catch (err) {
      setNotice(errorMessage(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-2">
      <ul className="space-y-2">
        {loras.map((lora) => {
          const enabled = lora.scale > 0;
          return (
            <li key={lora.path} className="space-y-1">
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  role="switch"
                  aria-checked={enabled}
                  aria-label={`Enable ${basename(lora.path)}`}
                  onClick={() => toggle(lora.path)}
                  className={cn(
                    "shrink-0 rounded border px-1 py-0.5 text-[8.5px] font-medium uppercase tracking-wider transition",
                    enabled
                      ? "border-acid-400/30 bg-acid-400/10 text-acid-200"
                      : "border-white/10 bg-white/[0.03] text-slate-500",
                  )}
                >
                  {enabled ? "On" : "Off"}
                </button>
                <span
                  className="min-w-0 flex-1 truncate font-mono text-[9px] text-slate-400"
                  title={lora.path}
                >
                  {basename(lora.path)}
                </span>
                <span className="shrink-0 font-mono text-[9px] text-acid-300/80">
                  {lora.scale.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                className="range-acid"
                min={0}
                max={2}
                step={0.05}
                value={lora.scale}
                onChange={(event) =>
                  setScale(lora.path, Number(event.target.value))
                }
                aria-label={`${basename(lora.path)} scale`}
                title="0.00 mutes the adapter; 2.00 is the strongest scale"
              />
            </li>
          );
        })}
      </ul>

      {notice ? (
        <p className="text-[9px] leading-4 text-slate-500">{notice}</p>
      ) : null}

      {restartNeeded ? (
        <button
          type="button"
          onClick={() => void applyAndRestart()}
          disabled={busy}
          className="inline-flex items-center gap-1 rounded-lg border border-amber-400/30 bg-amber-400/10 px-2 py-1 text-[9.5px] font-medium text-amber-200 transition hover:bg-amber-400/20 disabled:opacity-40"
        >
          {busy ? (
            <Loader2 className="h-3 w-3 animate-spin" />
          ) : (
            <Play className="h-3 w-3" />
          )}
          Apply &amp; Restart
        </button>
      ) : busy && supportsLive ? (
        <p className="flex items-center gap-1 text-[9px] text-slate-500">
          <Loader2 className="h-3 w-3 animate-spin" /> applying live
        </p>
      ) : null}
    </div>
  );
}

function LlamaEngineSection({
  form,
  update,
  telemetry,
  modelPath,
  canTune,
  tuning,
  tuneNotice,
  tuneSwitch,
  supportsLiveLora,
  onLiveLoras,
  onRefreshSettings,
  onRestartEngine,
  onAutoTune,
  onSwitchEngine,
  onOpenModelLibrary,
}: {
  form: EngineForm;
  update: <K extends keyof EngineForm>(key: K, value: EngineForm[K]) => void;
  telemetry: EngineTelemetry | null;
  modelPath: string;
  canTune: boolean;
  tuning: boolean;
  tuneNotice: string | null;
  tuneSwitch: boolean;
  /** The running build answered `GET /lora-adapters`. */
  supportsLiveLora: boolean;
  onLiveLoras: (loras: LoraAttachment[]) => Promise<void>;
  onRefreshSettings: () => Promise<void>;
  onRestartEngine: () => Promise<void>;
  onAutoTune: () => void;
  onSwitchEngine: (engine: EngineKind) => Promise<void>;
  onOpenModelLibrary: () => void;
}) {
  const draftPath = form.llama_draft_path.trim();
  const projectorPath = form.llama_mmproj_path.trim();
  const [draftMode, setDraftMode] = useState<string | null>(null);
  const [modelMtp, setModelMtp] = useState<{
    nextn_layers: number;
    mtp_head: string | null;
  } | null>(null);

  // A cross-architecture drafter runs through its own --spec-type. Read the
  // header so the preview can name the mode instead of guessing draft-simple.
  useEffect(() => {
    let cancelled = false;
    setDraftMode(null);
    if (!draftPath) return;
    void api
      .inspectGgufCompanion(draftPath)
      .then((info) => {
        if (!cancelled) setDraftMode(draftSpecType(info.architecture));
      })
      .catch(() => {
        if (!cancelled) setDraftMode(null);
      });
    return () => {
      cancelled = true;
    };
  }, [draftPath]);

  // MTP without an explicit head file only works when the weights carry
  // built-in NextN layers or a sibling mtp-*.gguf is present. Read the model
  // header so the preview names the launch the adapter will actually build.
  useEffect(() => {
    let cancelled = false;
    setModelMtp(null);
    if (!modelPath.trim()) return;
    void api
      .inspectGgufCompanion(modelPath)
      .then((info) => {
        if (!cancelled) {
          setModelMtp({
            nextn_layers: info.nextn_layers ?? 0,
            mtp_head: info.mtp_head ?? null,
          });
        }
      })
      .catch(() => {
        if (!cancelled) setModelMtp(null);
      });
    return () => {
      cancelled = true;
    };
  }, [modelPath]);

  // Unknown or failed inspection stays on the safe side: do not claim
  // `draft-mtp` until the header proves the model can run it.
  const mtpAvailable =
    Boolean(form.llama_mtp_path.trim() || modelMtp?.mtp_head) ||
    (modelMtp?.nextn_layers ?? 0) > 0;
  const autoSpec = effectiveSpecType(
    "auto",
    draftPath,
    form.llama_mtp_path,
    draftMode,
  );
  const mtpSpec = effectiveSpecType(
    "mtp",
    draftPath,
    form.llama_mtp_path,
    draftMode,
    mtpAvailable,
  );
  const activeSpec =
    form.llama_mtp_mode === "off"
      ? "none"
      : form.llama_mtp_mode === "mtp"
        ? mtpSpec
        : autoSpec;
  const mtpFallback =
    form.llama_mtp_mode === "mtp" && !draftPath && activeSpec === null;
  const autoPairedMtp =
    form.llama_mtp_mode === "mtp" &&
    !mtpFallback &&
    Boolean(modelMtp?.mtp_head) &&
    !form.llama_mtp_path.trim();
  const activeLoras = form.llama_loras.filter((lora) => lora.path.trim());
  const launchPreview = [
    projectorPath ? "--mmproj" : null,
    activeLoras.length ? `--lora-scaled ×${activeLoras.length}` : null,
    activeSpec
      ? `--spec-type ${activeSpec}`
      : mtpFallback
        ? "no speculation · MTP unavailable"
        : "llama.cpp default",
  ]
    .filter(Boolean)
    .join(" · ");

  return (
    <>
      <CompanionSummary
        modelPath={modelPath}
        onOpenModelLibrary={onOpenModelLibrary}
      />
      <EngineCard
        title="Engine parameters"
        icon={<SlidersHorizontal className="h-3 w-3" />}
      >
        <div className="rounded-lg border border-acid-400/20 bg-acid-400/[0.05] px-2.5 py-2">
          <div className="flex items-center justify-between gap-2">
            <p className="flex items-center gap-1.5 text-[10px] font-medium text-acid-200">
              <Zap className="h-3 w-3" /> Hardware fit
            </p>
            <button
              type="button"
              onClick={onAutoTune}
              disabled={tuning || !canTune}
              title="Set GPU layers, context size, Flash Attention and, for MoE models larger than VRAM, Direct CPU MoE on physical P-cores"
              className="inline-flex items-center gap-1 rounded-lg border border-acid-400/30 bg-acid-400/10 px-2 py-1 text-[9.5px] font-medium text-acid-200 transition hover:bg-acid-400/20 disabled:opacity-40"
            >
              {tuning ? (
                <Loader2 className="h-3 w-3 animate-spin" />
              ) : (
                <Zap className="h-3 w-3" />
              )}
              Auto-Tune
            </button>
          </div>
          <p className="mt-1 text-[9px] leading-4 text-slate-500">
            Reads RAM, VRAM and the active model header, then sets the context,
            Flash Attention and GPU offload to{" "}
            <span className="font-mono">Auto</span> so llama.cpp fits the
            remaining layers to this machine. A Mixture-of-Experts model that
            is larger than VRAM gets Direct CPU MoE with its threads set to the
            physical P-cores. A model larger than RAM is left alone so Janas
            can stream it.
          </p>
          {tuneNotice ? (
            <div className="mt-2 rounded-lg border border-white/5 bg-ink-950/50 px-2 py-1.5">
              <p className="text-[9.5px] leading-4 text-slate-300">
                {tuneNotice}
              </p>
              {tuneSwitch ? (
                <button
                  type="button"
                  onClick={() => void onSwitchEngine("janas")}
                  className="mt-1 text-[9px] font-medium text-acid-300 underline-offset-2 transition hover:underline"
                >
                  Switch to Janas
                </button>
              ) : null}
            </div>
          ) : null}
        </div>

        <div className="space-y-1.5">
          <span className="flex items-center justify-between text-[10px] text-slate-500">
            GPU layers
            <span className="font-mono text-[9px]">--n-gpu-layers</span>
          </span>
          <GpuOffloadControl
            modelPath={modelPath}
            value={form.llama_gpu_layers}
            onChange={(value) => update("llama_gpu_layers", value)}
          />
        </div>

        <label className="block space-y-1.5">
          <span className="flex items-center justify-between text-[10px] text-slate-500">
            Context size
            <span className="font-mono text-[9px]">--ctx-size</span>
          </span>
          <input
            type="number"
            min={512}
            step={512}
            value={form.llama_ctx_size}
            onChange={(event) =>
              update("llama_ctx_size", Number(event.target.value) || 512)
            }
            className="field !py-1.5 font-mono text-[11px]"
          />
        </label>

        <label className="block space-y-1.5">
          <span className="flex items-center justify-between text-[10px] text-slate-500">
            Parallel slots
            <span className="font-mono text-[9px]">--parallel</span>
          </span>
          <input
            type="number"
            min={1}
            max={8}
            step={1}
            value={form.parallel_slots}
            onChange={(event) =>
              update(
                "parallel_slots",
                Math.min(8, Math.max(1, Number(event.target.value) || 1)),
              )
            }
            className="field !py-1.5 font-mono text-[11px]"
          />
          <span className="block text-[9px] leading-4 text-slate-600">
            Concurrent chat slots. llama-server divides the context size across
            them, so each chat gets {" "}
            {Math.max(1, Math.floor(form.llama_ctx_size / Math.max(1, form.parallel_slots))).toLocaleString()}{" "}
            tokens.
          </span>
        </label>

        <SelectField
          label="Flash attention"
          value={form.llama_flash_attn}
          onChange={(value) => update("llama_flash_attn", value)}
          options={[
            ["auto", "Auto · let llama.cpp decide"],
            ["on", "On · faster attention"],
            ["off", "Off · maximum compatibility"],
          ]}
        />
        <div className="grid grid-cols-2 gap-2">
          <SelectField
            label="KV cache K"
            value={form.llama_kv_cache_k}
            onChange={(value) => update("llama_kv_cache_k", value)}
            options={KV_CACHE_OPTIONS}
          />
          <SelectField
            label="KV cache V"
            value={form.llama_kv_cache_v}
            onChange={(value) => update("llama_kv_cache_v", value)}
            options={KV_CACHE_OPTIONS}
          />
        </div>
        <p className="text-[9px] leading-4 text-slate-600">
          KV quantization cuts cache memory, and some models only accept f16 for
          V. Sent as --flash-attn and --cache-type-k/v.
        </p>

        <SectionTitle>CPU MoE</SectionTitle>
        <Toggle
          checked={form.llama_direct_cpu_moe}
          onChange={(value) => update("llama_direct_cpu_moe", value)}
          label="Direct CPU MoE Compute"
          description="Runs MoE cache misses from host RAM on the CPU while the GPU computes cache hits. Sends --cpu-moe, --moe-cache-mib and --moe-cache-cpu-share. llama.cpp only."
        />
        {form.llama_direct_cpu_moe ? (
          <label className="flex items-center justify-between gap-2">
            <span className="text-[10px] text-slate-500">
              Max CPU compute threads
            </span>
            <input
              type="number"
              min={0}
              max={256}
              step={1}
              value={form.llama_cpu_threads}
              onChange={(event) =>
                update("llama_cpu_threads", Number(event.target.value) || 0)
              }
              className="field !w-20 !py-1.5 font-mono text-[11px]"
              title="--threads: 0 keeps llama.cpp's default"
            />
          </label>
        ) : null}
        <p className="text-[9px] leading-4 text-slate-600">
          Sets a 2 GiB MoE cache and keeps expert weights in system RAM. The
          cache flags are skipped when the GPU has less free VRAM than the
          cache or the launch is pinned to the CPU. Use 0 for llama.cpp's
          thread default; override the cache with{" "}
          <span className="font-mono text-slate-500">--moe-cache-mib</span> in
          Extra llama arguments.
        </p>

        <SectionTitle>Speculation</SectionTitle>
        <SelectField
          label="MTP / speculation"
          value={form.llama_mtp_mode}
          onChange={(value) => update("llama_mtp_mode", value)}
          options={[
            [
              "auto",
              autoSpec
                ? `Auto · --spec-type ${autoSpec}`
                : "Auto · llama.cpp default",
            ],
            ["off", "Off · --spec-type none"],
            [
              "mtp",
              mtpSpec
                ? `MTP · --spec-type ${mtpSpec}`
                : "MTP · no speculation (no MTP head)",
            ],
          ]}
        />
        <p className="flex items-center justify-between gap-2 rounded-lg border border-white/5 bg-ink-950/40 px-2 py-1.5">
          <span className="text-[9px] uppercase tracking-wider text-slate-600">
            Launch preview
          </span>
          <span className="truncate font-mono text-[9px] text-slate-400">
            {launchPreview}
          </span>
        </p>
        {form.llama_mtp_mode === "mtp" ? (
          <TextField
            label="MTP head file"
            value={form.llama_mtp_path}
            onChange={(value) => update("llama_mtp_path", value)}
            placeholder="optional mtp-*.gguf"
          />
        ) : null}
        {form.llama_mtp_mode === "mtp" && mtpFallback ? (
          <p className="px-1 text-[9px] leading-4 text-amber-300/80">
            No MTP head found: this model has no built-in MTP layers and no
            mtp-*.gguf sits beside it. The launch will run without speculation.
            Download the head from Models (Include MTP head), or choose it
            above.
          </p>
        ) : null}
        {autoPairedMtp && modelMtp?.mtp_head ? (
          <p className="px-1 text-[9px] leading-4 text-slate-600">
            Auto-paired head:{" "}
            <span className="font-mono text-slate-400">
              {basename(modelMtp.mtp_head)}
            </span>
          </p>
        ) : null}
        <TextField
          label="Draft model"
          value={form.llama_draft_path}
          onChange={(value) => update("llama_draft_path", value)}
          placeholder="optional small same-family .gguf"
        />
        <div className="grid grid-cols-3 gap-2">
          <label className="space-y-1">
            <span className="text-[10px] text-slate-500">Draft max</span>
            <input
              type="number"
              min={1}
              max={64}
              step={1}
              value={form.llama_draft_max}
              onChange={(event) =>
                update("llama_draft_max", Number(event.target.value) || 8)
              }
              className="field !py-1.5 font-mono text-[11px]"
              title="--spec-draft-n-max: tokens proposed per speculative step"
            />
          </label>
          <label className="space-y-1">
            <span className="text-[10px] text-slate-500">Draft min</span>
            <input
              type="number"
              min={0}
              max={64}
              step={1}
              value={form.llama_draft_min}
              onChange={(event) =>
                update("llama_draft_min", Number(event.target.value) || 0)
              }
              className="field !py-1.5 font-mono text-[11px]"
              title="--spec-draft-n-min: shortest accepted draft run (0 uses llama.cpp's default)"
            />
          </label>
          <label className="space-y-1">
            <span className="text-[10px] text-slate-500">Draft p-min</span>
            <input
              type="number"
              min={0}
              max={1}
              step={0.05}
              value={form.llama_draft_p_min}
              onChange={(event) =>
                update("llama_draft_p_min", Number(event.target.value) || 0)
              }
              className="field !py-1.5 font-mono text-[11px]"
              title="--spec-draft-p-min: minimum draft probability kept"
            />
          </label>
        </div>
        <SelectField
          label="Drafts on"
          value={form.llama_drafts_on}
          onChange={(value) => update("llama_drafts_on", value)}
          options={[
            ["auto", "Auto · llama.cpp decides"],
            ["cpu", "CPU · draft device none"],
            ["gpu", "GPU · all draft layers"],
          ]}
        />
        <p className="text-[9px] leading-4 text-slate-600">
          Auto names the drafter's own `--spec-type` (`draft-simple` for a plain
          same-family draft, `draft-dflash` and similar for cross-architecture
          drafters); llama.cpp's default is `none`, so the type must be named.
          MTP uses the heads inside the main model or the separate MTP head
          file; a draft model in the draft slot keeps its own mode. The two
          paths share one slot, so set just one.
        </p>

        <SectionTitle>Vision</SectionTitle>
        <TextField
          label="Vision projector"
          value={form.llama_mmproj_path}
          onChange={(value) => update("llama_mmproj_path", value)}
          placeholder="/models/mmproj-model-f16.gguf"
        />
        <p className="flex items-center justify-between gap-2 rounded-lg border border-white/5 bg-ink-950/40 px-2 py-1.5">
          <span className="text-[9px] uppercase tracking-wider text-slate-600">
            Projector
          </span>
          <span
            className={cn(
              "truncate font-mono text-[9px]",
              projectorPath ? "text-acid-300/80" : "text-slate-500",
            )}
            title={projectorPath || undefined}
          >
            {projectorPath ? "--mmproj bound" : "--mmproj not set"}
          </span>
        </p>
        <p className="text-[9px] leading-4 text-slate-600">
          Paired with the active model so image attachments work. A projector
          from another family is refused at launch; pair the matching one in
          Models → Library.
        </p>

        {activeLoras.length ? (
          <section className="space-y-1.5 rounded-lg border border-acid-400/20 bg-acid-400/[0.04] px-2.5 py-2">
            <div className="flex items-center justify-between gap-2">
              <p className="flex items-center gap-1.5 text-[10px] font-medium text-acid-200">
                <Layers className="h-3 w-3" /> LoRA adapters ×{activeLoras.length}
              </p>
              <div className="flex items-center gap-1">
                {supportsLiveLora ? (
                  <span
                    className="rounded border border-emerald-400/30 bg-emerald-400/10 px-1 py-0.5 text-[8.5px] font-medium uppercase tracking-wider text-emerald-300"
                    title="This llama.cpp build changes loaded adapter scales through POST /lora-adapters"
                  >
                    Live
                  </span>
                ) : null}
                <button
                  type="button"
                  onClick={onOpenModelLibrary}
                  title="Open the Model Library to swap adapters or change their scale"
                  className="rounded-md border border-acid-400/25 bg-acid-400/10 px-1.5 py-0.5 text-[9px] text-acid-200 transition hover:bg-acid-400/20"
                >
                  Pair
                </button>
              </div>
            </div>
            <LoraLiveControls
              loras={activeLoras}
              onChange={(next) => update("llama_loras", next)}
              supportsLive={supportsLiveLora}
              onLiveLoras={onLiveLoras}
              onRefreshSettings={onRefreshSettings}
              onRestartEngine={onRestartEngine}
            />
            <p className="text-[9px] leading-4 text-slate-600">
              Applied only to llama.cpp. A loaded adapter changes scale at
              once; a new or removed adapter restarts the engine.
            </p>
          </section>
        ) : null}

        <SectionTitle>Extra arguments</SectionTitle>
        <input
          value={form.llama_extra_args}
          onChange={(event) => update("llama_extra_args", event.target.value)}
          placeholder="-nkvo --threads 8"
          spellCheck={false}
          aria-label="Extra llama arguments"
          className="field !px-2 !py-1.5 font-mono text-[10px]"
        />
        <p className="text-[9px] leading-4 text-slate-600">
          Appended to the launch after these controls and parsed with shell-word
          rules, so they win. This is the place to override the MoE cache size
          or thread count.
        </p>
      </EngineCard>

      <TelemetryCard
        icon={<Activity className="h-3 w-3" />}
        empty="Telemetry appears while llama.cpp is running."
        metrics={
          telemetry
            ? [
                {
                  label: "tokens/s",
                  value: telemetry.tokens_per_second.toFixed(1),
                },
                {
                  label: "KV cache",
                  value: `${Math.round(telemetry.kv_cache_usage * 100)}%`,
                },
                { label: "RSS", value: formatBytes(telemetry.rss_bytes) },
              ]
            : null
        }
      />
    </>
  );
}

function CompanionSummary({
  modelPath,
  onOpenModelLibrary,
}: {
  modelPath: string;
  onOpenModelLibrary: () => void;
}) {
  const [pairing, setPairing] = useState<CompanionPairing | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    if (!modelPath.trim()) {
      setPairing(null);
      setError(null);
      return;
    }
    void api
      .inspectModelCompanions(modelPath)
      .then((next) => {
        if (!cancelled) {
          setPairing(next);
          setError(null);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setPairing(null);
          setError(errorMessage(err));
        }
      });
    return () => {
      cancelled = true;
    };
  }, [modelPath]);

  if (!modelPath.trim()) return null;
  const janas = pairing?.engine === "janas" || modelPath.endsWith(".jns");
  const vision = pairing?.main.role === "vision_main";
  const visionLabel = !pairing
    ? "Checking…"
    : vision
      ? pairing.vision.bound_path
        ? `Vision ready · ${basename(pairing.vision.bound_path)}`
        : "Missing vision projector"
      : "No projector needed";
  const mtpLabel = !pairing
    ? "Checking…"
    : pairing.mtp.bound_path
      ? `MTP paired · ${basename(pairing.mtp.bound_path)}`
      : pairing.main.nextn_layers > 0
        ? "Built-in MTP layers"
        : pairing.mtp.recommended
          ? "MTP head available"
          : "No MTP head";
  const companionLabel = !pairing
    ? null
    : janas
      ? null
      : pairing.draft.bound_path
        ? `Draft · ${basename(pairing.draft.bound_path)}`
        : pairing.lora.bound.length
          ? `LoRA ×${pairing.lora.bound.length}`
          : null;
  return (
    <EngineCard title="Companions" icon={<Sparkles className="h-3 w-3" />}>
      <div className="space-y-1.5 rounded-lg border border-white/[0.06] bg-ink-950/40 px-2.5 py-2 text-[10px]">
        <div className="flex items-center justify-between gap-2">
          <span className="text-slate-500">Vision</span>
          <span
            className={cn(
              "truncate font-mono text-[9.5px]",
              vision && pairing?.vision.bound_path
                ? "text-emerald-300/90"
                : vision && pairing
                  ? "text-amber-300/90"
                  : "text-slate-400",
            )}
          >
            {visionLabel}
          </span>
        </div>
        <div className="flex items-center justify-between gap-2">
          <span className="text-slate-500">MTP</span>
          <span
            className={cn(
              "truncate font-mono text-[9.5px]",
              pairing?.mtp.bound_path
                ? "text-violet-200"
                : pairing?.mtp.recommended
                  ? "text-violet-300/80"
                  : "text-slate-400",
            )}
          >
            {mtpLabel}
          </span>
        </div>
        {companionLabel ? (
          <div className="flex items-center justify-between gap-2">
            <span className="text-slate-500">Speculation</span>
            <span className="truncate font-mono text-[9.5px] text-slate-400">
              {companionLabel}
            </span>
          </div>
        ) : null}
      </div>
      {error ? (
        <p className="text-[9px] leading-4 text-amber-300/80">{error}</p>
      ) : (
        <p className="text-[9px] leading-4 text-slate-600">
          {janas
            ? "Janas finds .vision.jns and <model>-mtp.jns beside the .jns model; no --mmproj flag is used."
            : "llama.cpp loads the selected mmproj, draft and MTP head from the bundle."}
        </p>
      )}
      <div className="flex items-center justify-between gap-2">
        <span className="text-[9px] text-slate-600">
          Pairing copies Janas sidecars atomically.
        </span>
        <button
          type="button"
          onClick={onOpenModelLibrary}
          className="shrink-0 rounded-md border border-acid-400/25 bg-acid-400/10 px-2 py-1 text-[9px] font-medium text-acid-200 transition hover:bg-acid-400/20"
        >
          Pair in Library
        </button>
      </div>
    </EngineCard>
  );
}

function JanasEngineSection({
  form,
  update,
  telemetry,
  modelPath,
  calibrationReady,
  calibrationSupported,
  streaming,
  onOpenModelLibrary,
}: {
  form: EngineForm;
  update: <K extends keyof EngineForm>(key: K, value: EngineForm[K]) => void;
  telemetry: EngineTelemetry | null;
  modelPath: string;
  calibrationReady: boolean;
  calibrationSupported: boolean;
  streaming: boolean;
  onOpenModelLibrary: () => void;
}) {
  return (
    <>
      <CompanionSummary
        modelPath={modelPath}
        onOpenModelLibrary={onOpenModelLibrary}
      />
      <JanasCalibrationCard
        key={modelPath}
        ready={calibrationReady}
        supported={calibrationSupported}
        streaming={streaming}
        manualPlacement={
          form.prompt_on !== "auto" ||
          form.reply_on !== "auto" ||
          form.drafts_on !== "auto"
        }
      />
      <EngineCard title="Engine parameters" icon={<HardDrive className="h-3 w-3" />}>
        <SelectField
          label="Flash attention"
          value={form.janas_attention}
          onChange={(value) => update("janas_attention", value)}
          options={[
            ["auto", "Auto · let Janas decide"],
            ["exact", "Exact · float attention"],
            ["fast", "Fast · 16-bit query"],
          ]}
        />
        <SelectField
          label="KV cache quantization"
          value={form.janas_kv_cache}
          onChange={(value) => update("janas_kv_cache", value)}
          options={[
            ["auto", "Auto · engine chooses"],
            ["8", "8-bit · lower memory"],
            ["16", "16-bit · higher quality"],
            ["k8v4", "k8v4 · 8-bit keys, 4-bit values"],
            ["fp16", "fp16 · half floats, as llama.cpp"],
            ["bf16", "bf16 · bfloat16, model reference"],
          ]}
        />
        <p className="text-[9px] leading-4 text-slate-600">
          Read as JANAS_ATTN and JANAS_KV when the server starts; restart the
          engine to apply them.
        </p>

        <SectionTitle>Engine cache</SectionTitle>
        <TextField
          label="Cache directory"
          value={form.janas_cache_dir}
          onChange={(value) => update("janas_cache_dir", value)}
          placeholder="optional path for Janas's own files"
        />
        <p className="text-[9px] leading-4 text-slate-600">
          Where Janas keeps what it learns about this machine and its models:
          tuning data, NPU graphs and the GPU's self-check. Passed as
          --cache-dir, or JANAS_CACHE_DIR on builds without the flag. Empty
          uses ~/.cache/janas.
        </p>
      </EngineCard>

      {/* The rest of the janas-server launch flags stay editable without
          crowding the panel: collapsed by default, and still part of the same
          form so Apply saves them with everything else. */}
      <EngineCard
        title="Advanced"
        icon={<Cpu className="h-3 w-3" />}
        tone="neutral"
        defaultOpen={false}
      >
        <label className="block space-y-1.5">
          <span className="flex items-center justify-between text-[10px] text-slate-500">
            Context window
            <span className="font-mono text-[9px]">--ctx</span>
          </span>
          <input
            type="number"
            min={512}
            step={512}
            value={form.ctx_size}
            onChange={(event) =>
              update("ctx_size", Number(event.target.value) || 512)
            }
            className="field !py-1.5 font-mono text-[11px]"
          />
        </label>
        <label className="block space-y-1.5">
          <span className="flex items-center justify-between text-[10px] text-slate-500">
            Parallel slots
            <span className="font-mono text-[9px]">--parallel</span>
          </span>
          <input
            type="number"
            min={1}
            max={8}
            step={1}
            value={form.parallel_slots}
            onChange={(event) =>
              update(
                "parallel_slots",
                Math.min(8, Math.max(1, Number(event.target.value) || 1)),
              )
            }
            className="field !py-1.5 font-mono text-[11px]"
          />
          <span className="block text-[9px] text-slate-600">
            Concurrent chat slots passed as --parallel when the build supports
            it.
          </span>
        </label>
        <label className="block space-y-1.5">
          <span className="flex items-center justify-between text-[10px] text-slate-500">
            Expert cache
            <span className="font-mono text-[9px]">--cache</span>
          </span>
          <input
            type="number"
            min={0}
            step={0.5}
            value={form.cache_gib}
            onChange={(event) =>
              update("cache_gib", Number(event.target.value) || 0)
            }
            className="field !py-1.5 font-mono text-[11px]"
          />
          <span className="block text-[9px] text-slate-600">
            0 lets the engine choose based on free memory.
          </span>
        </label>

        <div className="grid grid-cols-2 gap-2">
          <SelectField
            label="MTP / speculation"
            value={form.mtp_mode}
            onChange={(value) => update("mtp_mode", value)}
            options={[
              ["auto", "Auto"],
              ["off", "Off"],
              ["file", "Custom file"],
            ]}
          />
          <SelectField
            label="Engine mode"
            value={form.engine_mode}
            onChange={(value) => update("engine_mode", value)}
            options={[
              ["auto", "Auto"],
              ["eco", "Eco"],
              ["max", "Max"],
            ]}
          />
        </div>
        {form.mtp_mode === "file" ? (
          <TextField
            label="MTP block file"
            value={form.mtp_path}
            onChange={(value) => update("mtp_path", value)}
            placeholder="/models/model-mtp.jns"
          />
        ) : null}
        <TextField
          label="Draft model"
          value={form.draft_path}
          onChange={(value) => update("draft_path", value)}
          placeholder="optional small same-family .jns"
        />

        <SectionTitle>Device placement</SectionTitle>
        <div className="grid grid-cols-2 gap-2">
          <SelectField
            label="Prompt on"
            value={form.prompt_on}
            onChange={(value) => update("prompt_on", value)}
            options={DEVICE_OPTIONS}
          />
          <SelectField
            label="Reply on"
            value={form.reply_on}
            onChange={(value) => update("reply_on", value)}
            options={DEVICE_OPTIONS}
          />
          <SelectField
            label="Drafts on"
            value={form.drafts_on}
            onChange={(value) => update("drafts_on", value)}
            options={DEVICE_OPTIONS}
          />
          <SelectField
            label="Think default"
            value={form.think}
            onChange={(value) => update("think", value)}
            options={[
              ["auto", "Auto"],
              ["on", "On"],
              ["off", "Off"],
            ]}
          />
        </div>
        <Toggle
          checked={form.npu_int8}
          onChange={(value) => update("npu_int8", value)}
          label="NPU int8 activations"
          description="Faster NPU prefill on dense Qwen3 models, slightly less exact."
        />
        <p className="text-[9px] leading-4 text-slate-600">
          Launch flags for janas-server; restart the engine to apply them.
        </p>
      </EngineCard>

      <TelemetryCard
        icon={<Activity className="h-3 w-3" />}
        empty="Telemetry appears while janas-server is running."
        metrics={
          telemetry
            ? [
                {
                  label: "Tokens/s",
                  value: telemetry.tokens_per_second.toFixed(1),
                },
                {
                  label: "Expert hit",
                  value:
                    telemetry.expert_cache_hit_ratio > 0
                      ? `${Math.round(telemetry.expert_cache_hit_ratio * 100)}%`
                      : "—",
                },
                {
                  label: "Card experts",
                  value:
                    telemetry.gpu_tier_bytes > 0
                      ? formatBytes(telemetry.gpu_tier_bytes)
                      : "—",
                },
              ]
            : null
        }
      />
    </>
  );
}

function budgetValue(input: string, max: number): number {
  return Math.max(0, Math.min(max, Math.round(Number(input) || 0)));
}

export function AgentConfiguration({
  preferences,
  onUpdate,
  settings,
  onApplyEngineSettings,
  onPickWorkspace,
  onClearWorkspace,
  workspaceLocked,
  workspaceRoot,
  approvalRulesVersion,
}: {
  preferences: AgentPreferences;
  onUpdate: <K extends keyof AgentPreferences>(
    key: K,
    value: AgentPreferences[K],
  ) => void;
  settings: AppSettings | null;
  onApplyEngineSettings: (patch: Partial<AppSettings>) => Promise<void>;
  onPickWorkspace: () => Promise<void>;
  onClearWorkspace: () => void;
  workspaceLocked: boolean;
  workspaceRoot: string;
  approvalRulesVersion: number;
}) {
  const [open, setOpen] = useState(true);
  const [remembered, setRemembered] = useState<string[]>([]);
  const [rulesError, setRulesError] = useState<string | null>(null);
  const [lastFiniteIterations, setLastFiniteIterations] = useState(() =>
    preferences.maxIterations > 0 ? preferences.maxIterations : 25,
  );
  const unlimitedIterations = preferences.maxIterations === 0;
  const guardrailsDisabled = !settings;

  useEffect(() => {
    let cancelled = false;
    if (!workspaceRoot.trim()) {
      setRemembered([]);
      setRulesError(null);
      return;
    }
    void api
      .agentApprovalRules(workspaceRoot)
      .then((rules) => {
        if (!cancelled) {
          setRemembered(rules);
          setRulesError(null);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setRemembered([]);
          setRulesError(errorMessage(err));
        }
      });
    return () => {
      cancelled = true;
    };
  }, [workspaceRoot, approvalRulesVersion]);

  const forgetRule = async (command: string) => {
    try {
      setRemembered(await api.forgetApprovalRule(workspaceRoot, command));
      setRulesError(null);
    } catch (err) {
      setRulesError(errorMessage(err));
    }
  };

  const clearRules = async () => {
    try {
      setRemembered(await api.clearApprovalRules(workspaceRoot));
      setRulesError(null);
    } catch (err) {
      setRulesError(errorMessage(err));
    }
  };

  return (
    <section className="space-y-3">
      <button
        type="button"
        onClick={() => setOpen((value) => !value)}
        className="flex w-full items-center gap-2 text-left"
        aria-expanded={open}
      >
        <SectionTitle>Agent configuration</SectionTitle>
        <Bot className="h-3 w-3 shrink-0 text-acid-500/60" />
        <ChevronDown
          className={cn(
            "h-3 w-3 shrink-0 text-slate-600 transition",
            !open && "-rotate-90",
          )}
        />
      </button>

      {open ? (
        <div className="space-y-3">
          <Slider
            label="Max iterations"
            value={
              unlimitedIterations ? lastFiniteIterations : preferences.maxIterations
            }
            min={1}
            max={100}
            step={1}
            onChange={(value) => {
              const next = Math.round(value);
              setLastFiniteIterations(next);
              onUpdate("maxIterations", next);
            }}
            formatValue={(value) =>
              unlimitedIterations ? "∞ Unlimited" : `${Math.round(value)} steps`
            }
            leftHint="1 · single step"
            rightHint="100 · long tasks"
            description={
              unlimitedIterations
                ? "No hard stop: the agent runs until it finishes or you stop it."
                : "Hard stop for the Think → Act → Observe loop."
            }
            disabled={unlimitedIterations}
          />

          <Toggle
            checked={unlimitedIterations}
            onChange={(checked) =>
              onUpdate(
                "maxIterations",
                checked ? 0 : Math.max(1, lastFiniteIterations),
              )
            }
            label="No iteration limit (∞)"
            description="Let long tasks run until they finish. You can still stop a run at any time."
          />

          <div className="grid grid-cols-2 gap-2">
            <label className="block space-y-1">
              <span className="block text-[10px] text-slate-500">
                Time budget (minutes)
              </span>
              <input
                type="number"
                min={0}
                max={1_440}
                step={5}
                value={preferences.runtimeBudgetMinutes}
                onChange={(event) =>
                  onUpdate(
                    "runtimeBudgetMinutes",
                    budgetValue(event.target.value, 1_440),
                  )
                }
                className="field !py-1.5 font-mono text-[11px]"
              />
              <span className="block text-[9px] leading-4 text-slate-600">
                0 = no limit. Time spent waiting for your approval is not
                counted.
              </span>
            </label>
            <label className="block space-y-1">
              <span className="block text-[10px] text-slate-500">
                Token budget (estimated)
              </span>
              <input
                type="number"
                min={0}
                max={10_000_000}
                step={10_000}
                value={preferences.tokenBudget}
                onChange={(event) =>
                  onUpdate(
                    "tokenBudget",
                    budgetValue(event.target.value, 10_000_000),
                  )
                }
                className="field !py-1.5 font-mono text-[11px]"
              />
              <span className="block text-[9px] leading-4 text-slate-600">
                0 = no limit. Prompt plus reply tokens, estimated per turn.
              </span>
            </label>
          </div>
          <p className="text-[9px] leading-4 text-amber-300/70">
            Also stops automatically after 3 consecutive tool failures or 8
            calls without new progress.
          </p>

          <div className="space-y-2.5 rounded-lg border border-white/5 bg-white/[0.02] p-2.5">
            <div className="flex items-center gap-1.5">
              <ShieldCheck className="h-3 w-3 shrink-0 text-slate-600" />
              <span className="text-[10px] font-medium uppercase tracking-[0.14em] text-slate-500">
                Loop &amp; File Guardrails
              </span>
            </div>
            <div className="grid grid-cols-3 gap-2">
              <label className="block space-y-1">
                <span className="block text-[10px] text-slate-500">
                  Max new files / run
                </span>
                <input
                  type="number"
                  aria-label="Max new files per run"
                  min={0}
                  max={500}
                  step={1}
                  disabled={guardrailsDisabled}
                  value={settings?.max_new_files_per_run ?? 25}
                  onChange={(event) => {
                    if (!settings) return;
                    void onApplyEngineSettings({
                      max_new_files_per_run: budgetValue(
                        event.target.value,
                        500,
                      ),
                    });
                  }}
                  className="field !py-1.5 font-mono text-[11px]"
                />
              </label>
              <label className="block space-y-1">
                <span className="block text-[10px] text-slate-500">
                  Max file mutations / run
                </span>
                <input
                  type="number"
                  aria-label="Max file mutations per run"
                  min={0}
                  max={500}
                  step={1}
                  disabled={guardrailsDisabled}
                  value={settings?.max_mutations_per_run ?? 60}
                  onChange={(event) => {
                    if (!settings) return;
                    void onApplyEngineSettings({
                      max_mutations_per_run: budgetValue(
                        event.target.value,
                        500,
                      ),
                    });
                  }}
                  className="field !py-1.5 font-mono text-[11px]"
                />
              </label>
              <label className="block space-y-1">
                <span className="block text-[10px] text-slate-500">
                  Shell file-spike limit
                </span>
                <input
                  type="number"
                  aria-label="Shell file-spike limit"
                  min={0}
                  max={500}
                  step={1}
                  disabled={guardrailsDisabled}
                  value={settings?.shell_new_file_spike_limit ?? 30}
                  onChange={(event) => {
                    if (!settings) return;
                    void onApplyEngineSettings({
                      shell_new_file_spike_limit: budgetValue(
                        event.target.value,
                        500,
                      ),
                    });
                  }}
                  className="field !py-1.5 font-mono text-[11px]"
                />
              </label>
            </div>
            <Toggle
              checked={settings?.strict_read_before_edit ?? true}
              disabled={guardrailsDisabled}
              onChange={(checked) => {
                if (settings) {
                  void onApplyEngineSettings({
                    strict_read_before_edit: checked,
                  });
                }
              }}
              label="Require read before edit"
              description="Reject edits and overwrites of existing files until read_file has opened them this run."
            />
            <Toggle
              checked={settings?.post_edit_syntax_check ?? true}
              disabled={guardrailsDisabled}
              onChange={(checked) => {
                if (settings) {
                  void onApplyEngineSettings({
                    post_edit_syntax_check: checked,
                  });
                }
              }}
              label="Tree-sitter syntax warnings"
              description="Warn immediately after a write or edit that leaves a syntax error."
            />
            <p className="text-[9px] leading-4 text-slate-600">
              0 disables a numeric cap. Loop guards still stop repeated calls
              and file-hash thrashing. Existing checkpoint Undo remains active
              if a limit triggers. Values are saved in local settings and apply
              to interactive runs.
            </p>
          </div>

          <label className="block space-y-1">
            <span className="block text-[10px] text-slate-500">Approval policy</span>
            <select
              value={preferences.approvalPolicy}
              onChange={(event) =>
                onUpdate(
                  "approvalPolicy",
                  event.target.value as AgentPreferences["approvalPolicy"],
                )
              }
              className="field !px-2 !py-1.5 text-[10.5px]"
            >
              <option value="destructive">Ask for destructive actions</option>
              <option value="all">Ask for everything except reads</option>
              <option value="auto">Full auto</option>
            </select>
            <span className="block text-[10px] leading-4 text-slate-600">
              {preferences.approvalPolicy === "auto"
                ? "Every normal tool runs without pausing. Irreversible commands and sensitive paths still ask. Use only in a workspace you trust."
                : preferences.approvalPolicy === "all"
                  ? "Writes, shell and MCP tools pause for approval, except shell commands you remembered for this workspace. Read-only tools run automatically."
                  : "Read-only tools run automatically. Writes, shell and MCP tools pause unless the shell command is remembered for this workspace."}
            </span>
            {preferences.approvalPolicy !== "auto" ? (
              <span className="block text-[10px] leading-4 text-slate-600">
                “Allow file edits for this run” covers only write_file and
                edit_file. Shell commands and MCP tools still pause for
                approval.
              </span>
            ) : null}
            <span className="block text-[10px] leading-4 text-slate-600">
              Sensitive paths (.env, .git, SSH keys, cloud credentials) always
              ask when named in a tool path or command. Irreversible commands
              (force-push, reset --hard, rm -rf, publishing, curl | sh) always
              ask, even under Full auto. Tool output is scrubbed for likely
              secrets before it reaches the trace or model.
            </span>
          </label>

          <div className="space-y-1.5 rounded-lg border border-white/5 bg-white/[0.02] p-2">
            <div className="flex items-center gap-1.5">
              <ShieldCheck className="h-3 w-3 shrink-0 text-slate-600" />
              <span className="text-[10px] text-slate-500">
                Remembered commands
              </span>
              {remembered.length ? (
                <button
                  type="button"
                  onClick={() => void clearRules()}
                  className="ml-auto text-[9px] text-slate-500 transition hover:text-rose-300"
                >
                  Clear all
                </button>
              ) : null}
            </div>
            {workspaceRoot.trim() ? (
              <>
                <p
                  className="truncate font-mono text-[8.5px] text-slate-600"
                  title={workspaceRoot}
                >
                  {workspaceRoot}
                </p>
                {remembered.length ? (
                  <div className="space-y-1">
                    {remembered.map((command) => (
                      <div
                        key={command}
                        className="flex items-center gap-1.5 rounded-md border border-white/5 bg-white/[0.02] px-2 py-1"
                      >
                        <code
                          className="min-w-0 flex-1 truncate font-mono text-[9.5px] text-slate-300"
                          title={command}
                        >
                          {command}
                        </code>
                        <button
                          type="button"
                          onClick={() => void forgetRule(command)}
                          className="shrink-0 text-slate-600 transition hover:text-rose-300"
                          aria-label={`Forget ${command}`}
                          title="Forget this command"
                        >
                          <X className="h-3 w-3" />
                        </button>
                      </div>
                    ))}
                  </div>
                ) : (
                  <p className="text-[9px] leading-4 text-slate-600">
                    Nothing remembered yet. Approving a shell command with
                    “Always allow this command here” adds it to this workspace.
                    Rules match only the exact command that was approved; extra
                    arguments, compound commands and commands containing likely
                    secrets never match.
                  </p>
                )}
              </>
            ) : (
              <p className="text-[9px] leading-4 text-slate-600">
                Choose a workspace folder to see the commands remembered there.
              </p>
            )}
            {rulesError ? (
              <p className="text-[9px] leading-4 text-rose-300/80">
                {rulesError}
              </p>
            ) : null}
          </div>

          <label className="block space-y-1">
            <span className="block text-[10px] text-slate-500">
              Verification command
            </span>
            <input
              value={preferences.verifyCommand ?? ""}
              onChange={(event) =>
                onUpdate("verifyCommand", event.target.value)
              }
              placeholder="npm test"
              spellCheck={false}
              className="field !px-2 !py-1.5 font-mono text-[10.5px]"
            />
            <span className="block text-[10px] leading-4 text-slate-600">
              Runs in the workspace after file edits, before the agent can
              finish. Leave empty to disable. It is pre-authorised, so it runs
              without an approval prompt.
            </span>
          </label>

          <div className="space-y-1.5">
            <span className="block text-[10px] text-slate-500">Workspace root</span>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => void onPickWorkspace()}
                disabled={workspaceLocked}
                className={cn(
                  "inline-flex h-8 min-w-0 flex-1 items-center gap-1.5 rounded-lg border px-2 text-[10px] transition disabled:cursor-not-allowed disabled:opacity-50",
                  workspaceRoot
                    ? "border-white/10 bg-white/[0.03] text-slate-300 hover:bg-white/[0.06]"
                    : "border-dashed border-white/15 bg-transparent text-slate-500 hover:text-slate-300",
                )}
                title={
                  workspaceLocked
                    ? "The agent workspace is pinned while a run or pending undo exists."
                    : workspaceRoot || "Choose a workspace folder"
                }
              >
                <FolderOpen className="h-3 w-3 shrink-0" />
                <span className="truncate">
                  {workspaceRoot
                    ? basename(workspaceRoot)
                    : "Choose a workspace folder…"}
                </span>
              </button>
              {workspaceRoot ? (
                <button
                  type="button"
                  onClick={() => onClearWorkspace()}
                  disabled={workspaceLocked}
                  className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-white/10 bg-white/5 text-slate-500 transition hover:text-rose-300 disabled:cursor-not-allowed disabled:opacity-40"
                  aria-label="Clear the agent workspace root"
                  title={
                    workspaceLocked
                      ? "The agent workspace is pinned while a run or pending undo exists."
                      : "Clear the workspace root"
                  }
                >
                  <X className="h-3 w-3" />
                </button>
              ) : null}
            </div>
            <p className="break-all font-mono text-[9px] leading-4 text-slate-600">
              {workspaceRoot ||
                "File, search and shell tools stay disabled until a folder is chosen. MCP tools still work."}
            </p>
            {workspaceLocked ? (
              <p className="text-[9px] leading-4 text-amber-300/70">
                Locked by an earlier run that still has pending files. Use
                Restore or Keep on that run's Agent card in the chat, then
                switch workspaces.
              </p>
            ) : null}
          </div>

          <Toggle
            checked={preferences.planningStep}
            onChange={(value) => onUpdate("planningStep", value)}
            label="Planning step"
            description="Ask for a numbered <plan> checklist before the first tool call."
          />

          <Toggle
            checked={preferences.autoCompact}
            onChange={(value) => onUpdate("autoCompact", value)}
            label="Auto-compact context"
            description="Summarise older steps into <agent_memory> when the window fills up."
          />

          <Slider
            label="Compaction threshold"
            value={Math.round(preferences.compactionThreshold * 100)}
            min={50}
            max={90}
            step={1}
            disabled={!preferences.autoCompact}
            onChange={(value) => onUpdate("compactionThreshold", value / 100)}
            formatValue={(value) => `${Math.round(value)}%`}
            leftHint="50% · early"
            rightHint="90% · late"
            description="Share of the active model's n_ctx that triggers compaction."
          />
        </div>
      ) : null}
    </section>
  );
}

function SectionTitle({ children }: { children: React.ReactNode }) {
  return (
    <div className="flex items-center gap-2">
      <span className="text-[9px] font-semibold uppercase tracking-[0.18em] text-slate-600">
        {children}
      </span>
      <span className="h-px flex-1 bg-white/5" />
    </div>
  );
}

function SelectField({
  label,
  value,
  onChange,
  options,
}: {
  label: string;
  value: string;
  onChange: (value: string) => void;
  options: string[][];
}) {
  return (
    <label className="block space-y-1">
      <span className="block truncate text-[10px] text-slate-500">{label}</span>
      <select
        value={value}
        onChange={(event) => onChange(event.target.value)}
        className="field !px-2 !py-1.5 text-[10.5px]"
      >
        {options.map(([id, text]) => (
          <option key={id} value={id}>
            {text}
          </option>
        ))}
      </select>
    </label>
  );
}

function TextField({
  label,
  value,
  onChange,
  placeholder,
}: {
  label: string;
  value: string;
  onChange: (value: string) => void;
  placeholder?: string;
}) {
  return (
    <label className="block space-y-1">
      <span className="block text-[10px] text-slate-500">{label}</span>
      <input
        value={value}
        onChange={(event) => onChange(event.target.value)}
        placeholder={placeholder}
        spellCheck={false}
        className="field !px-2 !py-1.5 font-mono text-[10px]"
      />
    </label>
  );
}
