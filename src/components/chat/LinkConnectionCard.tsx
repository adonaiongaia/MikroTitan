import { useEffect, useRef, useState } from "react";
import { ask } from "@tauri-apps/plugin-dialog";
import {
  AlertTriangle,
  ChevronDown,
  ChevronRight,
  Globe,
  Loader2,
  Pencil,
  Plus,
  RefreshCw,
  Save,
  Trash2,
  Wifi,
  WifiOff,
  X,
} from "lucide-react";

import { useRemoteModels } from "../../hooks/useRemoteModels";
import { api } from "../../lib/api";
import { cn } from "../../lib/cn";
import { errorMessage } from "../../lib/format";
import {
  activeRemoteProfile,
  isChatCapableModelId,
  linkedStatusText,
  needsRemoteSecurityWarning,
  normalizeRemoteBaseUrl,
  normalizeRemoteProfile,
  presetForBaseUrl,
  remoteHostLabel,
  remotePreset,
  REMOTE_CONTEXT_DEFAULT,
  REMOTE_CONTEXT_MAX,
  REMOTE_CONTEXT_MIN,
  REMOTE_PROVIDER_PRESETS,
  REMOTE_SECURITY_WARNING,
  saveRemoteModels,
} from "../../lib/remoteLink";
import type {
  ActiveEngineInfo,
  AppSettings,
  EngineKind,
  EngineStatus,
  RemoteProfile,
  RemoteTestResult,
} from "../../types";
import { Button } from "../ui/Button";
import { Toggle } from "../ui/Toggle";

interface LinkConnectionCardProps {
  settings: AppSettings | null;
  activeInfo: ActiveEngineInfo | null;
  activeEngine: EngineKind | null;
  engineRunning: boolean;
  engineStatus: EngineStatus;
  engineBusy: boolean;
  onSwitchEngine: (kind: EngineKind) => Promise<void>;
  onStopEngine: () => Promise<void>;
  onRefreshSettings: () => Promise<void>;
  onApplyEngineSettings: (patch: Partial<AppSettings>) => Promise<void>;
}

interface HeaderRow {
  key: string;
  value: string;
}

interface ProfileDraft {
  id: string;
  presetId: string;
  name: string;
  base_url: string;
  api_key: string;
  context_window_override: string;
  tls_insecure_skip_verify: boolean;
  custom_headers: HeaderRow[];
}

function draftFromProfile(profile: RemoteProfile | null): ProfileDraft {
  return {
    id: profile?.id ?? "",
    presetId: profile ? presetForBaseUrl(profile.base_url).id : "custom",
    name: profile?.name ?? "",
    base_url: profile?.base_url ?? "",
    api_key: profile?.api_key ?? "",
    context_window_override:
      profile?.context_window_override != null
        ? String(profile.context_window_override)
        : "",
    tls_insecure_skip_verify: profile?.tls_insecure_skip_verify ?? false,
    custom_headers: Object.entries(profile?.custom_headers ?? {}).map(
      ([key, value]) => ({ key, value }),
    ),
  };
}

/** Identifies the tested endpoint settings so edits clear an old result. */
function profileTestKey(profile: RemoteProfile | null): string {
  if (!profile) return "";
  const headers = Object.entries(profile.custom_headers ?? {}).sort(
    ([left], [right]) => left.localeCompare(right),
  );
  return JSON.stringify([
    profile.id,
    profile.name,
    profile.base_url,
    profile.api_key ?? "",
    profile.tls_insecure_skip_verify,
    headers,
  ]);
}

export function LinkConnectionCard({
  settings,
  activeInfo,
  activeEngine,
  engineRunning,
  engineStatus,
  engineBusy,
  onSwitchEngine,
  onStopEngine,
  onRefreshSettings,
  onApplyEngineSettings,
}: LinkConnectionCardProps) {
  const profiles = settings?.remote_profiles ?? [];
  const activeProfile = activeRemoteProfile(settings);
  const remoteModels = useRemoteModels(activeProfile?.id ?? null);
  const testKey = profileTestKey(activeProfile);
  const testKeyRef = useRef(testKey);
  testKeyRef.current = testKey;
  const connected = engineRunning && activeEngine === "remote";
  const [form, setForm] = useState<ProfileDraft | null>(null);
  const [headersOpen, setHeadersOpen] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);
  const [cardError, setCardError] = useState<string | null>(null);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [testing, setTesting] = useState(false);
  const [testError, setTestError] = useState<string | null>(null);
  const [testResult, setTestResult] = useState<
    (RemoteTestResult & { testKey: string }) | null
  >(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [modelDraft, setModelDraft] = useState(
    activeProfile?.default_model ?? "",
  );
  const [contextDraft, setContextDraft] = useState(
    activeProfile?.context_window_override != null
      ? String(activeProfile.context_window_override)
      : "",
  );

  useEffect(() => {
    setModelDraft(activeProfile?.default_model ?? "");
    setContextDraft(
      activeProfile?.context_window_override != null
        ? String(activeProfile.context_window_override)
        : "",
    );
  }, [
    activeProfile?.id,
    activeProfile?.default_model,
    activeProfile?.context_window_override,
  ]);

  useEffect(() => {
    setTestResult(null);
    setTestError(null);
    setNotice(null);
    setCardError(null);
  }, [testKey]);

  const activeWarning = activeProfile
    ? needsRemoteSecurityWarning(activeProfile)
    : false;
  const draftWarning =
    form !== null &&
    Boolean(form.api_key.trim()) &&
    needsRemoteSecurityWarning({
      api_key: form.api_key,
      base_url: form.base_url,
    });

  const selectProfile = async (profileId: string) => {
    if (!profileId || profileId === activeProfile?.id) return;
    setBusyAction("select");
    setCardError(null);
    try {
      await onApplyEngineSettings({ active_remote_profile_id: profileId });
      setNotice(
        connected ? "Profile selected. Reconnect to apply it." : null,
      );
    } catch (err) {
      setCardError(errorMessage(err));
    } finally {
      setBusyAction(null);
    }
  };

  const startAdd = () => {
    setForm(draftFromProfile(null));
    setHeadersOpen(false);
    setFormError(null);
  };

  const startEdit = () => {
    if (!activeProfile) return;
    const draft = draftFromProfile(activeProfile);
    setForm(draft);
    setHeadersOpen(draft.custom_headers.length > 0);
    setFormError(null);
  };

  const persistProfile = async (profile: RemoteProfile) => {
    await api.remoteSaveProfile(normalizeRemoteProfile(profile));
    await onRefreshSettings();
  };

  // Connect resolves a chat model when the saved default cannot answer chat
  // (for example a Gemini TTS model). Show that model in the input and save it
  // so schedules and the next launch use the same model.
  useEffect(() => {
    if (!connected || activeInfo?.kind !== "remote" || !activeProfile) return;
    const saved = activeProfile.default_model?.trim() ?? "";
    const activeModel = activeInfo.model?.trim() ?? "";
    if (
      !saved ||
      isChatCapableModelId(saved) ||
      !activeModel ||
      !isChatCapableModelId(activeModel)
    ) {
      return;
    }
    setModelDraft(activeModel);
    void persistProfile({ ...activeProfile, default_model: activeModel }).catch(
      (err) => setCardError(errorMessage(err)),
    );
  }, [
    connected,
    activeInfo?.kind,
    activeInfo?.model,
    activeProfile?.id,
    activeProfile?.default_model,
  ]);

  const saveProfile = async () => {
    if (!form) return;
    setFormError(null);
    const name = form.name.trim();
    if (!name) {
      setFormError("Give the profile a name.");
      return;
    }
    let baseUrl: string;
    try {
      baseUrl = normalizeRemoteBaseUrl(form.base_url);
    } catch (err) {
      setFormError(errorMessage(err));
      return;
    }
    const rawContext = form.context_window_override.trim();
    const parsedContext = rawContext ? Number(rawContext) : null;
    if (
      parsedContext !== null &&
      (!Number.isFinite(parsedContext) ||
        parsedContext < REMOTE_CONTEXT_MIN ||
        parsedContext > REMOTE_CONTEXT_MAX)
    ) {
      setFormError(
        `Context override must be between ${REMOTE_CONTEXT_MIN.toLocaleString()} and ${REMOTE_CONTEXT_MAX.toLocaleString()} tokens.`,
      );
      return;
    }
    const headers: Record<string, string> = {};
    for (const row of form.custom_headers) {
      const key = row.key.trim();
      const value = row.value.trim();
      if (key && value) headers[key] = value;
    }
    const existing =
      profiles.find((profile) => profile.id === form.id) ?? null;
    const profile: RemoteProfile = {
      id: form.id,
      name: name.slice(0, 80),
      base_url: baseUrl,
      api_key: form.api_key,
      default_model: existing?.default_model ?? null,
      context_window_override: parsedContext,
      tls_insecure_skip_verify: form.tls_insecure_skip_verify,
      custom_headers: Object.keys(headers).length ? headers : null,
    };
    setSaving(true);
    try {
      await persistProfile(profile);
      setForm(null);
    } catch (err) {
      setFormError(errorMessage(err));
    } finally {
      setSaving(false);
    }
  };

  const deleteProfile = async () => {
    if (!activeProfile) return;
    setCardError(null);
    let confirmed = false;
    try {
      confirmed = await ask(
        `Delete the Remote Link profile "${activeProfile.name}"? Its API key and saved endpoint settings are removed.`,
        { title: "Delete Remote Link profile", kind: "warning" },
      );
    } catch {
      confirmed = false;
    }
    if (!confirmed) return;
    setBusyAction("delete");
    try {
      if (connected) await onStopEngine();
      await api.remoteDeleteProfile(activeProfile.id);
      await onRefreshSettings();
      if (form?.id === activeProfile.id) setForm(null);
    } catch (err) {
      setCardError(errorMessage(err));
    } finally {
      setBusyAction(null);
    }
  };

  const connect = async () => {
    if (!activeProfile) return;
    setBusyAction("connect");
    setCardError(null);
    try {
      if (settings?.active_remote_profile_id !== activeProfile.id) {
        await onApplyEngineSettings({
          active_remote_profile_id: activeProfile.id,
        });
      }
      await onSwitchEngine("remote");
    } catch (err) {
      setCardError(errorMessage(err));
    } finally {
      setBusyAction(null);
    }
  };

  const disconnect = async () => {
    setBusyAction("disconnect");
    setCardError(null);
    try {
      await onStopEngine();
    } catch (err) {
      setCardError(errorMessage(err));
    } finally {
      setBusyAction(null);
    }
  };

  const testAndFetch = async () => {
    if (!activeProfile) return;
    const profile = activeProfile;
    const requestKey = testKey;
    setTesting(true);
    setTestError(null);
    setNotice(null);
    try {
      const result = await api.remoteTestConnection(profile);
      if (testKeyRef.current !== requestKey) return;
      let models = result.models ?? [];
      if (models.length === 0) {
        try {
          models = await api.remoteListModels(profile.id);
        } catch {
          models = [];
        }
      }
      if (testKeyRef.current !== requestKey) return;
      saveRemoteModels(profile.id, models);
      setTestResult({ ...result, models, testKey: requestKey });
      const draft = modelDraft.trim();
      const draftIsChat = draft !== "" && isChatCapableModelId(draft);
      if (!draftIsChat && result.selected_model) {
        setModelDraft(result.selected_model);
        if (profile.default_model !== result.selected_model) {
          try {
            await persistProfile({
              ...profile,
              default_model: result.selected_model,
            });
          } catch (err) {
            if (testKeyRef.current === requestKey) {
              setCardError(errorMessage(err));
            }
          }
        }
      }
    } catch (err) {
      if (testKeyRef.current === requestKey) {
        setTestError(errorMessage(err));
      }
    } finally {
      setTesting(false);
    }
  };

  const saveProfilePatch = async (
    patch: Partial<RemoteProfile>,
    action: string,
  ) => {
    if (!activeProfile) return;
    setBusyAction(action);
    setCardError(null);
    setNotice(null);
    try {
      await persistProfile({ ...activeProfile, ...patch });
      setNotice("Saved.");
    } catch (err) {
      setCardError(errorMessage(err));
    } finally {
      setBusyAction(null);
    }
  };

  const applyModelDraft = () => {
    if (!activeProfile) return;
    const next = modelDraft.trim() || null;
    if ((activeProfile.default_model ?? null) === next) return;
    void saveProfilePatch({ default_model: next }, "model");
  };

  const applyContextDraft = () => {
    if (!activeProfile) return;
    const raw = contextDraft.trim();
    if (!raw) {
      if (activeProfile.context_window_override == null) return;
      void saveProfilePatch({ context_window_override: null }, "context");
      return;
    }
    const parsed = Number(raw);
    if (!Number.isFinite(parsed)) {
      setCardError("Context override must be a number.");
      return;
    }
    const clamped = Math.min(
      REMOTE_CONTEXT_MAX,
      Math.max(REMOTE_CONTEXT_MIN, Math.round(parsed)),
    );
    if (clamped === activeProfile.context_window_override) return;
    setContextDraft(String(clamped));
    void saveProfilePatch({ context_window_override: clamped }, "context");
  };

  const currentTestResult =
    testResult && testResult.testKey === testKey ? testResult : null;
  const resolvedContext =
    connected && activeInfo?.kind === "remote"
      ? activeInfo.context_window
      : activeProfile?.context_window_override ??
        currentTestResult?.context_window ??
        null;
  const liveModel =
    connected && activeInfo?.kind === "remote"
      ? activeInfo.model
      : modelDraft.trim() || activeProfile?.default_model || null;
  const nonChatModel = Boolean(liveModel && !isChatCapableModelId(liveModel));
  const connectedModelNote =
    connected &&
    activeInfo?.kind === "remote" &&
    activeProfile?.default_model &&
    !isChatCapableModelId(activeProfile.default_model) &&
    activeInfo.model &&
    activeInfo.model !== activeProfile.default_model
      ? `Connected with "${activeInfo.model}" because the saved model "${activeProfile.default_model}" cannot answer text chat.`
      : null;
  const endpointHost = remoteHostLabel(
    activeInfo?.kind === "remote" && activeInfo.base_url
      ? activeInfo.base_url
      : activeProfile?.base_url ?? "",
  );
  const datalistId = activeProfile
    ? `remote-models-${activeProfile.id}`
    : "remote-models";

  return (
    <section
      className="space-y-2"
      aria-label="Remote Link connection"
      data-testid="link-connection-card"
    >
      <div className="flex items-center gap-2">
        <span className="text-[9px] font-semibold uppercase tracking-[0.18em] text-slate-600">
          Link
        </span>
        <span className="h-px flex-1 bg-white/5" />
        <span
          className={cn(
            "rounded-full border px-1.5 py-0.5 text-[8px] font-medium uppercase tracking-wider",
            connected
              ? "border-emerald-400/25 bg-emerald-400/10 text-emerald-300"
              : "border-white/10 bg-white/[0.03] text-slate-500",
          )}
        >
          {connected ? "Linked" : "Disconnected"}
        </span>
      </div>

      <div className="space-y-2.5 rounded-xl border border-white/[0.06] bg-white/[0.02] p-2.5">
        <div className="flex items-center gap-1.5">
          <Globe className="h-3 w-3 shrink-0 text-sky-300" />
          <span className="min-w-0 flex-1 truncate text-[11px] font-medium text-slate-200">
            Remote Link
          </span>
        </div>
        <p className="text-[9px] leading-4 text-slate-600">
          OpenAI-compatible endpoints on your LAN, Tailscale, localhost or a
          hosted provider. Prompts go to the endpoint you choose.
        </p>

        <label className="block space-y-1">
          <span className="block text-[10px] text-slate-500">Profile</span>
          <div className="flex items-center gap-1">
            <select
              value={activeProfile?.id ?? ""}
              onChange={(event) => void selectProfile(event.target.value)}
              disabled={busyAction !== null || engineBusy || testing}
              aria-label="Remote Link profile"
              className="field min-w-0 flex-1 !px-2 !py-1.5 text-[10.5px]"
            >
              {activeProfile ? null : (
                <option value="">No profile selected</option>
              )}
              {profiles.map((profile) => (
                <option key={profile.id} value={profile.id}>
                  {profile.name}
                </option>
              ))}
            </select>
            <button
              type="button"
              onClick={startAdd}
              disabled={testing}
              aria-label="Add Remote Link profile"
              title="Add a profile"
              className="rounded-md border border-white/10 bg-white/5 p-1.5 text-slate-400 transition hover:bg-white/10 hover:text-slate-200 disabled:opacity-40"
            >
              <Plus className="h-3 w-3" />
            </button>
            <button
              type="button"
              onClick={startEdit}
              disabled={!activeProfile || testing}
              aria-label="Edit Remote Link profile"
              title="Edit this profile"
              className="rounded-md border border-white/10 bg-white/5 p-1.5 text-slate-400 transition hover:bg-white/10 hover:text-slate-200 disabled:opacity-40"
            >
              <Pencil className="h-3 w-3" />
            </button>
            <button
              type="button"
              onClick={() => void deleteProfile()}
              disabled={!activeProfile || busyAction !== null || testing}
              aria-label="Delete Remote Link profile"
              title="Delete this profile"
              className="rounded-md border border-white/10 bg-white/5 p-1.5 text-slate-400 transition hover:bg-rose-500/10 hover:text-rose-300 disabled:opacity-40"
            >
              <Trash2 className="h-3 w-3" />
            </button>
          </div>
        </label>

        {!activeProfile && !form ? (
          <p className="rounded-lg border border-dashed border-white/10 px-2.5 py-2 text-[10px] leading-4 text-slate-500">
            No saved Link profiles yet. Add one with a provider preset or a
            custom base URL.
          </p>
        ) : null}

        {activeProfile ? (
          <>
            <div className="rounded-lg border border-white/5 bg-ink-950/50 px-2.5 py-2">
              <p className="truncate text-[10.5px] font-medium text-slate-200">
                {activeProfile.name}
              </p>
              <p
                className="mt-0.5 truncate font-mono text-[9px] text-slate-500"
                title={activeProfile.base_url}
              >
                {activeProfile.base_url}
              </p>
              <p className="mt-1 truncate text-[9px] text-slate-600">
                {connected
                  ? linkedStatusText(
                      activeProfile.name,
                      activeInfo?.base_url ?? activeProfile.base_url,
                    )
                  : `Link • ${endpointHost || "not configured"}`}
              </p>
            </div>

            {activeWarning ? (
              <p
                role="status"
                className="flex items-start gap-1.5 rounded-lg border border-amber-400/20 bg-amber-400/5 px-2.5 py-2 text-[9.5px] leading-4 text-amber-200/85"
              >
                <AlertTriangle className="mt-0.5 h-3 w-3 shrink-0" />
                <span>{REMOTE_SECURITY_WARNING}</span>
              </p>
            ) : null}

            <div className="flex items-center gap-1.5">
              {connected ? (
                <Button
                  size="sm"
                  variant="secondary"
                  busy={busyAction === "disconnect" || engineBusy}
                  disabled={testing}
                  onClick={() => void disconnect()}
                  icon={<WifiOff className="h-3 w-3" />}
                  className="flex-1 justify-center"
                >
                  Disconnect
                </Button>
              ) : (
                <Button
                  size="sm"
                  variant="primary"
                  busy={busyAction === "connect" || engineBusy}
                  disabled={testing}
                  onClick={() => void connect()}
                  icon={<Wifi className="h-3 w-3" />}
                  className="flex-1 justify-center"
                >
                  Connect
                </Button>
              )}
              <Button
                size="sm"
                variant="secondary"
                busy={testing}
                onClick={() => void testAndFetch()}
                icon={<RefreshCw className="h-3 w-3" />}
                disabled={busyAction !== null}
                className="flex-1 justify-center"
              >
                Test &amp; Fetch Models
              </Button>
            </div>

            {testError ? (
              <p className="rounded-lg border border-rose-400/20 bg-rose-500/5 px-2.5 py-2 text-[9.5px] leading-4 text-rose-300">
                {testError}
              </p>
            ) : null}
            {currentTestResult ? (
              <div
                role="status"
                className="rounded-lg border border-white/5 bg-ink-950/50 px-2.5 py-2 text-[9.5px] leading-4 text-slate-400"
              >
                <p className="flex items-center justify-between gap-2">
                  <span className="font-medium text-slate-300">
                    {currentTestResult.message || "Connection OK"}
                  </span>
                  <span className="shrink-0 whitespace-nowrap font-mono text-acid-300">
                    {currentTestResult.latency_ms != null
                      ? `${currentTestResult.latency_ms} ms`
                      : "—"}
                  </span>
                </p>
                <p className="mt-0.5 text-slate-600">
                  {currentTestResult.models.length} model
                  {currentTestResult.models.length === 1 ? "" : "s"}
                  {currentTestResult.context_window
                    ? ` · context ${currentTestResult.context_window.toLocaleString()}`
                    : ""}
                  {currentTestResult.health_status
                    ? ` · health ${currentTestResult.health_status}`
                    : ""}
                </p>
              </div>
            ) : null}

            <div className="grid grid-cols-2 gap-1.5 text-[9.5px]">
              <div className="rounded-lg border border-white/5 bg-ink-950/50 px-2 py-1.5">
                <p className="text-[8px] uppercase tracking-wider text-slate-600">
                  Resolved context
                </p>
                <p className="mt-0.5 font-mono text-slate-300">
                  {resolvedContext != null
                    ? `${resolvedContext.toLocaleString()} tokens`
                    : `Auto (${REMOTE_CONTEXT_DEFAULT.toLocaleString()} fallback)`}
                </p>
              </div>
              <div className="rounded-lg border border-white/5 bg-ink-950/50 px-2 py-1.5">
                <p className="text-[8px] uppercase tracking-wider text-slate-600">
                  Resolved model
                </p>
                <p
                  className="mt-0.5 truncate font-mono text-slate-300"
                  title={liveModel ?? undefined}
                >
                  {liveModel || "First available"}
                </p>
              </div>
            </div>

            <label className="block space-y-1">
              <span className="block text-[10px] text-slate-500">
                Context override
              </span>
              <input
                type="number"
                min={REMOTE_CONTEXT_MIN}
                max={REMOTE_CONTEXT_MAX}
                step={512}
                value={contextDraft}
                placeholder="Auto"
                aria-label="Context override"
                onChange={(event) => setContextDraft(event.target.value)}
                onBlur={applyContextDraft}
                onKeyDown={(event) => {
                  if (event.key === "Enter") {
                    event.currentTarget.blur();
                  }
                }}
                disabled={busyAction === "context"}
                className="field !px-2 !py-1.5 font-mono text-[10.5px]"
              />
              <span className="block text-[9px] leading-4 text-slate-600">
                Leave blank to use the context the endpoint reports.
              </span>
            </label>

            <label className="block space-y-1">
              <span className="block text-[10px] text-slate-500">
                Model ID override
              </span>
              <input
                type="text"
                value={modelDraft}
                list={datalistId}
                placeholder={
                  activeProfile.default_model || "Use the profile default"
                }
                aria-label="Model ID override"
                spellCheck={false}
                onChange={(event) => setModelDraft(event.target.value)}
                onBlur={applyModelDraft}
                onKeyDown={(event) => {
                  if (event.key === "Enter") {
                    event.currentTarget.blur();
                  }
                }}
                disabled={busyAction === "model"}
                className="field !px-2 !py-1.5 font-mono text-[10.5px]"
              />
              <datalist id={datalistId}>
                {remoteModels.map((model) => (
                  <option key={model.id} value={model.id} />
                ))}
              </datalist>
              <span className="block text-[9px] leading-4 text-slate-600">
                Free text or a fetched model. {remoteModels.length} fetched
                {remoteModels.length === 1 ? "" : " models"}.
              </span>
            </label>

            {nonChatModel ? (
              <p
                role="status"
                className="flex items-start gap-1.5 rounded-lg border border-amber-400/20 bg-amber-400/5 px-2.5 py-2 text-[9.5px] leading-4 text-amber-200/85"
              >
                <AlertTriangle className="mt-0.5 h-3 w-3 shrink-0" />
                <span>
                  This model ID is for text-to-speech, embedding, image or live
                  audio, so it cannot answer chat. Choose a chat model from the
                  fetched list, or run Test &amp; Fetch Models to pick one.
                </span>
              </p>
            ) : null}

            {notice ? (
              <p className="text-[9px] text-slate-400" role="status">
                {notice}
              </p>
            ) : null}

            {connectedModelNote ? (
              <p
                role="status"
                className="rounded-lg border border-amber-400/20 bg-amber-400/5 px-2.5 py-2 text-[9.5px] leading-4 text-amber-200/85"
              >
                {connectedModelNote}
              </p>
            ) : null}
          </>
        ) : null}

        {cardError ? (
          <p className="rounded-lg border border-rose-400/20 bg-rose-500/5 px-2.5 py-2 text-[9.5px] leading-4 text-rose-300">
            {cardError}
          </p>
        ) : null}

        <div className="rounded-lg border border-white/5 bg-white/[0.015] p-2">
          <Toggle
            checked={settings?.auto_connect_remote_on_startup ?? false}
            onChange={(checked) =>
              void onApplyEngineSettings({
                auto_connect_remote_on_startup: checked,
              })
            }
            label="Reconnect on startup"
            description="Connect the selected Link profile automatically when MikroTitan opens."
          />
        </div>
      </div>

      {form ? (
        <div
          role="dialog"
          aria-label="Remote Link profile editor"
          className="space-y-2.5 rounded-xl border border-acid-400/20 bg-ink-950/60 p-2.5"
        >
          <div className="flex items-center justify-between gap-2">
            <p className="text-[10px] font-semibold uppercase tracking-[0.14em] text-slate-300">
              {form.id ? "Edit profile" : "Add profile"}
            </p>
            <button
              type="button"
              onClick={() => setForm(null)}
              aria-label="Close profile editor"
              className="rounded p-0.5 text-slate-500 transition hover:bg-white/5 hover:text-slate-200"
            >
              <X className="h-3 w-3" />
            </button>
          </div>

          <label className="block space-y-1">
            <span className="block text-[10px] text-slate-500">Preset</span>
            <select
              value={form.presetId}
              onChange={(event) => {
                const id = event.target.value;
                const preset = remotePreset(id);
                setForm((previous) =>
                  previous
                    ? {
                        ...previous,
                        presetId: id,
                        name: preset.label,
                        base_url: preset.baseUrl,
                      }
                    : previous,
                );
              }}
              aria-label="Provider preset"
              className="field !px-2 !py-1.5 text-[10.5px]"
            >
              {REMOTE_PROVIDER_PRESETS.map((preset) => (
                <option key={preset.id} value={preset.id}>
                  {preset.label}
                </option>
              ))}
            </select>
            <span className="block text-[9px] leading-4 text-slate-600">
              {remotePreset(form.presetId).description}
            </span>
          </label>

          <label className="block space-y-1">
            <span className="block text-[10px] text-slate-500">Name</span>
            <input
              type="text"
              value={form.name}
              onChange={(event) =>
                setForm((previous) =>
                  previous ? { ...previous, name: event.target.value } : previous,
                )
              }
              placeholder="Home LAN"
              aria-label="Profile name"
              className="field !px-2 !py-1.5 text-[10.5px]"
            />
          </label>

          <label className="block space-y-1">
            <span className="block text-[10px] text-slate-500">Base URL</span>
            <input
              type="text"
              value={form.base_url}
              onChange={(event) =>
                setForm((previous) =>
                  previous
                    ? { ...previous, base_url: event.target.value }
                    : previous,
                )
              }
              placeholder="http://192.168.1.50:8080/v1"
              spellCheck={false}
              aria-label="Base URL"
              className="field !px-2 !py-1.5 font-mono text-[10px]"
            />
          </label>

          <label className="block space-y-1">
            <span className="flex items-center justify-between gap-2 text-[10px] text-slate-500">
              <span>API Key</span>
              <span
                className={cn(
                  "rounded-full border px-1.5 py-0.5 text-[8px] uppercase tracking-wider",
                  remotePreset(form.presetId).requiresApiKey
                    ? "border-amber-400/25 bg-amber-400/10 text-amber-200"
                    : "border-white/10 bg-white/[0.03] text-slate-500",
                )}
              >
                {remotePreset(form.presetId).requiresApiKey
                  ? "Required"
                  : "Optional"}
              </span>
            </span>
            <input
              type="password"
              value={form.api_key}
              onChange={(event) =>
                setForm((previous) =>
                  previous
                    ? { ...previous, api_key: event.target.value }
                    : previous,
                )
              }
              placeholder={
                remotePreset(form.presetId).requiresApiKey
                  ? "Required by this provider"
                  : "Optional bearer token"
              }
              autoComplete="off"
              aria-label="API Key"
              className="field !px-2 !py-1.5 font-mono text-[10px]"
            />
          </label>

          {draftWarning ? (
            <p
              role="status"
              className="flex items-start gap-1.5 rounded-lg border border-amber-400/20 bg-amber-400/5 px-2.5 py-2 text-[9.5px] leading-4 text-amber-200/85"
            >
              <AlertTriangle className="mt-0.5 h-3 w-3 shrink-0" />
              <span>{REMOTE_SECURITY_WARNING}</span>
            </p>
          ) : null}

          <label className="block space-y-1">
            <span className="block text-[10px] text-slate-500">
              Context Override
            </span>
            <input
              type="number"
              min={REMOTE_CONTEXT_MIN}
              max={REMOTE_CONTEXT_MAX}
              step={512}
              value={form.context_window_override}
              placeholder="Auto"
              aria-label="Context Override"
              onChange={(event) =>
                setForm((previous) =>
                  previous
                    ? {
                        ...previous,
                        context_window_override: event.target.value,
                      }
                    : previous,
                )
              }
              className="field !px-2 !py-1.5 font-mono text-[10.5px]"
            />
          </label>

          <div className="rounded-lg border border-white/5 bg-white/[0.015] p-2">
            <Toggle
              checked={form.tls_insecure_skip_verify}
              onChange={(checked) =>
                setForm((previous) =>
                  previous
                    ? { ...previous, tls_insecure_skip_verify: checked }
                    : previous,
                )
              }
              label="Skip TLS verify"
              description="Accept self-signed certificates for this endpoint only."
            />
          </div>

          <div>
            <button
              type="button"
              onClick={() => setHeadersOpen((value) => !value)}
              aria-expanded={headersOpen}
              className="flex w-full items-center gap-1 text-[10px] text-slate-400 transition hover:text-slate-200"
            >
              {headersOpen ? (
                <ChevronDown className="h-3 w-3" />
              ) : (
                <ChevronRight className="h-3 w-3" />
              )}
              Custom headers
              <span className="ml-auto text-[9px] text-slate-600">
                {form.custom_headers.length}
              </span>
            </button>
            {headersOpen ? (
              <div className="mt-1.5 space-y-1.5">
                {form.custom_headers.map((row, index) => (
                  <div key={index} className="flex items-center gap-1">
                    <input
                      type="text"
                      value={row.key}
                      onChange={(event) =>
                        setForm((previous) =>
                          previous
                            ? {
                                ...previous,
                                custom_headers: previous.custom_headers.map(
                                  (item, position) =>
                                    position === index
                                      ? { ...item, key: event.target.value }
                                      : item,
                                ),
                              }
                            : previous,
                        )
                      }
                      placeholder="Header name"
                      aria-label={`Header name ${index + 1}`}
                      spellCheck={false}
                      className="field min-w-0 flex-1 !px-2 !py-1 font-mono text-[9.5px]"
                    />
                    <input
                      type="text"
                      value={row.value}
                      onChange={(event) =>
                        setForm((previous) =>
                          previous
                            ? {
                                ...previous,
                                custom_headers: previous.custom_headers.map(
                                  (item, position) =>
                                    position === index
                                      ? { ...item, value: event.target.value }
                                      : item,
                                ),
                              }
                            : previous,
                        )
                      }
                      placeholder="Value"
                      aria-label={`Header value ${index + 1}`}
                      spellCheck={false}
                      className="field min-w-0 flex-1 !px-2 !py-1 font-mono text-[9.5px]"
                    />
                    <button
                      type="button"
                      onClick={() =>
                        setForm((previous) =>
                          previous
                            ? {
                                ...previous,
                                custom_headers: previous.custom_headers.filter(
                                  (_, position) => position !== index,
                                ),
                              }
                            : previous,
                        )
                      }
                      aria-label={`Remove header ${index + 1}`}
                      className="rounded p-1 text-slate-500 transition hover:bg-white/5 hover:text-rose-300"
                    >
                      <Trash2 className="h-2.5 w-2.5" />
                    </button>
                  </div>
                ))}
                <button
                  type="button"
                  onClick={() =>
                    setForm((previous) =>
                      previous
                        ? {
                            ...previous,
                            custom_headers: [
                              ...previous.custom_headers,
                              { key: "", value: "" },
                            ],
                          }
                        : previous,
                    )
                  }
                  className="inline-flex items-center gap-1 rounded-md border border-white/10 bg-white/5 px-1.5 py-0.5 text-[9px] text-slate-300 transition hover:bg-white/10"
                >
                  <Plus className="h-2.5 w-2.5" />
                  Add header
                </button>
              </div>
            ) : null}
          </div>

          {formError ? (
            <p className="rounded-lg border border-rose-400/20 bg-rose-500/5 px-2.5 py-2 text-[9.5px] leading-4 text-rose-300">
              {formError}
            </p>
          ) : null}

          <div className="flex items-center gap-1.5">
            <Button
              size="sm"
              variant="primary"
              busy={saving}
              onClick={() => void saveProfile()}
              icon={<Save className="h-3 w-3" />}
              className="flex-1 justify-center"
            >
              Save profile
            </Button>
            <Button
              size="sm"
              variant="ghost"
              onClick={() => setForm(null)}
              disabled={saving}
            >
              Cancel
            </Button>
          </div>
        </div>
      ) : null}

      {engineStatus !== "disconnected" && !connected ? (
        <p className="flex items-center gap-1.5 text-[9px] leading-4 text-slate-600">
          <Loader2 className="h-2.5 w-2.5 animate-spin" />
          Another engine is active; connecting stops it first.
        </p>
      ) : null}
    </section>
  );
}
