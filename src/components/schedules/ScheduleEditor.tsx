import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { open } from "@tauri-apps/plugin-dialog";
import { FolderOpen, Loader2, RefreshCw, X } from "lucide-react";

import { usePersistentState } from "../../hooks/usePersistentState";
import { useRemoteModels } from "../../hooks/useRemoteModels";
import { useSettings } from "../../hooks/useSettings";
import { api } from "../../lib/api";
import { cn } from "../../lib/cn";
import { errorMessage } from "../../lib/format";
import {
  fromLocalInputValue,
  toLocalInputValue,
  WEEKDAYS,
} from "../../lib/schedules";
import type {
  AgentApprovalPolicy,
  AppSettings,
  EngineKind,
  LibraryModel,
  LocalModel,
  McpServerConfig,
  McpServerInput,
  ScheduleEngineConfig,
  ScheduleMcpScope,
  ScheduledTask,
  ScheduleType,
} from "../../types";
import { Button } from "../ui/Button";
import { Toggle } from "../ui/Toggle";

interface ScheduleEditorProps {
  /** Existing task to edit, or null to create a new one. */
  task: ScheduledTask | null;
  onClose: () => void;
  onSaved: (task: ScheduledTask) => void;
}

type ToolState =
  | { status: "loading" }
  | {
      status: "ready";
      tools: Array<{ name: string; description: string }>;
    }
  | { status: "error"; message: string };

const inputClass =
  "w-full rounded-lg border border-white/10 bg-ink-950/70 px-3 py-2 text-xs text-slate-200 outline-none transition placeholder:text-slate-600 focus:border-acid-400/40 disabled:opacity-50";

const SCHEDULE_TYPES: Array<{
  value: ScheduleType;
  label: string;
  hint: string;
}> = [
  { value: "interval", label: "Interval", hint: "Every N minutes or hours" },
  { value: "daily", label: "Daily", hint: "HH:MM on chosen weekdays" },
  { value: "once", label: "Once", hint: "A single local date and time" },
];

function defaultTask(settings: AppSettings | null): ScheduledTask {
  const engine: EngineKind =
    settings && !settings.model_path && settings.llama_model_path
      ? "llama"
      : "janas";
  const llama = engine === "llama";
  return {
    id: "",
    name: "",
    enabled: true,
    scheduleType: "daily",
    intervalMinutes: 60,
    dailyTime: "08:00",
    daysOfWeek: [],
    onceAt: null,
    runIfMissed: false,
    startingPrompt: "",
    engineConfig: {
      engine,
      modelPath: llama
        ? (settings?.llama_model_path ?? "")
        : (settings?.model_path ?? ""),
      mmprojPath: settings?.llama_mmproj_path ?? "",
      draftPath: settings?.llama_draft_path ?? "",
      mtpPath: settings?.llama_mtp_path ?? "",
      draftMax: settings?.llama_draft_max ?? null,
      contextSize: llama
        ? (settings?.llama_ctx_size ?? 16384)
        : (settings?.ctx_size ?? 16384),
      temperature: 0.7,
      topP: 0.95,
      topK: 40,
      minP: null,
      repeatPenalty: null,
      maxTokens: 1024,
      thinking: null,
      systemPrompt: "",
      approvalPolicy: "destructive",
    },
    workspaceId: "",
    mcpToolScopes: [],
    unloadAfterRun: true,
    maxAgentSteps: 10,
    executionTimeoutSeconds: 300,
    maxNewFilesPerRun: null,
    shellNewFileSpikeLimit: null,
    lastRunAt: null,
    lastStatus: null,
  };
}

function cloneTask(task: ScheduledTask): ScheduledTask {
  return {
    ...task,
    daysOfWeek: [...task.daysOfWeek],
    engineConfig: { ...task.engineConfig },
    mcpToolScopes: task.mcpToolScopes.map((scope) => ({
      ...scope,
      args: [...scope.args],
      allowedTools: [...scope.allowedTools],
    })),
  };
}

function serverInput(server: McpServerConfig): McpServerInput {
  return {
    name: server.name,
    command: server.command,
    args: server.args,
    env: server.env ?? "",
    cwd: server.cwd ?? "",
    auto_approve: false,
  };
}

function scopeInput(scope: ScheduleMcpScope): McpServerInput {
  return {
    name: scope.serverName || scope.serverId,
    command: scope.command,
    args: scope.args,
    env: scope.env ?? "",
    cwd: scope.cwd ?? "",
    auto_approve: false,
  };
}

function basename(path: string): string {
  const parts = path.split(/[\\/]/);
  const last = parts[parts.length - 1];
  return last || path;
}

function parseOptionalNumber(value: string): number | null {
  if (!value.trim()) return null;
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : null;
}

function Field({
  label,
  hint,
  children,
  className,
}: {
  label: string;
  hint?: string;
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <label className={cn("block space-y-1.5", className)}>
      <span className="block text-[10px] font-medium uppercase tracking-[0.12em] text-slate-500">
        {label}
      </span>
      {children}
      {hint ? (
        <span className="block text-[10px] leading-4 text-slate-600">{hint}</span>
      ) : null}
    </label>
  );
}

function Section({
  title,
  description,
  children,
}: {
  title: string;
  description?: string;
  children: React.ReactNode;
}) {
  return (
    <section className="space-y-3 rounded-xl border border-white/5 bg-ink-950/40 p-4">
      <div>
        <h3 className="text-[10px] font-semibold uppercase tracking-[0.14em] text-slate-400">
          {title}
        </h3>
        {description ? (
          <p className="mt-0.5 text-[10px] leading-4 text-slate-600">
            {description}
          </p>
        ) : null}
      </div>
      {children}
    </section>
  );
}

export function ScheduleEditor({
  task,
  onClose,
  onSaved,
}: ScheduleEditorProps) {
  const { settings } = useSettings();
  const [mcpServers] = usePersistentState<McpServerConfig[]>(
    "janas.mcpServers.v1",
    [],
  );
  const [draft, setDraft] = useState<ScheduledTask>(() =>
    task ? cloneTask(task) : defaultTask(settings),
  );
  const [intervalUnit, setIntervalUnit] = useState<"minutes" | "hours">(() =>
    (task?.intervalMinutes ?? 60) >= 60 &&
    (task?.intervalMinutes ?? 60) % 60 === 0
      ? "hours"
      : "minutes",
  );
  const [models, setModels] = useState<{
    jns: LocalModel[];
    gguf: LibraryModel[];
  }>({ jns: [], gguf: [] });
  const [modelsLoading, setModelsLoading] = useState(true);
  const [toolStates, setToolStates] = useState<Record<string, ToolState>>({});
  const inFlight = useRef<Set<string>>(new Set());
  const [saving, setSaving] = useState(false);
  const [workspaceBusy, setWorkspaceBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Fill model defaults for a new task once the shared settings snapshot is
  // available. Existing tasks keep exactly what they were saved with.
  useEffect(() => {
    if (task || !settings) return;
    setDraft((previous) => {
      if (previous.engineConfig.engine === "remote") {
        if (previous.engineConfig.remoteProfileId) return previous;
        const fallback =
          settings.active_remote_profile_id ??
          settings.remote_profiles?.[0]?.id ??
          null;
        if (!fallback) return previous;
        return {
          ...previous,
          engineConfig: {
            ...previous.engineConfig,
            remoteProfileId: fallback,
          },
        };
      }
      if (previous.engineConfig.modelPath) return previous;
      // When settings arrive after the editor opens, pick the engine that
      // already has a model configured instead of leaving Janas empty.
      const switchToLlama =
        previous.engineConfig.engine === "janas" &&
        !settings.model_path &&
        Boolean(settings.llama_model_path);
      const engine = switchToLlama
        ? "llama"
        : previous.engineConfig.engine;
      const llama = engine === "llama";
      return {
        ...previous,
        engineConfig: {
          ...previous.engineConfig,
          engine,
          modelPath: llama
            ? settings.llama_model_path
            : settings.model_path,
          mmprojPath: llama
            ? previous.engineConfig.mmprojPath ||
              settings.llama_mmproj_path ||
              ""
            : (previous.engineConfig.mmprojPath ?? ""),
          draftPath: llama
            ? previous.engineConfig.draftPath ||
              settings.llama_draft_path ||
              ""
            : (previous.engineConfig.draftPath ?? ""),
          mtpPath: llama
            ? previous.engineConfig.mtpPath ||
              settings.llama_mtp_path ||
              ""
            : (previous.engineConfig.mtpPath ?? ""),
          draftMax: llama
            ? (previous.engineConfig.draftMax ?? settings.llama_draft_max)
            : previous.engineConfig.draftMax,
          contextSize: llama
            ? (previous.engineConfig.contextSize ?? settings.llama_ctx_size)
            : (previous.engineConfig.contextSize ?? settings.ctx_size),
        },
      };
    });
  }, [settings, task]);

  useEffect(() => {
    let cancelled = false;
    void Promise.all([api.scanLocalModels(), api.libraryModels()])
      .then(([jns, gguf]) => {
        if (!cancelled) setModels({ jns, gguf });
      })
      .catch(() => undefined)
      .finally(() => {
        if (!cancelled) setModelsLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [onClose]);

  const probe = useCallback(
    async (serverId: string, input: McpServerInput) => {
      if (inFlight.current.has(serverId)) return;
      inFlight.current.add(serverId);
      setToolStates((previous) => ({
        ...previous,
        [serverId]: { status: "loading" },
      }));
      try {
        const result = await api.mcpProbe(input);
        if (result.ok) {
          setToolStates((previous) => ({
            ...previous,
            [serverId]: {
              status: "ready",
              tools: result.tools.map((tool) => ({
                name: tool.name,
                description: tool.description,
              })),
            },
          }));
        } else {
          setToolStates((previous) => ({
            ...previous,
            [serverId]: {
              status: "error",
              message: result.message || "Could not list tools.",
            },
          }));
        }
      } catch (err) {
        setToolStates((previous) => ({
          ...previous,
          [serverId]: { status: "error", message: errorMessage(err) },
        }));
      } finally {
        inFlight.current.delete(serverId);
      }
    },
    [],
  );

  // Probe every scoped server once so the explicit tool checkboxes exist.
  useEffect(() => {
    for (const scope of draft.mcpToolScopes) {
      if (!toolStates[scope.serverId] && !inFlight.current.has(scope.serverId)) {
        void probe(scope.serverId, scopeInput(scope));
      }
    }
  }, [draft.mcpToolScopes, probe, toolStates]);

  const updateEngine = useCallback(
    (changes: Partial<ScheduleEngineConfig>) => {
      setDraft((previous) => ({
        ...previous,
        engineConfig: { ...previous.engineConfig, ...changes },
      }));
    },
    [],
  );

  const availableServers = useMemo(
    () =>
      mcpServers.filter(
        (server) => server.enabled && server.command.trim().length > 0,
      ),
    [mcpServers],
  );

  const scopeIds = useMemo(
    () => new Set(draft.mcpToolScopes.map((scope) => scope.serverId)),
    [draft.mcpToolScopes],
  );

  const includeServer = (server: McpServerConfig) => {
    setDraft((previous) => {
      if (previous.mcpToolScopes.some((s) => s.serverId === server.id)) {
        return previous;
      }
      const scope: ScheduleMcpScope = {
        serverId: server.id,
        serverName: server.name,
        command: server.command,
        args: server.args,
        env: server.env ?? "",
        cwd: server.cwd ?? "",
        allowedTools: [],
      };
      return { ...previous, mcpToolScopes: [...previous.mcpToolScopes, scope] };
    });
    if (!toolStates[server.id]) {
      void probe(server.id, serverInput(server));
    }
  };

  const excludeServer = (serverId: string) => {
    setDraft((previous) => ({
      ...previous,
      mcpToolScopes: previous.mcpToolScopes.filter(
        (scope) => scope.serverId !== serverId,
      ),
    }));
  };

  const toggleTool = (serverId: string, toolName: string) => {
    setDraft((previous) => ({
      ...previous,
      mcpToolScopes: previous.mcpToolScopes.map((scope) =>
        scope.serverId === serverId
          ? {
              ...scope,
              allowedTools: scope.allowedTools.includes(toolName)
                ? scope.allowedTools.filter((name) => name !== toolName)
                : [...scope.allowedTools, toolName],
            }
          : scope,
      ),
    }));
  };

  const pickWorkspace = async () => {
    try {
      const picked = await open({ multiple: false, directory: true });
      if (typeof picked !== "string") return;
      setWorkspaceBusy(true);
      const canonical = await api.agentValidateWorkspace(picked);
      if (canonical) {
        setDraft((previous) => ({ ...previous, workspaceId: canonical }));
        setError(null);
      } else {
        setError("That folder could not be used as a workspace.");
      }
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setWorkspaceBusy(false);
    }
  };

  const changeEngine = (engine: EngineKind) => {
    if (engine === "remote") {
      const profiles = settings?.remote_profiles ?? [];
      const current = draft.engineConfig.remoteProfileId ?? null;
      const fallback =
        current && profiles.some((profile) => profile.id === current)
          ? current
          : (profiles.find(
              (profile) => profile.id === settings?.active_remote_profile_id,
            )?.id ??
            profiles[0]?.id ??
            null);
      updateEngine({
        engine,
        modelPath: "",
        remoteProfileId: fallback,
        remoteModelId: draft.engineConfig.remoteModelId ?? "",
        mmprojPath: "",
        draftPath: "",
        mtpPath: "",
        draftMax: null,
        contextSize: null,
      });
      return;
    }
    const llama = engine === "llama";
    updateEngine({
      engine,
      remoteProfileId: null,
      remoteModelId: null,
      modelPath: llama
        ? (settings?.llama_model_path ?? "")
        : (settings?.model_path ?? ""),
      mmprojPath: llama
        ? (draft.engineConfig.mmprojPath || settings?.llama_mmproj_path || "")
        : (draft.engineConfig.mmprojPath ?? ""),
      draftPath: llama
        ? (draft.engineConfig.draftPath || settings?.llama_draft_path || "")
        : (draft.engineConfig.draftPath ?? ""),
      mtpPath: llama
        ? (draft.engineConfig.mtpPath || settings?.llama_mtp_path || "")
        : (draft.engineConfig.mtpPath ?? ""),
      draftMax: llama
        ? (draft.engineConfig.draftMax ?? settings?.llama_draft_max ?? null)
        : draft.engineConfig.draftMax,
      contextSize: llama
        ? (settings?.llama_ctx_size ?? 16384)
        : (settings?.ctx_size ?? 16384),
    });
  };

  const modelOptions = useMemo(() => {
    const engine = draft.engineConfig.engine;
    if (engine === "remote") return [];
    const paths: string[] = [];
    const add = (path: string | null | undefined) => {
      if (path && !paths.includes(path)) paths.push(path);
    };
    if (engine === "llama") {
      add(settings?.llama_model_path);
      for (const model of models.gguf) {
        if (
          model.lora ||
          model.mmproj ||
          model.mtp_sidecar ||
          model.mtp_head ||
          !model.path.toLowerCase().endsWith(".gguf")
        ) {
          continue;
        }
        add(model.path);
      }
    } else {
      add(settings?.model_path);
      for (const model of models.jns) add(model.path);
    }
    add(draft.engineConfig.modelPath);
    return paths;
  }, [
    draft.engineConfig.engine,
    draft.engineConfig.modelPath,
    models,
    settings,
  ]);

  const renderScopeTools = (scope: ScheduleMcpScope) => {
    const state = toolStates[scope.serverId];
    return (
      <div className="mt-2 space-y-1.5 rounded-lg border border-white/5 bg-ink-950/60 p-2.5">
        {!state || state.status === "loading" ? (
          <p className="flex items-center gap-1.5 text-[10.5px] text-slate-500">
            <Loader2 className="h-3 w-3 animate-spin" />
            Listing tools…
          </p>
        ) : null}
        {state?.status === "error" ? (
          <div className="flex items-start justify-between gap-2 text-[10.5px] text-rose-300">
            <span className="leading-4">{state.message}</span>
            <button
              type="button"
              onClick={() => void probe(scope.serverId, scopeInput(scope))}
              className="shrink-0 rounded px-1.5 py-0.5 text-[10px] text-slate-400 transition hover:bg-white/5 hover:text-slate-200"
            >
              Retry
            </button>
          </div>
        ) : null}
        {state?.status === "ready" ? (
          state.tools.length === 0 ? (
            <p className="text-[10.5px] text-slate-500">
              This server advertised no tools.
            </p>
          ) : (
            <div className="space-y-1">
              {state.tools.map((tool) => {
                const checked = scope.allowedTools.includes(tool.name);
                return (
                  <label
                    key={tool.name}
                    className="flex cursor-pointer items-start gap-2 rounded-md px-1.5 py-1 hover:bg-white/[0.03]"
                  >
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() => toggleTool(scope.serverId, tool.name)}
                      className="mt-0.5 h-3.5 w-3.5 accent-acid-400"
                    />
                    <span className="min-w-0">
                      <span className="block font-mono text-[10.5px] text-slate-200">
                        {tool.name}
                      </span>
                      {tool.description ? (
                        <span className="line-clamp-2 block text-[10px] leading-4 text-slate-500">
                          {tool.description}
                        </span>
                      ) : null}
                    </span>
                  </label>
                );
              })}
            </div>
          )
        ) : null}
        <p className="text-[10px] leading-4 text-slate-600">
          {scope.allowedTools.length === 0
            ? "No tools selected: this server exposes nothing to the scheduled run."
            : `${scope.allowedTools.length} tool${
                scope.allowedTools.length === 1 ? "" : "s"
              } allowed. Mutating MCP tools that need approval are skipped.`}
        </p>
      </div>
    );
  };

  const handleSave = async () => {
    setError(null);
    const name = draft.name.trim();
    if (!name) {
      setError("Give the timer a name.");
      return;
    }
    if (!draft.startingPrompt.trim()) {
      setError("The starting prompt cannot be empty.");
      return;
    }
    if (
      draft.engineConfig.engine === "remote" &&
      !draft.engineConfig.remoteProfileId?.trim()
    ) {
      setError("Choose a Remote Link profile for this timer.");
      return;
    }
    if (draft.scheduleType === "interval" && draft.intervalMinutes < 1) {
      setError("Interval must be at least 1 minute.");
      return;
    }
    if (
      draft.scheduleType === "daily" &&
      !/^\d{2}:\d{2}$/.test(draft.dailyTime)
    ) {
      setError("Pick a daily time in HH:MM format.");
      return;
    }
    if (draft.scheduleType === "once" && draft.onceAt == null) {
      setError("Pick the local date and time for a one-time timer.");
      return;
    }
    if (
      !Number.isFinite(draft.maxAgentSteps) ||
      draft.maxAgentSteps < 1 ||
      !Number.isFinite(draft.executionTimeoutSeconds) ||
      draft.executionTimeoutSeconds < 10
    ) {
      setError("Check the unattended step limit and timeout values.");
      return;
    }

    const scopes = draft.mcpToolScopes.map((scope) => {
      const server = mcpServers.find((item) => item.id === scope.serverId);
      if (!server) return scope;
      return {
        ...scope,
        serverName: server.name,
        command: server.command,
        args: server.args,
        env: server.env ?? "",
        cwd: server.cwd ?? "",
      };
    });

    setSaving(true);
    try {
      const saved = await api.scheduleSave({
        ...draft,
        name,
        startingPrompt: draft.startingPrompt.trim(),
        workspaceId: draft.workspaceId.trim(),
        mcpToolScopes: scopes,
      });
      onSaved(saved);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setSaving(false);
    }
  };

  const intervalValue =
    intervalUnit === "hours"
      ? Math.max(1, Math.round(draft.intervalMinutes / 60))
      : Math.max(1, draft.intervalMinutes);
  const engineConfig = draft.engineConfig;
  const isLlama = engineConfig.engine === "llama";
  const isRemote = engineConfig.engine === "remote";
  const remoteProfiles = settings?.remote_profiles ?? [];
  const remoteProfileId = engineConfig.remoteProfileId ?? "";
  const activeRemoteProfile =
    remoteProfiles.find((profile) => profile.id === remoteProfileId) ?? null;
  const remoteModels = useRemoteModels(isRemote ? remoteProfileId : null);
  const orphanScopes = draft.mcpToolScopes.filter(
    (scope) => !availableServers.some((server) => server.id === scope.serverId),
  );

  return (
    <div
      className="fixed inset-0 z-[60] flex items-center justify-center bg-ink-950/80 p-4 backdrop-blur-sm"
      role="dialog"
      aria-modal="true"
      aria-labelledby="schedule-editor-title"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <div className="panel flex max-h-[90vh] w-full max-w-3xl flex-col overflow-hidden bg-ink-900 shadow-panel animate-fade-in">
        <div className="flex items-start justify-between gap-4 border-b border-white/5 px-5 py-4">
          <div>
            <p className="text-[10px] uppercase tracking-[0.16em] text-slate-500">
              Agent Wakeup Timer
            </p>
            <h2
              id="schedule-editor-title"
              className="mt-1 text-base font-semibold text-white"
            >
              {task ? "Edit schedule" : "New schedule"}
            </h2>
            <p className="mt-1 text-[10.5px] leading-5 text-slate-500">
              The model loads only when this timer fires and runs in its own
              audit chat.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1 text-slate-500 transition hover:bg-white/5 hover:text-slate-200"
            aria-label="Close schedule editor"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="min-h-0 flex-1 space-y-4 overflow-y-auto px-5 py-4">
          {error ? (
            <div className="rounded-lg border border-rose-400/20 bg-rose-500/10 px-3 py-2 text-[11px] leading-5 text-rose-300">
              {error}
            </div>
          ) : null}

          <Section title="Task">
            <Field label="Name">
              <input
                type="text"
                value={draft.name}
                onChange={(event) =>
                  setDraft((previous) => ({
                    ...previous,
                    name: event.target.value,
                  }))
                }
                placeholder="Morning Repo & System Digest"
                className={inputClass}
              />
            </Field>
            <Toggle
              checked={draft.enabled}
              onChange={(enabled) =>
                setDraft((previous) => ({ ...previous, enabled }))
              }
              label="Enabled"
              description="Disabled timers stay saved but never fire."
            />
            <Field
              label="Starting prompt"
              hint="Injected as the user request that starts the unattended agent run."
            >
              <textarea
                value={draft.startingPrompt}
                onChange={(event) =>
                  setDraft((previous) => ({
                    ...previous,
                    startingPrompt: event.target.value,
                  }))
                }
                rows={4}
                placeholder="Summarize the repository changes since yesterday and list open TODOs."
                className={cn(inputClass, "resize-y leading-5")}
              />
            </Field>
          </Section>

          <Section title="Schedule">
            <div className="grid grid-cols-3 gap-2">
              {SCHEDULE_TYPES.map((type) => {
                const active = draft.scheduleType === type.value;
                return (
                  <button
                    key={type.value}
                    type="button"
                    onClick={() =>
                      setDraft((previous) => ({
                        ...previous,
                        scheduleType: type.value,
                      }))
                    }
                    className={cn(
                      "rounded-lg border px-3 py-2 text-left transition",
                      active
                        ? "border-acid-400/40 bg-acid-400/10 text-white"
                        : "border-white/10 bg-white/[0.02] text-slate-400 hover:border-white/20",
                    )}
                  >
                    <span className="block text-xs font-medium">
                      {type.label}
                    </span>
                    <span className="mt-0.5 block text-[10px] leading-4 text-slate-500">
                      {type.hint}
                    </span>
                  </button>
                );
              })}
            </div>

            {draft.scheduleType === "interval" ? (
              <div className="grid gap-3 sm:grid-cols-2">
                <Field label="Interval">
                  <input
                    type="number"
                    min={1}
                    value={intervalValue}
                    onChange={(event) => {
                      const parsed = Math.max(
                        1,
                        Math.floor(Number(event.target.value) || 1),
                      );
                      setDraft((previous) => ({
                        ...previous,
                        intervalMinutes:
                          intervalUnit === "hours" ? parsed * 60 : parsed,
                      }));
                    }}
                    className={inputClass}
                  />
                </Field>
                <Field label="Unit">
                  <div className="flex gap-1.5">
                    {(["minutes", "hours"] as const).map((unit) => (
                      <button
                        key={unit}
                        type="button"
                        onClick={() => setIntervalUnit(unit)}
                        className={cn(
                          "h-[34px] flex-1 rounded-lg border text-xs transition",
                          intervalUnit === unit
                            ? "border-acid-400/40 bg-acid-400/10 text-white"
                            : "border-white/10 bg-white/[0.02] text-slate-400 hover:border-white/20",
                        )}
                      >
                        {unit === "minutes" ? "Minutes" : "Hours"}
                      </button>
                    ))}
                  </div>
                </Field>
              </div>
            ) : null}

            {draft.scheduleType === "daily" ? (
              <div className="space-y-3">
                <Field label="Local time (HH:MM)">
                  <input
                    type="time"
                    value={draft.dailyTime}
                    onChange={(event) =>
                      setDraft((previous) => ({
                        ...previous,
                        dailyTime: event.target.value,
                      }))
                    }
                    className={cn(inputClass, "max-w-[180px]")}
                  />
                </Field>
                <div className="space-y-1.5">
                  <span className="block text-[10px] font-medium uppercase tracking-[0.12em] text-slate-500">
                    Days of week
                  </span>
                  <div className="flex flex-wrap gap-1.5">
                    {WEEKDAYS.map((day) => {
                      const active = draft.daysOfWeek.includes(day.value);
                      return (
                        <button
                          key={day.value}
                          type="button"
                          onClick={() =>
                            setDraft((previous) => ({
                              ...previous,
                              daysOfWeek: active
                                ? previous.daysOfWeek.filter(
                                    (value) => value !== day.value,
                                  )
                                : [...previous.daysOfWeek, day.value].sort(
                                    (left, right) => left - right,
                                  ),
                            }))
                          }
                          className={cn(
                            "rounded-lg border px-2.5 py-1.5 text-[11px] transition",
                            active
                              ? "border-acid-400/40 bg-acid-400/10 text-white"
                              : "border-white/10 bg-white/[0.02] text-slate-400 hover:border-white/20",
                          )}
                        >
                          {day.label}
                        </button>
                      );
                    })}
                  </div>
                  <p className="text-[10px] leading-4 text-slate-600">
                    No days selected means every day.
                  </p>
                </div>
              </div>
            ) : null}

            {draft.scheduleType === "once" ? (
              <Field label="Local date and time">
                <input
                  type="datetime-local"
                  value={toLocalInputValue(draft.onceAt)}
                  onChange={(event) =>
                    setDraft((previous) => ({
                      ...previous,
                      onceAt: fromLocalInputValue(event.target.value),
                    }))
                  }
                  className={cn(inputClass, "max-w-[260px]")}
                />
              </Field>
            ) : null}

            <Toggle
              checked={draft.runIfMissed}
              onChange={(runIfMissed) =>
                setDraft((previous) => ({ ...previous, runIfMissed }))
              }
              label="Run if missed"
              description="After sleep or app downtime, run one catch-up pass instead of marking it skipped."
            />
          </Section>

          <Section
            title="Model & engine"
            description="The engine is started on demand and kept only as long as the task needs it."
          >
            <div className="grid gap-3 sm:grid-cols-2">
              <Field label="Engine">
                <select
                  value={engineConfig.engine}
                  onChange={(event) =>
                    changeEngine(event.target.value as EngineKind)
                  }
                  className={inputClass}
                >
                  <option value="janas">Janas</option>
                  <option value="llama">llama.cpp</option>
                  <option value="remote">Remote Link</option>
                </select>
              </Field>
              {isRemote ? (
                <Field label="Remote Link profile">
                  <select
                    aria-label="Remote Link profile"
                    value={remoteProfileId}
                    onChange={(event) =>
                      updateEngine({
                        remoteProfileId: event.target.value || null,
                      })
                    }
                    className={inputClass}
                  >
                    {remoteProfiles.length === 0 ? (
                      <option value="">No saved Link profiles</option>
                    ) : null}
                    {remoteProfiles.map((profile) => (
                      <option key={profile.id} value={profile.id}>
                        {profile.name}
                      </option>
                    ))}
                  </select>
                </Field>
              ) : (
              <Field label="Model">
                <select
                  value={engineConfig.modelPath}
                  onChange={(event) =>
                    updateEngine({ modelPath: event.target.value })
                  }
                  className={inputClass}
                  disabled={modelsLoading && modelOptions.length === 0}
                >
                  <option value="">Use current configured model</option>
                  {modelOptions.map((path) => (
                    <option key={path} value={path}>
                      {basename(path)}
                    </option>
                  ))}
                </select>
              </Field>
              )}
            </div>
            {isRemote ? (
              <>
                <Field label="Model ID override">
                  <input
                    type="text"
                    aria-label="Remote model ID"
                    list={`schedule-remote-models-${remoteProfileId || "none"}`}
                    value={engineConfig.remoteModelId ?? ""}
                    onChange={(event) =>
                      updateEngine({ remoteModelId: event.target.value })
                    }
                    placeholder={
                      activeRemoteProfile?.default_model ||
                      "Use profile default model"
                    }
                    spellCheck={false}
                    className={cn(inputClass, "font-mono text-[10.5px]")}
                  />
                  <datalist
                    id={`schedule-remote-models-${remoteProfileId || "none"}`}
                  >
                    {remoteModels.map((model) => (
                      <option key={model.id} value={model.id} />
                    ))}
                  </datalist>
                </Field>
                <p className="text-[10px] leading-4 text-slate-600">
                  Empty uses the profile's default model. The Link connects on
                  demand when the timer fires.
                </p>
                {remoteProfiles.length === 0 ? (
                  <p className="text-[10px] leading-4 text-amber-300/80">
                    Add a Remote Link profile in Engine Settings → Link first.
                  </p>
                ) : null}
              </>
            ) : (
              <>
            {engineConfig.modelPath ? (
              <p className="break-all font-mono text-[10px] leading-4 text-slate-600">
                {engineConfig.modelPath}
              </p>
            ) : (
              <p className="text-[10px] leading-4 text-slate-600">
                Empty uses the model currently selected in Settings for the
                chosen engine.
              </p>
            )}

            {isLlama ? (
              <div className="grid gap-3 sm:grid-cols-2">
                <Field label="Vision projector (mmproj)">
                  <input
                    type="text"
                    value={engineConfig.mmprojPath ?? ""}
                    onChange={(event) =>
                      updateEngine({ mmprojPath: event.target.value })
                    }
                    placeholder="Optional mmproj path"
                    className={cn(inputClass, "font-mono text-[10.5px]")}
                  />
                </Field>
                <Field label="Draft model">
                  <input
                    type="text"
                    value={engineConfig.draftPath ?? ""}
                    onChange={(event) =>
                      updateEngine({ draftPath: event.target.value })
                    }
                    placeholder="Optional speculative draft path"
                    className={cn(inputClass, "font-mono text-[10.5px]")}
                  />
                </Field>
                <Field label="MTP head">
                  <input
                    type="text"
                    value={engineConfig.mtpPath ?? ""}
                    onChange={(event) =>
                      updateEngine({ mtpPath: event.target.value })
                    }
                    placeholder="Optional MTP path"
                    className={cn(inputClass, "font-mono text-[10.5px]")}
                  />
                </Field>
                <div className="grid grid-cols-2 gap-3">
                  <Field label="Draft max">
                    <input
                      type="number"
                      min={1}
                      value={engineConfig.draftMax ?? ""}
                      onChange={(event) =>
                        updateEngine({
                          draftMax: parseOptionalNumber(event.target.value),
                        })
                      }
                      className={inputClass}
                    />
                  </Field>
                  <Field label="Context size">
                    <input
                      type="number"
                      min={512}
                      value={engineConfig.contextSize ?? ""}
                      onChange={(event) =>
                        updateEngine({
                          contextSize: parseOptionalNumber(event.target.value),
                        })
                      }
                      className={inputClass}
                    />
                  </Field>
                </div>
              </div>
            ) : (
              <Field label="Context size">
                <input
                  type="number"
                  min={512}
                  value={engineConfig.contextSize ?? ""}
                  onChange={(event) =>
                    updateEngine({
                      contextSize: parseOptionalNumber(event.target.value),
                    })
                  }
                  className={cn(inputClass, "max-w-[180px]")}
                />
              </Field>
            )}
              </>
            )}

            <div className="grid gap-3 sm:grid-cols-4">
              <Field label="Temperature">
                <input
                  type="number"
                  step={0.05}
                  min={0}
                  max={2}
                  value={engineConfig.temperature}
                  onChange={(event) =>
                    updateEngine({
                      temperature: Number(event.target.value) || 0,
                    })
                  }
                  className={inputClass}
                />
              </Field>
              <Field label="Top P">
                <input
                  type="number"
                  step={0.05}
                  min={0}
                  max={1}
                  value={engineConfig.topP}
                  onChange={(event) =>
                    updateEngine({ topP: Number(event.target.value) || 0 })
                  }
                  className={inputClass}
                />
              </Field>
              <Field label="Top K">
                <input
                  type="number"
                  min={1}
                  value={engineConfig.topK}
                  onChange={(event) =>
                    updateEngine({
                      topK: Math.max(1, Number(event.target.value) || 1),
                    })
                  }
                  className={inputClass}
                />
              </Field>
              <Field label="Max tokens">
                <input
                  type="number"
                  min={1}
                  value={engineConfig.maxTokens ?? ""}
                  onChange={(event) =>
                    updateEngine({
                      maxTokens: parseOptionalNumber(event.target.value),
                    })
                  }
                  className={inputClass}
                />
              </Field>
            </div>

            <Field label="Extra system prompt">
              <textarea
                value={engineConfig.systemPrompt ?? ""}
                onChange={(event) =>
                  updateEngine({ systemPrompt: event.target.value })
                }
                rows={2}
                placeholder="Optional instructions for this scheduled run only."
                className={cn(inputClass, "resize-y leading-5")}
              />
            </Field>
          </Section>

          <Section
            title="Workspace & tools"
            description="Least privilege: only the checked MCP tools are exposed to this timer."
          >
            <Field
              label="Workspace folder"
              hint="Built-in file and shell tools are pinned inside this folder. Leave empty for read-only chat tools."
            >
              <div className="flex gap-2">
                <input
                  type="text"
                  value={draft.workspaceId}
                  onChange={(event) =>
                    setDraft((previous) => ({
                      ...previous,
                      workspaceId: event.target.value,
                    }))
                  }
                  placeholder="/path/to/project"
                  className={cn(inputClass, "font-mono text-[10.5px]")}
                />
                <Button
                  size="sm"
                  variant="secondary"
                  busy={workspaceBusy}
                  onClick={() => void pickWorkspace()}
                  icon={<FolderOpen className="h-3.5 w-3.5" />}
                  className="h-[34px] shrink-0"
                >
                  Browse
                </Button>
                {draft.workspaceId ? (
                  <Button
                    size="sm"
                    variant="ghost"
                    onClick={() =>
                      setDraft((previous) => ({
                        ...previous,
                        workspaceId: "",
                      }))
                    }
                    className="h-[34px] shrink-0"
                  >
                    Clear
                  </Button>
                ) : null}
              </div>
            </Field>

            <Field label="Unattended tool policy">
              <select
                value={engineConfig.approvalPolicy ?? "destructive"}
                onChange={(event) =>
                  updateEngine({
                    approvalPolicy: event.target.value as AgentApprovalPolicy,
                  })
                }
                className={inputClass}
              >
                <option value="destructive">
                  Read-only & workspace edits; skip shell commands & mutating tools
                </option>
                <option value="auto">
                  Allow workspace edits & shell; skip irreversible & mutating MCP tools
                </option>
              </select>
            </Field>

            <div className="space-y-2">
              <span className="block text-[10px] font-medium uppercase tracking-[0.12em] text-slate-500">
                MCP servers & allowed tools
              </span>
              {availableServers.length === 0 && orphanScopes.length === 0 ? (
                <p className="rounded-lg border border-white/5 bg-ink-950/50 px-3 py-2 text-[10.5px] leading-4 text-slate-500">
                  No enabled MCP servers in the MCP Hub. Add one there to grant
                  explicit tools to a timer.
                </p>
              ) : null}

              {availableServers.map((server) => {
                const included = scopeIds.has(server.id);
                const scope = draft.mcpToolScopes.find(
                  (item) => item.serverId === server.id,
                );
                return (
                  <div
                    key={server.id}
                    className="rounded-lg border border-white/5 bg-ink-950/40 p-2.5"
                  >
                    <div className="flex items-start justify-between gap-2">
                      <label className="flex min-w-0 flex-1 cursor-pointer items-start gap-2">
                        <input
                          type="checkbox"
                          checked={included}
                          onChange={() =>
                            included
                              ? excludeServer(server.id)
                              : includeServer(server)
                          }
                          className="mt-0.5 h-3.5 w-3.5 accent-acid-400"
                        />
                        <span className="min-w-0">
                          <span className="block truncate text-xs font-medium text-slate-200">
                            {server.name}
                          </span>
                          <span className="block truncate font-mono text-[10px] text-slate-600">
                            {server.command} {server.args.join(" ")}
                          </span>
                        </span>
                      </label>
                      {included && scope ? (
                        <button
                          type="button"
                          onClick={() => void probe(server.id, serverInput(server))}
                          className="rounded p-1 text-slate-500 transition hover:bg-white/5 hover:text-slate-200"
                          aria-label={`Refresh tools for ${server.name}`}
                          title="Refresh tools"
                        >
                          <RefreshCw className="h-3 w-3" />
                        </button>
                      ) : null}
                    </div>
                    {included && scope ? renderScopeTools(scope) : null}
                  </div>
                );
              })}

              {orphanScopes.map((scope) => (
                <div
                  key={scope.serverId}
                  className="rounded-lg border border-amber-400/15 bg-amber-400/[0.03] p-2.5"
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <span className="block truncate text-xs font-medium text-slate-200">
                        {scope.serverName || scope.serverId}
                      </span>
                      <span className="block text-[10px] text-amber-300/80">
                        Saved launch snapshot (server is disabled or removed
                        from MCP Hub)
                      </span>
                    </div>
                    <button
                      type="button"
                      onClick={() => excludeServer(scope.serverId)}
                      className="rounded p-1 text-slate-500 transition hover:bg-white/5 hover:text-slate-200"
                      aria-label={`Remove ${scope.serverName || scope.serverId}`}
                    >
                      <X className="h-3.5 w-3.5" />
                    </button>
                  </div>
                  {renderScopeTools(scope)}
                </div>
              ))}
            </div>
          </Section>

          <Section
            title="Unattended guardrails"
            description="Limits that stop a scheduled run while nobody is watching."
          >
            <div className="grid gap-3 sm:grid-cols-2">
              <Field
                label="Max agent steps"
                hint="Default 10. The run stops when this many tool steps are used."
              >
                <input
                  type="number"
                  min={1}
                  max={200}
                  value={draft.maxAgentSteps}
                  onChange={(event) =>
                    setDraft((previous) => ({
                      ...previous,
                      maxAgentSteps: Math.max(
                        1,
                        Math.floor(Number(event.target.value) || 1),
                      ),
                    }))
                  }
                  className={inputClass}
                />
              </Field>
              <Field
                label="Execution timeout (seconds)"
                hint="Default 300. The run is cancelled when this time is spent."
              >
                <input
                  type="number"
                  min={10}
                  max={7200}
                  value={draft.executionTimeoutSeconds}
                  onChange={(event) =>
                    setDraft((previous) => ({
                      ...previous,
                      executionTimeoutSeconds: Math.max(
                        10,
                        Math.floor(Number(event.target.value) || 10),
                      ),
                    }))
                  }
                  className={inputClass}
                />
              </Field>
              <Field
                label="Max new files / run"
                hint="Default 5 for scheduled runs. Blank uses 5; 0 disables the cap."
              >
                <input
                  type="number"
                  aria-label="Max new files per run"
                  min={0}
                  max={500}
                  placeholder="5"
                  value={draft.maxNewFilesPerRun ?? ""}
                  onChange={(event) => {
                    const parsed = parseOptionalNumber(event.target.value);
                    setDraft((previous) => ({
                      ...previous,
                      maxNewFilesPerRun:
                        parsed === null
                          ? null
                          : Math.max(0, Math.min(500, Math.round(parsed))),
                    }));
                  }}
                  className={inputClass}
                />
              </Field>
              <Field
                label="Shell file-spike limit"
                hint="Default 10 for scheduled runs. Blank uses 10; 0 disables the watchdog."
              >
                <input
                  type="number"
                  aria-label="Shell file-spike limit"
                  min={0}
                  max={500}
                  placeholder="10"
                  value={draft.shellNewFileSpikeLimit ?? ""}
                  onChange={(event) => {
                    const parsed = parseOptionalNumber(event.target.value);
                    setDraft((previous) => ({
                      ...previous,
                      shellNewFileSpikeLimit:
                        parsed === null
                          ? null
                          : Math.max(0, Math.min(500, Math.round(parsed))),
                    }));
                  }}
                  className={inputClass}
                />
              </Field>
            </div>
            <Toggle
              checked={draft.unloadAfterRun}
              onChange={(unloadAfterRun) =>
                setDraft((previous) => ({ ...previous, unloadAfterRun }))
              }
              label="Unload model after task completes"
              description="Stops the engine after the run when no user activity happened in the last 5 minutes."
            />
          </Section>
        </div>

        <div className="flex items-center justify-end gap-2 border-t border-white/5 px-5 py-3">
          <Button variant="ghost" size="sm" onClick={onClose} disabled={saving}>
            Cancel
          </Button>
          <Button
            variant="primary"
            size="sm"
            busy={saving}
            onClick={() => void handleSave()}
          >
            {task ? "Save changes" : "Create timer"}
          </Button>
        </div>
      </div>
    </div>
  );
}
