import { useCallback, useEffect, useState } from "react";
import { listen } from "@tauri-apps/api/event";
import { ask } from "@tauri-apps/plugin-dialog";
import {
  AlarmClock,
  Clock,
  Loader2,
  MessageSquare,
  Pencil,
  Play,
  Plus,
  RefreshCw,
  Trash2,
} from "lucide-react";

import { api, Events } from "../../lib/api";
import { cn } from "../../lib/cn";
import { errorMessage } from "../../lib/format";
import {
  describeSchedule,
  formatCountdown,
  formatLastRun,
  formatScheduleDateTime,
  LAST_STATUS_META,
} from "../../lib/schedules";
import type { ScheduleRunEvent, ScheduledTask } from "../../types";
import { Button } from "../ui/Button";
import { Toggle } from "../ui/Toggle";
import { ScheduleEditor } from "./ScheduleEditor";

interface SchedulesViewProps {
  onOpenSession: (sessionId: string) => void;
}

function basename(path: string): string {
  const parts = path.split(/[\\/]/);
  const last = parts[parts.length - 1];
  return last || path;
}

function engineLabel(task: ScheduledTask): string {
  if (task.engineConfig.engine === "remote") {
    const model = task.engineConfig.remoteModelId?.trim();
    return `Remote Link · ${model || "profile model"}`;
  }
  const engine = task.engineConfig.engine === "llama" ? "llama.cpp" : "Janas";
  const model = task.engineConfig.modelPath
    ? basename(task.engineConfig.modelPath)
    : "current model";
  return `${engine} · ${model}`;
}

function scopeSummary(task: ScheduledTask): string {
  if (task.mcpToolScopes.length === 0) return "No MCP tools";
  const tools = task.mcpToolScopes.reduce(
    (total, scope) => total + scope.allowedTools.length,
    0,
  );
  return `${task.mcpToolScopes.length} server${
    task.mcpToolScopes.length === 1 ? "" : "s"
  } · ${tools} tool${tools === 1 ? "" : "s"}`;
}

export function SchedulesView({ onOpenSession }: SchedulesViewProps) {
  const [tasks, setTasks] = useState<ScheduledTask[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [editorOpen, setEditorOpen] = useState(false);
  const [editingTask, setEditingTask] = useState<ScheduledTask | null>(null);
  const [now, setNow] = useState(() => Date.now());

  const load = useCallback(async (silent = false) => {
    if (!silent) setLoading(true);
    try {
      const list = await api.scheduleList();
      setTasks(list);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      if (!silent) setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  useEffect(() => {
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, []);

  useEffect(() => {
    if (!notice) return;
    const timer = window.setTimeout(() => setNotice(null), 5000);
    return () => window.clearTimeout(timer);
  }, [notice]);

  // Background runs change task state on disk. Reload on every lifecycle
  // event so the countdown and status badges stay current while visible.
  useEffect(() => {
    let disposed = false;
    const unlisteners: Array<() => void> = [];
    const attach = async () => {
      const queued = await listen<ScheduleRunEvent>(
        Events.scheduleRunQueued,
        () => void load(true),
      );
      const started = await listen<ScheduleRunEvent>(
        Events.scheduleRunStarted,
        () => void load(true),
      );
      const finished = await listen<ScheduleRunEvent>(
        Events.scheduleRunFinished,
        () => void load(true),
      );
      if (disposed) {
        queued();
        started();
        finished();
      } else {
        unlisteners.push(queued, started, finished);
      }
    };
    void attach().catch(() => undefined);
    return () => {
      disposed = true;
      for (const unlisten of unlisteners) unlisten();
    };
  }, [load]);

  const toggleEnabled = async (task: ScheduledTask) => {
    setBusyId(`toggle:${task.id}`);
    setError(null);
    try {
      await api.scheduleSave({ ...task, enabled: !task.enabled });
      await load(true);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusyId(null);
    }
  };

  const runNow = async (task: ScheduledTask) => {
    setBusyId(`run:${task.id}`);
    setError(null);
    try {
      const queued = await api.scheduleRunNow(task.id);
      setNotice(
        queued
          ? `Queued "${task.name}". It starts as soon as the engine is idle.`
          : `"${task.name}" is already queued or running.`,
      );
      await load(true);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusyId(null);
    }
  };

  const deleteTask = async (task: ScheduledTask) => {
    const confirmed = await ask(
      `Delete "${task.name}"? Its past audit chats stay in chat history.`,
      { title: "Delete timer", kind: "warning" },
    );
    if (!confirmed) return;
    setBusyId(`delete:${task.id}`);
    setError(null);
    try {
      await api.scheduleDelete(task.id);
      await load(true);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusyId(null);
    }
  };

  const openNew = () => {
    setEditingTask(null);
    setEditorOpen(true);
  };

  const openEdit = (task: ScheduledTask) => {
    setEditingTask(task);
    setEditorOpen(true);
  };

  return (
    <div className="h-full overflow-y-auto px-6 py-5">
      <div className="mx-auto max-w-5xl space-y-5">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="flex items-start gap-3">
            <span className="mt-0.5 flex h-9 w-9 items-center justify-center rounded-xl border border-acid-400/20 bg-acid-400/10 text-acid-300">
              <AlarmClock className="h-4 w-4" />
            </span>
            <div>
              <h2 className="text-sm font-semibold tracking-tight text-white">
                Schedules · Wakeup Timers
              </h2>
              <p className="mt-0.5 max-w-2xl text-[11px] leading-5 text-slate-500">
                Timed agent tasks that load a model only when they fire, run in
                an isolated audit chat, and wait for any active user session to
                finish first.
              </p>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <Button
              size="sm"
              variant="secondary"
              busy={loading}
              onClick={() => void load()}
              icon={<RefreshCw className="h-3.5 w-3.5" />}
            >
              Refresh
            </Button>
            <Button
              size="sm"
              variant="primary"
              onClick={openNew}
              icon={<Plus className="h-3.5 w-3.5" />}
            >
              New timer
            </Button>
          </div>
        </div>

        {error ? (
          <div className="rounded-xl border border-rose-400/20 bg-rose-500/10 px-4 py-2.5 text-[11px] leading-5 text-rose-300">
            {error}
          </div>
        ) : null}
        {notice ? (
          <div className="rounded-xl border border-acid-400/20 bg-acid-400/10 px-4 py-2.5 text-[11px] leading-5 text-acid-200">
            {notice}
          </div>
        ) : null}

        {loading && tasks.length === 0 ? (
          <div className="flex items-center gap-2 rounded-xl border border-white/5 bg-ink-900/60 px-4 py-6 text-xs text-slate-500">
            <Loader2 className="h-3.5 w-3.5 animate-spin" />
            Loading schedules…
          </div>
        ) : null}

        {!loading && tasks.length === 0 ? (
          <div className="panel flex flex-col items-center gap-3 bg-ink-900 px-6 py-12 text-center">
            <span className="flex h-11 w-11 items-center justify-center rounded-2xl border border-white/10 bg-white/[0.03] text-slate-400">
              <AlarmClock className="h-5 w-5" />
            </span>
            <div>
              <p className="text-sm font-medium text-slate-200">
                No wakeup timers yet
              </p>
              <p className="mt-1 max-w-md text-[11px] leading-5 text-slate-500">
                Create a timer to run a prompt on a schedule, for example a
                morning repository and system digest. Each run starts a new
                chat labeled [Auto] so every action stays auditable.
              </p>
            </div>
            <Button
              size="sm"
              variant="primary"
              onClick={openNew}
              icon={<Plus className="h-3.5 w-3.5" />}
            >
              Create your first timer
            </Button>
          </div>
        ) : null}

        {tasks.length > 0 ? (
          <div className="grid gap-4 lg:grid-cols-2">
            {tasks.map((task) => {
              const statusMeta = task.lastStatus
                ? LAST_STATUS_META[task.lastStatus]
                : null;
              const toggleBusy = busyId === `toggle:${task.id}`;
              const runBusy = busyId === `run:${task.id}`;
              const deleteBusy = busyId === `delete:${task.id}`;
              return (
                <article
                  key={task.id}
                  className={cn(
                    "panel flex flex-col gap-4 bg-ink-900 p-4 transition",
                    !task.enabled && "opacity-75",
                  )}
                >
                  <Toggle
                    checked={task.enabled}
                    disabled={toggleBusy}
                    onChange={() => void toggleEnabled(task)}
                    label={task.name}
                    description={describeSchedule(task)}
                  />

                  <div className="grid grid-cols-2 gap-3">
                    <div className="rounded-xl border border-white/5 bg-ink-950/50 px-3 py-2.5">
                      <p className="text-[9.5px] uppercase tracking-[0.14em] text-slate-600">
                        Next run
                      </p>
                      <p className="mt-1 flex items-center gap-1.5 text-xs font-medium text-slate-200">
                        <Clock className="h-3 w-3 text-acid-400" />
                        {formatCountdown(task.nextRunAt, task.enabled, now)}
                      </p>
                      <p className="mt-0.5 truncate text-[10px] text-slate-500">
                        {task.enabled && task.nextRunAt
                          ? formatScheduleDateTime(task.nextRunAt)
                          : task.scheduleType === "once" &&
                              task.enabled &&
                              task.nextRunAt == null
                            ? "One-time timer done"
                            : "No upcoming run"}
                      </p>
                    </div>
                    <div className="rounded-xl border border-white/5 bg-ink-950/50 px-3 py-2.5">
                      <p className="text-[9.5px] uppercase tracking-[0.14em] text-slate-600">
                        Last run
                      </p>
                      <div className="mt-1 flex flex-wrap items-center gap-1.5">
                        {statusMeta ? (
                          <span
                            className={cn(
                              "inline-flex items-center rounded-full border px-2 py-0.5 text-[9.5px] font-medium uppercase tracking-wide",
                              statusMeta.className,
                            )}
                          >
                            {statusMeta.label}
                          </span>
                        ) : (
                          <span className="text-[10.5px] text-slate-600">
                            Never run
                          </span>
                        )}
                      </div>
                      <p className="mt-1 truncate text-[10px] text-slate-500">
                        {formatLastRun(task.lastRunAt)}
                      </p>
                    </div>
                  </div>

                  {task.lastError ? (
                    <p className="line-clamp-2 rounded-lg border border-rose-400/10 bg-rose-500/5 px-3 py-2 text-[10.5px] leading-4 text-rose-300/90">
                      {task.lastError}
                    </p>
                  ) : null}

                  <div className="flex flex-wrap gap-x-4 gap-y-1 text-[10px] text-slate-500">
                    <span>{engineLabel(task)}</span>
                    <span>
                      {task.workspaceId
                        ? `Workspace: ${basename(task.workspaceId)}`
                        : "No workspace"}
                    </span>
                    <span>{scopeSummary(task)}</span>
                    <span>
                      {task.maxAgentSteps} steps · {task.executionTimeoutSeconds}
                      s limit
                    </span>
                    <span>
                      {task.unloadAfterRun
                        ? "Unloads when idle"
                        : "Keeps model loaded"}
                    </span>
                  </div>

                  <div className="flex flex-wrap items-center gap-1.5 border-t border-white/5 pt-3">
                    <Button
                      size="sm"
                      variant="primary"
                      busy={runBusy}
                      onClick={() => void runNow(task)}
                      icon={<Play className="h-3 w-3" />}
                    >
                      Run Now
                    </Button>
                    {task.lastSessionId ? (
                      <Button
                        size="sm"
                        variant="secondary"
                        onClick={() => onOpenSession(task.lastSessionId!)}
                        icon={<MessageSquare className="h-3 w-3" />}
                      >
                        Open audit chat
                      </Button>
                    ) : null}
                    <span className="flex-1" />
                    <Button
                      size="sm"
                      variant="ghost"
                      onClick={() => openEdit(task)}
                      icon={<Pencil className="h-3 w-3" />}
                    >
                      Edit
                    </Button>
                    <Button
                      size="sm"
                      variant="ghost"
                      busy={deleteBusy}
                      onClick={() => void deleteTask(task)}
                      icon={<Trash2 className="h-3 w-3" />}
                      className="text-rose-300/80 hover:bg-rose-500/10 hover:text-rose-200"
                    >
                      Delete
                    </Button>
                  </div>
                </article>
              );
            })}
          </div>
        ) : null}
      </div>

      {editorOpen ? (
        <ScheduleEditor
          task={editingTask}
          onClose={() => setEditorOpen(false)}
          onSaved={() => {
            setEditorOpen(false);
            setEditingTask(null);
            setNotice("Schedule saved.");
            void load(true);
          }}
        />
      ) : null}
    </div>
  );
}
