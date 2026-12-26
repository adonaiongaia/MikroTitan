import { useEffect, useState } from "react";
import {
  AlertTriangle,
  Ban,
  Check,
  ChevronDown,
  Clock,
  FileText,
  Layers,
  Loader2,
  ShieldAlert,
  Sparkles,
  Undo2,
  X,
} from "lucide-react";

import { cn } from "../../lib/cn";
import type {
  AgentCompaction,
  AgentDiffPreview,
  AgentRisk,
  AgentStep,
  AgentStepStatus,
  AgentSubAgentTrace,
  AgentTrace,
  AgentUndoFile,
  AgentUndoState,
  AgentPendingApproval,
} from "../../types";

export interface AgentActions {
  approve: (
    runId: string,
    stepId: string,
    options?: { allowEdits?: boolean; alwaysAllow?: boolean },
  ) => void | Promise<void>;
  reject: (runId: string, stepId: string, feedback: string) => void | Promise<void>;
  abort: (runId: string) => void | Promise<void>;
  undo: (runId: string) => void | Promise<void>;
  undoFile: (runId: string, path: string) => void | Promise<void>;
  keepFile: (runId: string, path: string) => void | Promise<void>;
  /** Write the handoff and open a fresh chat in the same pinned scope. */
  handoff?: (runId: string) => void | Promise<void>;
}

interface AgentTraceProps {
  trace: AgentTrace;
  streaming: boolean;
  actions: AgentActions;
}

type TimelineItem =
  | { kind: "step"; step: AgentStep }
  | { kind: "compaction"; event: AgentCompaction };

function statusLabel(trace: AgentTrace): string {
  if (trace.pending) return "Waiting for approval…";
  switch (trace.status) {
    case "completed":
      return "Finished";
    case "verification_failed":
      return "Verification failed";
    case "max_iterations":
      return "Step limit reached";
    case "budget_exceeded":
      return "Budget reached";
    case "no_progress":
      return "Stopped: no progress";
    case "aborted":
      return "Stopped";
    case "error":
      return "Agent error";
    default:
      break;
  }
  if (trace.notice?.toLowerCase().includes("compacting")) {
    return "Compacting context…";
  }
  const last = trace.steps[trace.steps.length - 1];
  if (last?.status === "awaiting_approval") return "Waiting for approval…";
  if (last?.status === "running") return `Running \`${last.tool}\`…`;
  return "Thinking…";
}

function formatElapsed(ms: number): string {
  const total = Math.max(0, Math.floor(ms / 1000));
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const seconds = total % 60;
  const pad = (value: number) => String(value).padStart(2, "0");
  return hours > 0
    ? `${hours}:${pad(minutes)}:${pad(seconds)}`
    : `${minutes}:${pad(seconds)}`;
}

/** Live wall-clock time for a running trace, frozen once it finishes. */
function ElapsedLabel({ trace }: { trace: AgentTrace }) {
  const running = trace.status === "running";
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!running) return;
    const timer = window.setInterval(() => setNow(Date.now()), 1_000);
    return () => window.clearInterval(timer);
  }, [running]);
  // A terminal trace without a finish time was interrupted before one was
  // recorded; show 0:00 rather than the time since it started.
  const end = trace.finished_at ?? (running ? now : trace.started_at);
  return (
    <span title={running ? "Elapsed time" : "Total run time"}>
      {formatElapsed(end - trace.started_at)}
    </span>
  );
}

function statusTone(trace: AgentTrace): string {
  if (trace.pending) return "bg-amber-400";
  switch (trace.status) {
    case "completed":
      return "bg-emerald-400";
    case "error":
      return "bg-rose-400";
    case "verification_failed":
      return "bg-rose-400";
    case "aborted":
      return "bg-slate-500";
    case "max_iterations":
    case "budget_exceeded":
    case "no_progress":
      return "bg-amber-400";
    default:
      return "bg-acid-400 animate-pulse-soft";
  }
}

const RISK_LABEL: Record<AgentRisk, string> = {
  read_only: "read-only",
  mutating: "mutating",
  destructive: "destructive",
  irreversible: "always confirm",
};

/** Short label for the delegating tool, shown beside its iteration count. */
const SUBAGENT_LABEL: Record<string, string> = {
  explore_codebase: "Explorer",
  verify_changes: "Verifier",
  review_diff: "Reviewer",
};

const SUBAGENT_STATUS_LABEL: Record<string, string> = {
  completed: "done",
  iteration_limit: "step limit",
  error: "failed",
  aborted: "stopped",
};

function subagentBadge(trace: AgentSubAgentTrace): { label: string; title: string } {
  const name = trace.name ?? "sub-agent";
  const iterations = trace.iterations ?? 0;
  const status = trace.status ?? "completed";
  const suffix =
    status === "completed"
      ? ""
      : ` · ${SUBAGENT_STATUS_LABEL[status] ?? status}`;
  return {
    label: `${SUBAGENT_LABEL[name] ?? name} · ${iterations}${suffix}`,
    title: `Sub-agent ${name} ran ${iterations} inner ${
      iterations === 1 ? "step" : "steps"
    } (${status}).`,
  };
}

function changeKindLabel(kind: string | null | undefined): string {
  const value = (kind ?? "").trim().toLowerCase();
  return value === "created" || value === "deleted" || value === "modified"
    ? value
    : "modified";
}

const UNDO_STATE_STYLE: Record<
  AgentUndoState,
  { label: string; chip: string; dot: string }
> = {
  pending: {
    label: "Pending undo",
    chip: "border-white/10 bg-white/5 text-slate-400",
    dot: "bg-slate-500",
  },
  restored: {
    label: "Restored",
    chip: "border-emerald-400/20 bg-emerald-400/5 text-emerald-300",
    dot: "bg-emerald-400",
  },
  skipped: {
    label: "Skipped",
    chip: "border-amber-400/20 bg-amber-400/5 text-amber-300",
    dot: "bg-amber-400",
  },
  failed: {
    label: "Failed",
    chip: "border-rose-400/20 bg-rose-500/5 text-rose-300",
    dot: "bg-rose-400",
  },
  kept: {
    label: "Kept your version",
    chip: "border-sky-400/20 bg-sky-400/5 text-sky-300",
    dot: "bg-sky-400",
  },
};

function undoFilePending(file: AgentUndoFile): boolean {
  return (
    file.state === "pending" ||
    file.state === "skipped" ||
    file.state === "failed"
  );
}

function attemptTime(at: number): string {
  return new Date(at).toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

function StepIcon({ status }: { status: AgentStepStatus }) {
  if (status === "running") {
    return <Loader2 className="h-3 w-3 shrink-0 animate-spin text-acid-300" />;
  }
  if (status === "awaiting_approval") {
    return <ShieldAlert className="h-3 w-3 shrink-0 text-amber-300" />;
  }
  if (status === "succeeded") {
    return <Check className="h-3 w-3 shrink-0 text-emerald-400" />;
  }
  if (status === "rejected") {
    return <Ban className="h-3 w-3 shrink-0 text-slate-500" />;
  }
  if (status === "blocked") {
    return <AlertTriangle className="h-3 w-3 shrink-0 text-amber-400" />;
  }
  return <X className="h-3 w-3 shrink-0 text-rose-400" />;
}

function formatDuration(ms: number | null): string {
  if (ms === null) return "";
  if (ms < 1_000) return `${ms} ms`;
  return `${(ms / 1_000).toFixed(ms < 10_000 ? 1 : 0)} s`;
}

type GuardBadge = {
  label: string;
  className: string;
  title: string;
};

function guardOutputLines(output: string): string[] {
  const lines = output.split(/\r?\n/);
  if (output.trimStart().startsWith("{")) {
    try {
      const parsed = JSON.parse(output) as { error?: unknown };
      if (typeof parsed.error === "string") {
        lines.push(...parsed.error.split(/\r?\n/));
      }
    } catch {
      // Not a JSON error payload; keep the plain lines only.
    }
  }
  return lines;
}

function hasGuardMarker(lines: string[], marker: string): boolean {
  return lines.some(
    (line) => line.startsWith(marker) || line.startsWith(`⚠️ ${marker}`),
  );
}

function guardBadges(step: AgentStep): GuardBadge[] {
  const lines = guardOutputLines(step.output ?? "");
  const badges: GuardBadge[] = [];
  if (hasGuardMarker(lines, "LOOP GUARD")) {
    badges.push({
      label: "LOOP GUARD",
      className: "border-orange-400/30 bg-orange-400/10 text-orange-200",
      title: "The loop guard intercepted a repeated call or oscillating file edit.",
    });
  }
  if (hasGuardMarker(lines, "POLICY:")) {
    badges.push({
      label: "POLICY",
      className: "border-rose-400/30 bg-rose-400/10 text-rose-200",
      title: "A policy guardrail rejected this call before it touched the workspace.",
    });
  }
  if (hasGuardMarker(lines, "SYNTAX WARNING")) {
    badges.push({
      label: "SYNTAX WARNING",
      className: "border-yellow-300/30 bg-yellow-300/10 text-yellow-100",
      title: "Tree-sitter found a syntax error after this edit.",
    });
  }
  return badges;
}

function StepRow({ step }: { step: AgentStep }) {
  const subagent = step.subagent ? subagentBadge(step.subagent) : null;
  const guards = guardBadges(step);
  return (
    <li className="px-3 py-2">
      <details className="group">
        <summary className="flex cursor-pointer list-none items-center gap-2 [&::-webkit-details-marker]:hidden">
          <StepIcon status={step.status} />
          <span className="min-w-0 flex-1 truncate font-mono text-[10.5px] text-slate-300">
            {step.tool}
          </span>
          {subagent ? (
            <span
              className="shrink-0 rounded border border-sky-400/20 bg-sky-400/5 px-1 py-px text-[8px] uppercase tracking-wider text-sky-300/80"
              title={subagent.title}
            >
              {subagent.label}
            </span>
          ) : null}
          {step.risk !== "read_only" ? (
            <span className="rounded border border-amber-400/20 bg-amber-400/5 px-1 py-px text-[8px] uppercase tracking-wider text-amber-300/80">
              {RISK_LABEL[step.risk]}
            </span>
          ) : null}
          {guards.map((badge) => (
            <span
              key={badge.label}
              title={badge.title}
              className={cn(
                "shrink-0 rounded border px-1 py-px text-[8px] font-semibold uppercase tracking-wider",
                badge.className,
              )}
            >
              {badge.label}
            </span>
          ))}
          {step.truncated ? (
            <span
              className="rounded border border-white/10 bg-white/5 px-1 py-px text-[8px] uppercase tracking-wider text-slate-500"
              title="Output was cut in the middle: the head and tail are kept, the omitted span is marked inline."
            >
              trimmed
            </span>
          ) : null}
          <span className="font-mono text-[9px] text-slate-600">
            {formatDuration(step.duration_ms)}
          </span>
          <ChevronDown className="h-3 w-3 shrink-0 text-slate-600 transition group-open:rotate-180" />
        </summary>

        <div className="mt-2 space-y-2 pl-5">
          {step.thought.trim() ? (
            <p className="line-clamp-4 whitespace-pre-wrap text-[10.5px] leading-5 text-slate-500">
              {step.thought}
            </p>
          ) : null}
          <div>
            <p className="mb-1 text-[8px] uppercase tracking-[0.16em] text-slate-600">
              Input
            </p>
            <pre className="max-h-40 overflow-auto whitespace-pre-wrap break-words rounded-lg border border-white/5 bg-ink-950/70 px-2.5 py-2 font-mono text-[9.5px] leading-4 text-slate-400">
              {step.arguments || "{}"}
            </pre>
          </div>
          {step.output ? (
            <div>
              <p className="mb-1 text-[8px] uppercase tracking-[0.16em] text-slate-600">
                Output
              </p>
              <pre
                className={cn(
                  "max-h-56 overflow-auto whitespace-pre-wrap break-words rounded-lg border px-2.5 py-2 font-mono text-[9.5px] leading-4",
                  step.status === "succeeded"
                    ? "border-white/5 bg-ink-950/70 text-slate-400"
                    : "border-rose-400/15 bg-rose-500/5 text-rose-200/90",
                )}
              >
                {step.output}
              </pre>
            </div>
          ) : null}
        </div>
      </details>
    </li>
  );
}

function buildTimeline(trace: AgentTrace): TimelineItem[] {
  const items: TimelineItem[] = [];
  let compactionIndex = 0;
  for (const step of trace.steps) {
    while (
      compactionIndex < trace.compactions.length &&
      trace.compactions[compactionIndex].created_at <= step.created_at
    ) {
      items.push({
        kind: "compaction",
        event: trace.compactions[compactionIndex],
      });
      compactionIndex += 1;
    }
    items.push({ kind: "step", step });
  }
  for (; compactionIndex < trace.compactions.length; compactionIndex += 1) {
    items.push({ kind: "compaction", event: trace.compactions[compactionIndex] });
  }
  return items;
}

function CompactionRow({ event }: { event: AgentCompaction }) {
  const pinnedFiles = event.pinned_files?.length ?? 0;
  const pinnedNote = event.pinned
    ? ` · state pinned${
        pinnedFiles ? ` (${pinnedFiles} file${pinnedFiles === 1 ? "" : "s"})` : ""
      }`
    : "";
  const handoffNote = event.handoff_written ? " · handoff saved" : "";
  const title = event.pinned
    ? `${event.summary}\n\nPinned workspace state: ${pinnedFiles} changed file${
        pinnedFiles === 1 ? "" : "s"
      }, ${event.pinned_chars ?? 0} characters.${
        event.handoff_written ? "\n\n.MikroTitan/handoff.md was refreshed." : ""
      }`
    : event.handoff_written
      ? `${event.summary}\n\n.MikroTitan/handoff.md was refreshed.`
      : event.summary;
  return (
    <li className="flex items-center gap-2 px-3 py-1.5">
      <span className="h-px flex-1 bg-white/5" />
      <span
        className="inline-flex items-center gap-1 rounded-full border border-sky-400/15 bg-sky-400/5 px-2 py-0.5 text-[8.5px] text-sky-200/70"
        title={title}
      >
        <Layers className="h-2.5 w-2.5" />
        Context compacted · {event.dropped_messages} messages → memory
        {pinnedNote}
        {handoffNote}
      </span>
      <span className="h-px flex-1 bg-white/5" />
    </li>
  );
}

function DiffPreview({ preview }: { preview: AgentDiffPreview }) {
  if (preview.error) {
    return (
      <p className="mt-2 rounded-lg border border-amber-400/20 bg-amber-400/5 px-2.5 py-2 text-[10px] leading-4 text-amber-200/80">
        Preview unavailable: {preview.error}
      </p>
    );
  }
  return (
    <div className="mt-2 overflow-hidden rounded-lg border border-white/10 bg-ink-950/80">
      <div className="flex items-center gap-2 border-b border-white/5 px-2.5 py-1.5">
        <code className="min-w-0 flex-1 truncate font-mono text-[9.5px] text-slate-300">
          {preview.path}
        </code>
        <span className="font-mono text-[9px] text-emerald-400">
          +{preview.added}
        </span>
        <span className="font-mono text-[9px] text-rose-400">−{preview.removed}</span>
        {preview.truncated ? (
          <span className="rounded border border-white/10 bg-white/5 px-1 py-px text-[8px] uppercase tracking-wider text-slate-500">
            trimmed
          </span>
        ) : null}
      </div>
      <div className="max-h-56 overflow-auto px-2.5 py-2 font-mono text-[9.5px] leading-4">
        {preview.diff.split("\n").map((line, index) => (
          <div
            key={`${index}-${line}`}
            className={cn(
              "whitespace-pre",
              line.startsWith("+")
                ? "text-emerald-300"
                : line.startsWith("-")
                  ? "text-rose-300"
                  : line.startsWith("@@")
                    ? "text-sky-300/80"
                    : line.startsWith("...")
                      ? "text-slate-600"
                      : "text-slate-500",
            )}
          >
            {line || " "}
          </div>
        ))}
      </div>
    </div>
  );
}

function ApprovalCard({
  runId,
  pending,
  actions,
}: {
  runId: string;
  pending: AgentPendingApproval;
  actions: AgentActions;
}) {
  const [feedback, setFeedback] = useState("");
  const [allowEdits, setAllowEdits] = useState(false);
  const [alwaysAllow, setAlwaysAllow] = useState(false);
  const [busy, setBusy] = useState<string | null>(null);

  const run = async (label: string, action: () => void | Promise<void>) => {
    if (busy) return;
    setBusy(label);
    try {
      await action();
    } finally {
      setBusy(null);
    }
  };

  return (
    <div className="border-t border-amber-400/20 bg-amber-400/[0.04]">
      {/* The preview scrolls on its own so the feedback field and buttons stay
          in a fixed footer instead of being pushed out of view. */}
      <div className="max-h-[220px] overflow-y-auto px-3 pt-3">
        <div className="flex items-center gap-1.5">
          <ShieldAlert className="h-3.5 w-3.5 shrink-0 text-amber-300" />
          <span className="text-[10.5px] font-medium text-amber-200">
            Waiting for approval
          </span>
          <span className="text-slate-600">·</span>
          <code className="truncate rounded border border-white/10 bg-white/5 px-1.5 py-0.5 font-mono text-[9.5px] text-slate-300">
            {pending.tool}
          </code>
          <span className="ml-auto shrink-0 rounded border border-amber-400/20 bg-amber-400/5 px-1.5 py-0.5 text-[8px] uppercase tracking-wider text-amber-300/80">
            {RISK_LABEL[pending.risk]}
          </span>
        </div>
        <p className="mt-1 text-[10px] leading-4 text-amber-200/60">{pending.reason}</p>
        {pending.workspace_root ? (
          <p className="mt-1 flex min-w-0 items-center gap-1.5 text-[9px] text-slate-500">
            <span className="shrink-0 uppercase tracking-wider text-slate-600">
              Workspace
            </span>
            <code
              className="min-w-0 break-all font-mono text-slate-400"
              title={pending.workspace_root}
            >
              {pending.workspace_root}
            </code>
          </p>
        ) : null}

        {pending.preview ? (
          <>
            <DiffPreview preview={pending.preview} />
            <details className="mt-3">
              <summary className="cursor-pointer text-[9px] uppercase tracking-[0.14em] text-slate-600">
                Raw arguments
              </summary>
              <pre className="mt-1 max-h-40 overflow-auto whitespace-pre-wrap break-words rounded-lg border border-white/10 bg-ink-950/80 px-2.5 py-2 font-mono text-[9.5px] leading-4 text-slate-300">
                {pending.arguments}
              </pre>
            </details>
          </>
        ) : (
          <pre className="mt-2 max-h-44 overflow-auto whitespace-pre-wrap break-words rounded-lg border border-white/10 bg-ink-950/80 px-2.5 py-2 font-mono text-[9.5px] leading-4 text-slate-300">
            {pending.arguments}
          </pre>
        )}
      </div>

      <div className="border-t border-amber-400/10 bg-ink-900/40 px-3 py-2.5">
        <textarea
          rows={2}
          value={feedback}
          onChange={(event) => setFeedback(event.target.value)}
          placeholder="Optional feedback if you reject — it is sent back to the model…"
          className="field mt-0 block h-16 w-full resize-none !py-2 text-[10.5px] leading-5"
        />

        {pending.file_edit ? (
          <label className="mt-2 flex cursor-pointer items-center gap-1.5 text-[9.5px] text-slate-400">
            <input
              type="checkbox"
              checked={allowEdits}
              onChange={(event) => setAllowEdits(event.target.checked)}
              className="h-3 w-3 accent-acid-400"
            />
            Allow file edits for this run
            <span className="text-slate-600">
              · skips approval for write_file and edit_file only
            </span>
          </label>
        ) : null}

        {pending.can_always_allow ? (
          <label className="mt-2 flex cursor-pointer items-center gap-1.5 text-[9.5px] text-slate-400">
            <input
              type="checkbox"
              checked={alwaysAllow}
              onChange={(event) => setAlwaysAllow(event.target.checked)}
              className="h-3 w-3 accent-acid-400"
            />
            Always allow this command here
            <span className="text-slate-600">
              · covers only this exact command; irreversible and sensitive
              commands still ask
            </span>
          </label>
        ) : null}

        <div className="mt-3 flex items-center gap-1.5">
          <button
            type="button"
            disabled={busy !== null}
            onClick={() =>
              void run("approve", () =>
                actions.approve(runId, pending.step_id, {
                  allowEdits,
                  alwaysAllow,
                }),
              )
            }
            className="inline-flex h-7 flex-1 items-center justify-center gap-1.5 rounded-lg bg-acid-400 px-2 text-[10px] font-medium text-ink-950 transition hover:bg-acid-300 disabled:opacity-50"
          >
            {busy === "approve" ? (
              <Loader2 className="h-3 w-3 animate-spin" />
            ) : (
              <Check className="h-3 w-3" />
            )}
            Approve
          </button>
          <button
            type="button"
            disabled={busy !== null}
            onClick={() =>
              void run("reject", () =>
                actions.reject(runId, pending.step_id, feedback.trim()),
              )
            }
            className="inline-flex h-7 flex-1 items-center justify-center gap-1.5 rounded-lg border border-white/10 bg-white/5 px-2 text-[10px] text-slate-300 transition hover:bg-white/10 disabled:opacity-50"
          >
            {busy === "reject" ? (
              <Loader2 className="h-3 w-3 animate-spin" />
            ) : (
              <X className="h-3 w-3" />
            )}
            Reject
          </button>
          <button
            type="button"
            disabled={busy !== null}
            onClick={() => void run("abort", () => actions.abort(runId))}
            className="inline-flex h-7 shrink-0 items-center justify-center gap-1 rounded-lg border border-rose-400/20 bg-rose-500/5 px-2 text-[10px] text-rose-300 transition hover:bg-rose-500/10 disabled:opacity-50"
          >
            {busy === "abort" ? (
              <Loader2 className="h-3 w-3 animate-spin" />
            ) : (
              <Ban className="h-3 w-3" />
            )}
            Abort run
          </button>
        </div>
      </div>
    </div>
  );
}

function UndoFileRow({
  runId,
  file,
  canResolve,
  actions,
}: {
  runId: string;
  file: AgentUndoFile;
  canResolve: boolean;
  actions: AgentActions;
}) {
  const [busy, setBusy] = useState<"restore" | "keep" | null>(null);
  const pending = undoFilePending(file);

  const run = async (
    kind: "restore" | "keep",
    action: () => void | Promise<void>,
  ) => {
    if (busy) return;
    setBusy(kind);
    try {
      await action();
    } catch {
      // useChat records the failure on this trace.
    } finally {
      setBusy(null);
    }
  };

  return (
    <li className="px-3 py-2">
      <div className="flex items-center gap-2">
        <span
          className={cn(
            "h-1.5 w-1.5 shrink-0 rounded-full",
            UNDO_STATE_STYLE[file.state].dot,
          )}
        />
        <span
          className={cn(
            "shrink-0 rounded border px-1 py-px text-[7.5px] uppercase tracking-wider",
            file.kind === "created"
              ? "border-emerald-400/20 bg-emerald-400/5 text-emerald-300/80"
              : file.kind === "deleted"
                ? "border-rose-400/20 bg-rose-400/5 text-rose-300/80"
                : "border-amber-400/20 bg-amber-400/5 text-amber-300/80",
          )}
        >
          {changeKindLabel(file.kind)}
        </span>
        <code
          className="min-w-0 flex-1 truncate font-mono text-[10px] text-slate-300"
          title={file.path}
        >
          {file.path}
        </code>
        <span
          className={cn(
            "shrink-0 rounded border px-1.5 py-px text-[8px] uppercase tracking-wider",
            UNDO_STATE_STYLE[file.state].chip,
          )}
        >
          {UNDO_STATE_STYLE[file.state].label}
        </span>
      </div>

      {file.reason ? (
        <p className="mt-1 pl-3.5 text-[9.5px] leading-4 text-slate-500">
          {file.reason}
        </p>
      ) : null}

      {pending && canResolve ? (
        <div className="mt-1.5 flex items-center gap-1.5 pl-3.5">
          <button
            type="button"
            disabled={busy !== null}
            onClick={() =>
              void run("restore", () => actions.undoFile(runId, file.path))
            }
            className="inline-flex h-6 items-center gap-1 rounded-md border border-white/10 bg-white/5 px-2 text-[9.5px] text-slate-300 transition hover:bg-white/10 disabled:opacity-50"
          >
            {busy === "restore" ? (
              <Loader2 className="h-2.5 w-2.5 animate-spin" />
            ) : (
              <Undo2 className="h-2.5 w-2.5" />
            )}
            Restore
          </button>
          <button
            type="button"
            disabled={busy !== null}
            onClick={() =>
              void run("keep", () => actions.keepFile(runId, file.path))
            }
            title="Leave this file as it is and resolve its pending undo"
            className="inline-flex h-6 items-center gap-1 rounded-md border border-sky-400/20 bg-sky-400/5 px-2 text-[9.5px] text-sky-300 transition hover:bg-sky-400/10 disabled:opacity-50"
          >
            {busy === "keep" ? (
              <Loader2 className="h-2.5 w-2.5 animate-spin" />
            ) : (
              <Check className="h-2.5 w-2.5" />
            )}
            Keep my version
          </button>
        </div>
      ) : null}

      {file.history.length ? (
        <details className="mt-1 pl-3.5">
          <summary className="cursor-pointer select-none text-[8.5px] uppercase tracking-[0.14em] text-slate-600 transition hover:text-slate-500">
            {file.attempts} attempt{file.attempts === 1 ? "" : "s"}
          </summary>
          <ol className="mt-1 space-y-0.5">
            {file.history.map((attempt, index) => (
              <li
                key={`${attempt.at}-${index}`}
                className="flex gap-1.5 text-[9px] leading-4 text-slate-500"
              >
                <span className="shrink-0 font-mono text-[8.5px] text-slate-600">
                  {attemptTime(attempt.at)}
                </span>
                <span className="shrink-0 text-slate-400">
                  {attempt.action === "keep" ? "Keep" : "Restore"} →{" "}
                  {UNDO_STATE_STYLE[attempt.state].label.toLowerCase()}
                </span>
                {attempt.reason ? (
                  <span className="min-w-0 flex-1">{attempt.reason}</span>
                ) : null}
              </li>
            ))}
          </ol>
        </details>
      ) : null}
    </li>
  );
}

export function AgentTraceView({ trace, streaming, actions }: AgentTraceProps) {
  const [undoing, setUndoing] = useState(false);
  const [keepingAll, setKeepingAll] = useState(false);
  const [handingOff, setHandingOff] = useState(false);
  const items = buildTimeline(trace);
  const liveText = trace.live_text.trim();
  const liveReasoning = trace.live_reasoning.trim();
  const undoFiles = trace.undo_files ?? [];
  // An undone run has no files left to resolve, even when a journal-only undo
  // recorded a skip. Its reasons and history stay visible.
  const pendingUndo = trace.undone
    ? 0
    : undoFiles.filter(undoFilePending).length;
  const canResolveFiles = trace.undo_available && !trace.undone;
  const undoExpired =
    !trace.undo_available && !trace.undone && pendingUndo > 0;
  const allRestored =
    undoFiles.length > 0 && undoFiles.every((file) => file.state === "restored");
  const incompleteUndo = undoFiles.some(
    (file) => file.state === "skipped" || file.state === "failed",
  );
  const canUndo =
    trace.undo_available &&
    !trace.undone &&
    trace.status !== "running" &&
    (undoFiles.length === 0 || pendingUndo > 0);

  const undo = async () => {
    if (undoing) return;
    setUndoing(true);
    try {
      await actions.undo(trace.run_id);
    } catch {
      // useChat records the failure on this trace.
    } finally {
      setUndoing(false);
    }
  };

  // Keeping resolves the run without touching the files, which is the only
  // way out of the workspace lock besides restoring. The backend accepts a
  // keep for any unresolved file, so the UI offers it for every pending row.
  const keepAll = async () => {
    if (keepingAll || trace.status === "running") return;
    setKeepingAll(true);
    try {
      for (const file of undoFiles.filter(undoFilePending)) {
        await actions.keepFile(trace.run_id, file.path);
      }
    } catch {
      // useChat records the failure on this trace.
    } finally {
      setKeepingAll(false);
    }
  };

  const handoff = async () => {
    if (handingOff || !actions.handoff || trace.status === "running") return;
    setHandingOff(true);
    try {
      await actions.handoff(trace.run_id);
    } catch {
      // ChatView records the failure on the composer notice.
    } finally {
      setHandingOff(false);
    }
  };

  return (
    <div className="mb-3 overflow-hidden rounded-xl border border-white/10 bg-white/[0.02]">
      <div className="flex items-center gap-2 border-b border-white/5 px-3 py-2">
        <Sparkles className="h-3 w-3 text-acid-400/80" />
        <span className="text-[9px] font-semibold uppercase tracking-[0.16em] text-slate-500">
          Agent
        </span>
        <span className={cn("h-1.5 w-1.5 rounded-full", statusTone(trace))} />
        <span className="text-[10px] text-slate-300">{statusLabel(trace)}</span>
        <span className="ml-auto flex items-center gap-1.5 font-mono text-[9px] text-slate-600">
          <ElapsedLabel trace={trace} />
          <span aria-hidden>·</span>
          <span>
            {trace.iterations}/
            {trace.max_iterations === 0 ? "∞" : trace.max_iterations} steps
          </span>
        </span>
      </div>

      {trace.stop_reason ? (
        <p className="flex items-start gap-1.5 border-b border-amber-400/15 bg-amber-400/5 px-3 py-1.5 text-[9.5px] leading-4 text-amber-200/80">
          <AlertTriangle className="mt-0.5 h-3 w-3 shrink-0" />
          {trace.stop_reason}
        </p>
      ) : null}

      {trace.plan.length ? (
        <div className="border-b border-white/5 px-3 py-2">
          <p className="text-[8px] uppercase tracking-[0.16em] text-slate-600">Plan</p>
          <ol className="mt-1 space-y-0.5">
            {trace.plan.map((item, index) => (
              <li
                key={`${index}-${item}`}
                className="flex gap-1.5 text-[10px] leading-4 text-slate-400"
              >
                <span className="font-mono text-[9px] text-acid-500/70">
                  {index + 1}.
                </span>
                <span className="min-w-0">{item}</span>
              </li>
            ))}
          </ol>
        </div>
      ) : null}

      {items.length ? (
        <ul className="max-h-[340px] divide-y divide-white/5 overflow-y-auto">
          {items.map((item) =>
            item.kind === "compaction" ? (
              <CompactionRow key={item.event.id} event={item.event} />
            ) : (
              <StepRow key={item.step.id} step={item.step} />
            ),
          )}
        </ul>
      ) : null}

      {liveText || liveReasoning ? (
        <div className="border-t border-white/5 px-3 py-2">
          {liveReasoning ? (
            <p className="mb-1 line-clamp-3 whitespace-pre-wrap text-[9.5px] leading-4 text-slate-600">
              {liveReasoning}
            </p>
          ) : null}
          {liveText ? (
            <p className="max-h-32 overflow-y-auto whitespace-pre-wrap text-[11px] leading-5 text-slate-300">
              {liveText}
              {streaming ? (
                <span className="ml-0.5 inline-block h-3 w-1 translate-y-0.5 animate-pulse-soft rounded-sm bg-acid-400/80" />
              ) : null}
            </p>
          ) : null}
        </div>
      ) : null}

      {trace.pending ? (
        <ApprovalCard
          key={trace.pending.step_id}
          runId={trace.run_id}
          pending={trace.pending}
          actions={actions}
        />
      ) : null}

      {trace.notice ? (
        <p className="border-t border-white/5 px-3 py-1.5 text-[9.5px] leading-4 text-slate-500">
          {trace.notice}
        </p>
      ) : null}

      {trace.error ? (
        <p className="border-t border-rose-400/15 bg-rose-500/5 px-3 py-1.5 text-[9.5px] leading-4 text-rose-300">
          {trace.error}
        </p>
      ) : null}

      {trace.changes.length && !undoFiles.length ? (
        <div className="border-t border-white/5">
          <div className="flex items-center gap-2 px-3 py-2">
            <span className="text-[8px] uppercase tracking-[0.16em] text-slate-600">
              Run changes
            </span>
            <span className="font-mono text-[9px] text-slate-600">
              {trace.changes.length} file{trace.changes.length === 1 ? "" : "s"}
            </span>
          </div>
          <ul className="divide-y divide-white/5 border-t border-white/5">
            {trace.changes.map((change) => (
              <li
                key={change.path}
                className="flex items-center gap-2 px-3 py-1.5"
              >
                <span
                  className={cn(
                    "shrink-0 rounded border px-1 py-px text-[7.5px] uppercase tracking-wider",
                    change.kind === "created"
                      ? "border-emerald-400/20 bg-emerald-400/5 text-emerald-300/80"
                      : change.kind === "deleted"
                        ? "border-rose-400/20 bg-rose-400/5 text-rose-300/80"
                        : "border-amber-400/20 bg-amber-400/5 text-amber-300/80",
                  )}
                >
                  {changeKindLabel(change.kind)}
                </span>
                <code className="min-w-0 flex-1 truncate font-mono text-[9.5px] text-slate-300">
                  {change.path}
                </code>
                {change.restored ? (
                  <span className="inline-flex shrink-0 items-center gap-1 text-[9px] text-slate-500">
                    <Check className="h-2.5 w-2.5" />
                    restored
                  </span>
                ) : null}
              </li>
            ))}
          </ul>
          <p className="border-t border-white/5 px-3 py-1.5 text-[9px] leading-4 text-slate-600">
            {trace.undo_available
              ? "This run had no workspace checkpoint; undo covers these built-in file edits."
              : "This run had no workspace checkpoint. Its journal is only available for the current app session."}
          </p>
        </div>
      ) : null}

      {undoFiles.length ? (
        <div className="border-t border-white/5">
          <div className="flex items-center gap-2 px-3 py-1.5">
            <Undo2 className="h-3 w-3 shrink-0 text-slate-500" />
            <span className="text-[8px] font-semibold uppercase tracking-[0.16em] text-slate-500">
              Undo
            </span>
            <span className="text-[9.5px] text-slate-500">
              {undoExpired
                ? "Checkpoint unavailable"
                : pendingUndo
                  ? `${pendingUndo} of ${undoFiles.length} file${
                      undoFiles.length === 1 ? "" : "s"
                    } pending`
                  : "Nothing pending"}
            </span>
          </div>
          <ul className="max-h-[260px] divide-y divide-white/5 overflow-y-auto">
            {undoFiles.map((file) => (
              <UndoFileRow
                key={file.path}
                runId={trace.run_id}
                file={file}
                canResolve={canResolveFiles}
                actions={actions}
              />
            ))}
          </ul>
        </div>
      ) : null}

      {canResolveFiles && incompleteUndo ? (
        <p className="flex items-center gap-1.5 border-t border-amber-400/15 bg-amber-400/5 px-3 py-1.5 text-[9.5px] leading-4 text-amber-200/80">
          <AlertTriangle className="h-3 w-3 shrink-0" />
          Restore incomplete
          {pendingUndo
            ? ` · ${pendingUndo} file${pendingUndo === 1 ? "" : "s"} still need a decision`
            : ""}
        </p>
      ) : null}

      {canUndo ? (
        <div className="flex items-center gap-2 border-t border-white/5 px-3 py-2">
          <button
            type="button"
            disabled={undoing}
            onClick={() => void undo()}
            className="inline-flex h-7 items-center gap-1.5 rounded-lg border border-white/10 bg-white/5 px-2.5 text-[10px] text-slate-300 transition hover:bg-white/10 disabled:opacity-50"
          >
            {undoing ? (
              <Loader2 className="h-3 w-3 animate-spin" />
            ) : (
              <Undo2 className="h-3 w-3" />
            )}
            {pendingUndo > 0
              ? `Restore ${pendingUndo} pending file${
                  pendingUndo === 1 ? "" : "s"
                }`
              : "Undo run changes"}
          </button>
          {canResolveFiles && pendingUndo > 0 ? (
            <button
              type="button"
              disabled={keepingAll || undoing}
              onClick={() => void keepAll()}
              className="inline-flex h-7 items-center gap-1.5 rounded-lg border border-sky-400/20 bg-sky-400/5 px-2.5 text-[10px] text-sky-300 transition hover:bg-sky-400/10 disabled:opacity-50"
            >
              {keepingAll ? (
                <Loader2 className="h-3 w-3 animate-spin" />
              ) : (
                <Check className="h-3 w-3" />
              )}
              Keep {pendingUndo} pending file{pendingUndo === 1 ? "" : "s"}
            </button>
          ) : null}
          <span className="text-[9px] text-slate-600">
            {pendingUndo > 0
              ? "Restore reverts; Keep leaves each file as it is"
              : "Restores the workspace to before this run"}
          </span>
        </div>
      ) : null}

      {trace.undone ? (
        <p className="flex items-center gap-1.5 border-t border-white/5 px-3 py-1.5 text-[9.5px] leading-4 text-slate-400">
          <Check className="h-3 w-3 shrink-0 text-emerald-400" />
          {allRestored ? "All files restored" : "Undo applied"}
          {trace.undo_summary && !allRestored
            ? ` · ${trace.undo_summary}`
            : ""}
        </p>
      ) : null}

      {trace.undo_error ? (
        <p className="border-t border-rose-400/15 bg-rose-500/5 px-3 py-1.5 text-[9.5px] leading-4 text-rose-300">
          {trace.undo_error}
        </p>
      ) : null}

      {trace.status === "verification_failed" ? (
        <p className="flex items-center gap-1.5 border-t border-rose-400/15 bg-rose-500/5 px-3 py-1.5 text-[9.5px] leading-4 text-rose-300">
          <AlertTriangle className="h-3 w-3 shrink-0" />
          The configured verification command did not pass. Treat this run's
          answer as unverified.
        </p>
      ) : null}

      {trace.status === "max_iterations" ? (
        <p className="flex items-center gap-1.5 border-t border-amber-400/15 bg-amber-400/5 px-3 py-1.5 text-[9.5px] text-amber-200/80">
          <Clock className="h-3 w-3" />
          Stopped at the step limit
          {trace.compactions.length
            ? ` · ${trace.compactions.length} compaction${
                trace.compactions.length === 1 ? "" : "s"
              }`
            : ""}
        </p>
      ) : null}

      {trace.handoff_written ||
      trace.compactions.some((event) => event.handoff_written) ? (
        <p className="flex items-center gap-1.5 border-t border-white/5 px-3 py-1.5 text-[9px] leading-4 text-slate-500">
          <FileText className="h-2.5 w-2.5 shrink-0 text-acid-500/70" />
          .MikroTitan/handoff.md updated for the next chat
        </p>
      ) : null}

      {actions.handoff &&
      trace.workspace_root.trim() &&
      trace.status !== "running" ? (
        <div className="flex items-center gap-2 border-t border-white/5 px-3 py-2">
          <button
            type="button"
            disabled={handingOff}
            onClick={() => void handoff()}
            className="inline-flex h-7 items-center gap-1.5 rounded-lg border border-acid-400/25 bg-acid-400/[0.06] px-2.5 text-[10px] text-acid-200 transition hover:bg-acid-400/10 disabled:opacity-50"
            title="Write .MikroTitan/handoff.md and open a zero-history chat with the same workspace, prompt, collections and MCP scope."
          >
            {handingOff ? (
              <Loader2 className="h-3 w-3 animate-spin" />
            ) : (
              <FileText className="h-3 w-3" />
            )}
            Hand off to fresh chat
          </button>
          <span className="text-[9px] text-slate-600">
            Keeps the scope, drops the transcript
          </span>
        </div>
      ) : null}
    </div>
  );
}
