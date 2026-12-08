import type {
  AgentHandoffInfo,
  AgentHandoffWriteRequest,
  AgentTrace,
  AgentUndoFile,
  ChatMessage,
} from "../types";

/** Draft seeded into a fresh chat created from a handoff checkpoint. */
export const HANDOFF_RESUME_PROMPT =
  "Resume from @.MikroTitan/handoff.md. Read the handoff first, then continue with its Exact Next Step. Treat the listed settled decisions as final and do not redo completed work.";

/** True when this chat was opened from a handoff checkpoint. */
export function isHandoffResumeChat(
  messages: Array<Pick<ChatMessage, "role" | "content">>,
): boolean {
  const firstUser = messages.find((message) => message.role === "user");
  return firstUser?.content.trim() === HANDOFF_RESUME_PROMPT;
}

/** The chat fields the retry check reads, kept separate from the full session. */
type HandoffRetryMessage = Pick<ChatMessage, "role" | "content"> & {
  agentTrace?: Pick<AgentTrace, "status"> | null;
};

/**
 * True when a resumed chat's last agent run stopped without completing, so
 * the same chat can retry. A completed run already archived the file, so a
 * later failure in that chat must not offer a retry against a missing handoff.
 */
export function handoffRetryAvailable(
  messages: HandoffRetryMessage[],
): boolean {
  if (!isHandoffResumeChat(messages)) return false;
  if (messages.some((message) => message.agentTrace?.status === "completed")) {
    return false;
  }
  const lastTrace = [...messages]
    .reverse()
    .find((message) => message.agentTrace)?.agentTrace;
  return lastTrace != null && lastTrace.status !== "running";
}

export interface HandoffBannerState {
  visible: boolean;
  retry: boolean;
}

/**
 * Whether the composer shows the handoff banner, and whether it offers a
 * retry. A fresh chat offers the resume; a resumed chat only offers the retry
 * after a stopped run, never after one that completed and archived the file.
 */
export function handoffBannerState({
  info,
  draft,
  messages,
}: {
  info: AgentHandoffInfo | null;
  draft: string;
  messages: HandoffRetryMessage[];
}): HandoffBannerState {
  if (!info || draft.includes("@.MikroTitan/handoff.md")) {
    return { visible: false, retry: false };
  }
  const retry = handoffRetryAvailable(messages);
  return { visible: messages.length === 0 || retry, retry };
}

export interface HandoffArchiveInput {
  status: string;
  /** Workspace reported by the completed run. */
  workspaceRoot?: string | null;
  /** Per-chat fallback when the event omits its workspace. */
  sessionWorkspaceRoot?: string | null;
  messages: Array<Pick<ChatMessage, "role" | "content">>;
}

/**
 * The workspace whose handoff a finished run should archive, or null when the
 * run did not complete a resumed chat. Failed and stopped runs keep the file
 * so the same chat or a later fresh chat can retry it.
 */
export function handoffArchiveWorkspace({
  status,
  workspaceRoot,
  sessionWorkspaceRoot,
  messages,
}: HandoffArchiveInput): string | null {
  if (status !== "completed") return null;
  if (!isHandoffResumeChat(messages)) return null;
  return workspaceRoot?.trim() || sessionWorkspaceRoot?.trim() || null;
}

export interface HandoffRequestInput {
  chatId: string;
  workspacePath: string;
  goal: string;
  trace: AgentTrace;
  /** Checkpoint state read by the caller before undo state has loaded. */
  undoFiles?: AgentUndoFile[];
}

/**
 * Build the manual handoff request. Compaction memory is cumulative, so the
 * latest entry's full bounded memory is authoritative; `summary` is only the
 * clipped display text. Changed paths arrive from the trace journal, the
 * checkpoint and the compaction pins, so they are deduplicated here.
 */
export function buildHandoffRequest({
  chatId,
  workspacePath,
  goal,
  trace,
  undoFiles,
}: HandoffRequestInput): AgentHandoffWriteRequest {
  const files = new Set<string>();
  const add = (path: string | undefined) => {
    const trimmed = path?.trim();
    if (trimmed) files.add(trimmed);
  };
  for (const change of trace.changes) add(change.path);
  for (const file of undoFiles ?? trace.undo_files) add(file.path);
  for (const event of trace.compactions) {
    for (const path of event.pinned_files ?? []) add(path);
  }

  const latest = trace.compactions[trace.compactions.length - 1];
  return {
    chat_id: chatId,
    workspace_path: workspacePath,
    goal,
    memory: latest?.memory || latest?.summary || "",
    trace: {
      status: trace.status,
      stop_reason: trace.stop_reason,
      plan: trace.plan,
      steps: trace.steps.map((step) => ({
        tool: step.tool,
        status: step.status,
        output: step.output ?? null,
      })),
      files: [...files],
    },
  };
}
