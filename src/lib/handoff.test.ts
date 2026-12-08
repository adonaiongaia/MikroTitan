import { describe, expect, it } from "vitest";

import type { AgentRunStatus, AgentTrace, AgentUndoFile } from "../types";
import {
  buildHandoffRequest,
  HANDOFF_RESUME_PROMPT,
  handoffArchiveWorkspace,
  handoffRetryAvailable,
  isHandoffResumeChat,
} from "./handoff";

function trace(overrides: Partial<AgentTrace> = {}): AgentTrace {
  return {
    run_id: "run-1",
    status: "completed",
    iterations: 3,
    max_iterations: 10,
    plan: ["[x] Build handoff", "[ ] Resume"],
    steps: [
      {
        id: "step-1",
        iteration: 1,
        thought: "",
        tool: "verify",
        arguments: "npm test",
        risk: "read_only",
        status: "failed",
        output: "src/app.ts:4:2 failed",
        duration_ms: 12,
        truncated: false,
        created_at: 1,
      },
    ],
    compactions: [],
    pending: null,
    live_text: "",
    live_reasoning: "",
    notice: null,
    error: null,
    stop_reason: null,
    undo_available: true,
    undone: false,
    undo_error: null,
    undo_summary: null,
    undo_files: [],
    changes: [],
    workspace_root: "/tmp/workspace",
    started_at: 1,
    finished_at: 2,
    ...overrides,
  };
}

function undoFile(path: string): AgentUndoFile {
  return {
    path,
    kind: "modified",
    state: "pending",
    reason: null,
    attempts: 0,
    history: [],
  };
}

describe("buildHandoffRequest", () => {
  it("sends the full compaction memory, not the clipped summary", () => {
    const memory = [
      "- Keep the pinned workspace",
      ...Array.from({ length: 5 }, (_, index) => `- Decision ${index} ${"x".repeat(180)}`),
      "- DECISION_AFTER_600_CHARS survives",
    ].join("\n");
    expect(memory.length).toBeGreaterThan(600);

    const request = buildHandoffRequest({
      chatId: "chat-1",
      workspacePath: "/tmp/workspace",
      goal: "Finish the handoff",
      trace: trace({
        compactions: [
          {
            id: "compact-1",
            dropped_messages: 8,
            estimated_tokens: 5_000,
            context_window: 8_192,
            summary: memory.slice(0, 600),
            memory,
            pinned: true,
            pinned_files: [],
            pinned_chars: 100,
            handoff_written: false,
            created_at: 3,
          },
        ],
      }),
    });

    expect(request.memory).toBe(memory);
    expect(request.memory.length).toBeGreaterThan(600);
    expect(request.memory).toContain("DECISION_AFTER_600_CHARS");
  });

  it("deduplicates files from journal, checkpoint and compaction pins", () => {
    const request = buildHandoffRequest({
      chatId: "chat-1",
      workspacePath: "/tmp/workspace",
      goal: "Finish the handoff",
      trace: trace({
        changes: [
          {
            path: "src/app.ts",
            kind: "modified",
            restored: false,
          },
          {
            path: "src/shared.ts",
            kind: "modified",
            restored: false,
          },
          {
            path: "  ",
            kind: "modified",
            restored: false,
          },
        ],
        undo_files: [undoFile("src/shared.ts")],
        compactions: [
          {
            id: "compact-1",
            dropped_messages: 4,
            estimated_tokens: 2_000,
            context_window: 8_192,
            summary: "compacted",
            pinned: true,
            pinned_files: ["src/app.ts", "src/checkpoint.ts"],
            pinned_chars: 80,
            created_at: 3,
          },
        ],
      }),
      undoFiles: [undoFile("src/checkpoint.ts"), undoFile("src/undo.ts")],
    });

    expect(request.trace.files).toEqual([
      "src/app.ts",
      "src/shared.ts",
      "src/checkpoint.ts",
      "src/undo.ts",
    ]);
  });

  it("falls back to the clipped summary for older compactions without memory", () => {
    const request = buildHandoffRequest({
      chatId: "chat-1",
      workspacePath: "/tmp/workspace",
      goal: "Finish the handoff",
      trace: trace({
        compactions: [
          {
            id: "compact-1",
            dropped_messages: 2,
            estimated_tokens: 1_000,
            context_window: 8_192,
            summary: "legacy memory",
            pinned: true,
            pinned_files: [],
            pinned_chars: 20,
            created_at: 3,
          },
        ],
      }),
    });

    expect(request.memory).toBe("legacy memory");
    expect(request.trace.files).toEqual([]);
  });
});

describe("handoffArchiveWorkspace", () => {
  const resumedMessages: Array<{
    role: "user" | "assistant";
    content: string;
  }> = [
    { role: "user", content: HANDOFF_RESUME_PROMPT },
    { role: "assistant", content: "Finished." },
  ];

  it("archives after a completed resumed run", () => {
    expect(
      handoffArchiveWorkspace({
        status: "completed",
        workspaceRoot: " /tmp/workspace ",
        messages: resumedMessages,
      }),
    ).toBe("/tmp/workspace");
  });

  it("falls back to the session workspace", () => {
    expect(
      handoffArchiveWorkspace({
        status: "completed",
        workspaceRoot: null,
        sessionWorkspaceRoot: "/tmp/session",
        messages: resumedMessages,
      }),
    ).toBe("/tmp/session");
  });

  it.each([
    "error",
    "aborted",
    "max_iterations",
    "budget_exceeded",
    "no_progress",
  ])("keeps the handoff retryable after %s", (status) => {
    expect(
      handoffArchiveWorkspace({
        status,
        workspaceRoot: "/tmp/workspace",
        messages: resumedMessages,
      }),
    ).toBeNull();
  });

  it("does not archive an ordinary completed chat", () => {
    expect(
      handoffArchiveWorkspace({
        status: "completed",
        workspaceRoot: "/tmp/workspace",
        messages: [{ role: "user", content: "Summarize the modules." }],
      }),
    ).toBeNull();
  });

  it("archives a successful retry in the same resumed chat", () => {
    expect(
      handoffArchiveWorkspace({
        status: "completed",
        workspaceRoot: "/tmp/workspace",
        messages: [
          ...resumedMessages,
          { role: "user", content: HANDOFF_RESUME_PROMPT },
          { role: "assistant", content: "Finished after the retry." },
        ],
      }),
    ).toBe("/tmp/workspace");
  });
});

describe("handoffRetryAvailable", () => {
  const resumed: Array<{ role: "user" | "assistant"; content: string }> = [
    { role: "user", content: HANDOFF_RESUME_PROMPT },
  ];

  function withRun(status: AgentRunStatus, completedBefore = false) {
    const messages: Array<{
      role: "user" | "assistant";
      content: string;
      agentTrace?: { status: AgentRunStatus };
    }> = [...resumed];
    if (completedBefore) {
      messages.push({
        role: "assistant",
        content: "Finished once.",
        agentTrace: { status: "completed" },
      });
    }
    messages.push({
      role: "assistant",
      content: "Latest run.",
      agentTrace: { status },
    });
    return messages;
  }

  it("recognises a resume chat by its first user message", () => {
    expect(isHandoffResumeChat(resumed)).toBe(true);
    expect(
      isHandoffResumeChat([{ role: "user", content: "Summarize the modules." }]),
    ).toBe(false);
  });

  it.each<AgentRunStatus>([
    "error",
    "aborted",
    "max_iterations",
    "budget_exceeded",
    "no_progress",
    "verification_failed",
  ])("offers a retry in the same chat after %s", (status) => {
    expect(handoffRetryAvailable(withRun(status))).toBe(true);
  });

  it.each<AgentRunStatus>(["running", "completed"])(
    "does not offer a retry while %s",
    (status) => {
      expect(handoffRetryAvailable(withRun(status))).toBe(false);
    },
  );

  it("does not offer a retry in an ordinary chat", () => {
    expect(
      handoffRetryAvailable([
        { role: "user", content: "Summarize the modules." },
        {
          role: "assistant",
          content: "Stopped.",
          agentTrace: { status: "error" },
        },
      ]),
    ).toBe(false);
  });

  it("does not offer a retry after an earlier completed resume", () => {
    expect(handoffRetryAvailable(withRun("error", true))).toBe(false);
  });
});
