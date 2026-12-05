import { describe, expect, it } from "vitest";

import {
  sessionPinsWorkspace,
  workspacePinned,
  type WorkspaceLockSession,
} from "./workspaceLock";

function session(
  id: string,
  trace?: WorkspaceLockSession["messages"][number]["agentTrace"],
): WorkspaceLockSession {
  return {
    id,
    messages: trace ? [{ agentTrace: trace }] : [{ agentTrace: null }],
  };
}

const pendingUndo = {
  status: "completed",
  undo_available: true,
  undone: false,
};

describe("workspacePinned", () => {
  it("lets a fresh chat choose a workspace while an old chat is pinned", () => {
    const sessions = [
      session("old-test-chat", pendingUndo),
      session("fresh-chat"),
    ];

    expect(workspacePinned(sessions, "fresh-chat")).toBe(false);
  });

  it("keeps the chat that owns the pending undo pinned", () => {
    const sessions = [
      session("old-test-chat", pendingUndo),
      session("fresh-chat"),
    ];

    expect(workspacePinned(sessions, "old-test-chat")).toBe(true);
  });

  it("pins the active chat while its run is still streaming", () => {
    expect(
      workspacePinned(
        [session("chat", { status: "running", undo_available: false })],
        "chat",
      ),
    ).toBe(true);
  });

  it("does not pin once the undo is applied or kept", () => {
    expect(
      sessionPinsWorkspace(
        session("chat", {
          status: "completed",
          undo_available: false,
          undone: true,
        }),
      ),
    ).toBe(false);
  });

  it("does not pin a finished run without a pending undo", () => {
    expect(
      sessionPinsWorkspace(
        session("chat", {
          status: "completed",
          undo_available: false,
          undone: false,
        }),
      ),
    ).toBe(false);
  });

  it("does not pin when no chat is active", () => {
    expect(workspacePinned([session("old-test-chat", pendingUndo)], null)).toBe(
      false,
    );
  });
});
