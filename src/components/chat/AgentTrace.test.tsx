import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import type { AgentTrace } from "../../types";
import { AgentTraceView, type AgentActions } from "./AgentTrace";

const actions: AgentActions = {
  approve: () => undefined,
  reject: () => undefined,
  abort: () => undefined,
  undo: () => undefined,
  undoFile: () => undefined,
  keepFile: () => undefined,
};

function trace(overrides: Partial<AgentTrace> = {}): AgentTrace {
  return {
    run_id: "old-test-run",
    status: "completed",
    iterations: 1,
    max_iterations: 10,
    plan: [],
    steps: [],
    compactions: [],
    pending: null,
    live_text: "",
    live_reasoning: "",
    notice: null,
    error: null,
    undo_available: true,
    undone: false,
    undo_error: null,
    undo_summary: null,
    undo_files: [
      {
        path: "LOG.md",
        kind: "updated",
        state: "pending",
        reason: null,
        attempts: 0,
        history: [],
      },
    ],
    workspace_root: "/home/chris/Desktop/LLM data/test project",
    changes: [],
    ...overrides,
  } as unknown as AgentTrace;
}

function render(value: AgentTrace): string {
  return renderToStaticMarkup(
    <AgentTraceView trace={value} streaming={false} actions={actions} />,
  );
}

describe("AgentTraceView workspace undo controls", () => {
  it("offers Restore and Keep for a chat with a pending undo", () => {
    const html = render(trace());

    expect(html).toContain("Restore 1 pending file");
    expect(html).toContain("Keep my version");
    expect(html).toContain("Keep 1 pending file");
  });

  it("hides both controls once the undo is applied", () => {
    const html = render(trace({ undo_available: false, undone: true }));

    expect(html).not.toContain("Restore 1 pending file");
    expect(html).not.toContain("Keep my version");
  });
});
