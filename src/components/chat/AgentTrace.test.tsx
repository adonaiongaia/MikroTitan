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
    stop_reason: null,
    started_at: 1_700_000_000_000,
    finished_at: 1_700_000_065_000,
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

  it("shows elapsed time and the guardrail that stopped the run", () => {
    const html = render(
      trace({
        status: "budget_exceeded",
        stop_reason: "the 30-minute time budget was reached",
      }),
    );

    expect(html).toContain("Budget reached");
    expect(html).toContain("the 30-minute time budget was reached");
    expect(html).toContain("1:05");
  });

  it("hides both controls once the undo is applied", () => {
    const html = render(trace({ undo_available: false, undone: true }));

    expect(html).not.toContain("Restore 1 pending file");
    expect(html).not.toContain("Keep my version");
  });
});

describe("AgentTraceView handoff controls", () => {
  const withHandoff: AgentActions = { ...actions, handoff: () => undefined };
  const renderWith = (value: AgentTrace, next: AgentActions) =>
    renderToStaticMarkup(
      <AgentTraceView trace={value} streaming={false} actions={next} />,
    );

  it("offers a fresh chat once the run is no longer running", () => {
    const html = renderWith(trace(), withHandoff);

    expect(html).toContain("Hand off to fresh chat");
  });

  it("marks a compaction that refreshed the handoff file", () => {
    const html = renderWith(
      trace({
        compactions: [
          {
            id: "c1",
            dropped_messages: 4,
            estimated_tokens: 900,
            context_window: 8_000,
            summary: "compacted",
            memory: "- a much longer memory than the display summary",
            pinned: true,
            pinned_files: ["src/lib.rs"],
            pinned_chars: 120,
            handoff_written: true,
            created_at: 1_700_000_000_000,
          },
        ],
      }),
      withHandoff,
    );

    expect(html).toContain("handoff saved");
    expect(html).toContain(".MikroTitan/handoff.md updated for the next chat");
  });

  it("offers no handoff without a pinned workspace or while running", () => {
    expect(renderWith(trace({ workspace_root: "" }), withHandoff)).not.toContain(
      "Hand off to fresh chat",
    );
    expect(renderWith(trace({ status: "running" }), withHandoff)).not.toContain(
      "Hand off to fresh chat",
    );
  });
});

describe("AgentTraceView guardrail badges", () => {
  const step = (id: string, output: string, tool = "edit_file") =>
    ({
      id,
      tool,
      status: "blocked",
      risk: "read_only",
      output,
      thought: "",
      arguments: "{}",
      duration_ms: 5,
      truncated: false,
      created_at: 1_700_000_000_000,
    }) as unknown as AgentTrace["steps"][number];

  it("renders distinct LOOP GUARD, POLICY and SYNTAX WARNING badges", () => {
    const html = render(
      trace({
        steps: [
          step("s1", "LOOP GUARD: You already executed this exact call recently."),
          step("s2", "POLICY: You must call read_file on 'notes.txt' before editing or overwriting it."),
          step("s3", "⚠️ SYNTAX WARNING: Your edit introduced a syntax error at line 2, col 1."),
        ],
      }),
    );

    expect(html).toContain("LOOP GUARD");
    expect(html).toContain("POLICY");
    expect(html).toContain("SYNTAX WARNING");
    expect(html).toContain("The loop guard intercepted");
    expect(html).toContain("A policy guardrail rejected");
    expect(html).toContain("Tree-sitter found a syntax error");
  });

  it("ignores markers that only appear inside file content", () => {
    const html = render(
      trace({
        steps: [
          step(
            "s1",
            "// LOOP GUARD docs mention POLICY: and a SYNTAX WARNING in prose.\nconst note = 'LOOP GUARD';\n  POLICY: indented prose is not a guard.",
            "read_file",
          ),
        ],
      }),
    );

    expect(html).not.toContain("The loop guard intercepted");
    expect(html).not.toContain("A policy guardrail rejected");
    expect(html).not.toContain("Tree-sitter found a syntax error");
  });

  it("finds a marker inside a JSON-wrapped tool error", () => {
    const html = render(
      trace({
        steps: [
          step(
            "s1",
            JSON.stringify({
              ok: false,
              error: "⚠️ SYNTAX WARNING: Your edit introduced a syntax error at line 2, col 1.",
            }),
          ),
        ],
      }),
    );

    expect(html).toContain("Tree-sitter found a syntax error");
  });
});
