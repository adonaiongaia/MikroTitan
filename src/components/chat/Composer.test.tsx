import type { ComponentProps } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import {
  HANDOFF_RESUME_PROMPT,
  handoffBannerState,
} from "../../lib/handoff";
import { shortcutLabel } from "../../lib/shortcuts";
import type { AgentHandoffInfo, AgentRunStatus } from "../../types";
import { Composer } from "./Composer";

const info: AgentHandoffInfo = {
  content: "# Handoff\n\n- Next step",
  updated_at: "2026-12-07 20:00",
  byte_size: 2048,
};

type ResumeMessage = {
  role: "user" | "assistant";
  content: string;
  agentTrace?: { status: AgentRunStatus };
};

const failedResume: ResumeMessage[] = [
  { role: "user", content: HANDOFF_RESUME_PROMPT },
  {
    role: "assistant",
    content: "Stopped halfway.",
    agentTrace: { status: "error" },
  },
];

const completedResume: ResumeMessage[] = [
  { role: "user", content: HANDOFF_RESUME_PROMPT },
  {
    role: "assistant",
    content: "Finished.",
    agentTrace: { status: "completed" },
  },
];

const baseProps: ComponentProps<typeof Composer> = {
  value: "",
  onChange: () => undefined,
  onSend: () => undefined,
  onStop: () => undefined,
  streaming: false,
  ready: true,
  contextUsed: 0,
  contextMax: 8_192,
  handoff: null,
  handoffRetry: false,
  onResumeHandoff: () => undefined,
  onRetryHandoff: () => undefined,
  onArchiveHandoff: () => undefined,
  pinnedTokens: 0,
  contextCategories: [],
  onToggleContextPin: () => undefined,
  onToggleContextEvict: () => undefined,
  onRestoreEvictedContext: () => undefined,
  internet: false,
  onInternetChange: () => undefined,
  agentMode: true,
  onAgentModeChange: () => undefined,
  images: [],
  onAddImages: () => undefined,
  onRemoveImage: () => undefined,
  projectName: null,
  projectTokens: 0,
  workspaceRoot: "/tmp/workspace",
  workspaceLocked: false,
  onPickProject: () => undefined,
  onClearProject: () => undefined,
  activity: null,
  error: null,
  onDismissError: () => undefined,
  docsCount: 0,
  docsLabel: null,
  onOpenDocs: () => undefined,
  ragNotice: null,
  onDismissRagNotice: () => undefined,
  voice: {
    enabled: false,
    ready: false,
    status: null,
    activation: "toggle",
    autoSend: false,
    stripNonSpeech: true,
    onAutoSendChange: () => undefined,
    onTranscript: () => undefined,
    onAutoSendTranscript: () => undefined,
    onOpenSettings: () => undefined,
  },
};

function renderBanner(messages: ResumeMessage[]): string {
  const banner = handoffBannerState({ info, draft: "", messages });
  return renderToStaticMarkup(
    <Composer
      {...baseProps}
      handoff={banner.visible ? info : null}
      handoffRetry={banner.retry}
    />,
  );
}

describe("Composer remote Link wording", () => {
  it("asks to connect when a remote Link is not ready", () => {
    const html = renderToStaticMarkup(
      <Composer {...baseProps} agentMode={false} ready={false} remote />,
    );
    expect(html).toContain("Connect a Remote Link to begin chatting");
    expect(html).not.toContain("Start an engine to begin chatting");
  });

  it("uses remote wording when a remote Link is ready", () => {
    const html = renderToStaticMarkup(
      <Composer {...baseProps} agentMode={false} remote />,
    );
    expect(html).toContain("Message the remote model…");
    expect(html).toContain("Remote Link");
    expect(html).not.toContain("local engine");
  });
});

describe("Composer handoff banner", () => {
  it("offers a retry after a failed resume", () => {
    const html = renderBanner(failedResume);
    expect(html).toContain("kept for a retry");
    expect(html).toContain("The last resume did not finish");
    expect(html).toContain("Retry from handoff");
    expect(html).not.toContain("Resume from handoff");
  });

  it("stays hidden after a completed resume", () => {
    const html = renderBanner(completedResume);
    expect(html).not.toContain("Retry from handoff");
    expect(html).not.toContain("Resume from handoff");
    expect(html).not.toContain("handoff.md");
  });

  it("offers the resume in a fresh chat", () => {
    const html = renderBanner([]);
    expect(html).toContain("detected in");
    expect(html).toContain("Resume from handoff");
    expect(html).not.toContain("Retry from handoff");
  });
});

describe("Composer batch attachments", () => {
  it("shows PDF page labels, compression savings and Clear all", () => {
    const html = renderToStaticMarkup(
      <Composer
        {...baseProps}
        images={[
          {
            name: "report.pdf · p.1",
            data_url: "data:image/png;base64,AA==",
            tokens: 1197,
            width: 1280,
            height: 720,
            original_width: 3840,
            original_height: 2160,
            source: { kind: "pdf", file_name: "report.pdf", page: 1 },
          },
          {
            name: "report.pdf · p.2",
            data_url: "data:image/png;base64,AA==",
            tokens: 1197,
            width: 1280,
            height: 720,
            original_width: 3840,
            original_height: 2160,
            source: { kind: "pdf", file_name: "report.pdf", page: 2 },
          },
        ]}
      />,
    );
    expect(html).toContain("report.pdf · p.1");
    expect(html).toContain("report.pdf · p.2");
    expect(html).toContain("3840×2160 → 1280×720 · ~1197 tokens");
    expect(html).toContain("Clear all");
  });

  it("accepts PDFs and describes the 12-attachment limit", () => {
    const html = renderToStaticMarkup(
      <Composer {...baseProps} agentMode={false} />,
    );
    expect(html).toContain(".pdf");
    expect(html).toContain("up to 12 attachments");
  });
});

describe("Composer symbols pill", () => {
  it("shows the indexed symbol count beside the workspace path", () => {
    const html = renderToStaticMarkup(
      <Composer
        {...baseProps}
        symbolsBadge={{ count: 42, indexing: false }}
        onOpenSymbols={() => undefined}
      />,
    );
    expect(html).toContain("Symbols");
    expect(html).toContain("42");
    expect(html).toContain("Symbols · 42 indexed");
    expect(html).toContain(shortcutLabel("symbol-search"));
  });

  it("shows an indexing placeholder while the workspace is parsed", () => {
    const html = renderToStaticMarkup(
      <Composer
        {...baseProps}
        symbolsBadge={{ count: 42, indexing: true }}
        onOpenSymbols={() => undefined}
      />,
    );
    expect(html).toContain("Indexing workspace symbols");
    expect(html).toContain("…");
    expect(html).not.toContain("Symbols · 42 indexed");
  });
});
