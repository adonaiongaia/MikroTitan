import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

import type { ConverterController } from "../../hooks/useConverter";
import type { ConversionFinished } from "../../types";
import { ConverterView } from "./ConverterView";

vi.mock("../../hooks/useSettings", () => ({
  useSettings: () => ({
    settings: { models_dir: "/models" },
    loading: false,
    error: null,
    save: async () => undefined,
    refresh: async () => undefined,
    adoptSettings: (next: unknown) => next,
  }),
}));

vi.mock("../../lib/api", () => ({
  api: { conversionPreflight: async () => null },
}));

vi.mock("@tauri-apps/api/webview", () => ({
  getCurrentWebview: () => ({
    onDragDropEvent: async () => () => undefined,
  }),
}));

vi.mock("@tauri-apps/plugin-dialog", () => ({
  open: async () => null,
  save: async () => null,
}));

function headFinished(
  overrides: Partial<ConversionFinished> = {},
): ConversionFinished {
  return {
    run_id: "run-head",
    success: true,
    code: 0,
    elapsed_ms: 1_200,
    output_path: "/models/gemma-4-e2b-mtp.jns",
    output_size: 4_096,
    mtp_path: "/models/gemma-4-e2b-mtp.jns",
    mtp_size: 4_096,
    deleted_source: false,
    warnings: [],
    message: "Conversion complete",
    kind: "head",
    ...overrides,
  };
}

function controller(finished: ConversionFinished): ConverterController {
  return {
    logs: [],
    progress: null,
    started: null,
    finished,
    running: false,
    error: null,
    start: async () => undefined,
    startHead: async () => undefined,
    startHeadAfterDownload: async () => undefined,
    cancel: async () => undefined,
    clear: () => undefined,
  };
}

function renderCard(finished: ConversionFinished): string {
  return renderToStaticMarkup(
    <ConverterView
      onUseModel={async () => undefined}
      converter={controller(finished)}
    />,
  );
}

describe("ConverterView head result card", () => {
  it("names a head result and hides Use this model", () => {
    const html = renderCard(headFinished());
    expect(html).toContain("MTP head converted");
    expect(html).not.toContain("Compiled successfully");
    expect(html).not.toContain("Use this model");
  });

  it("shows the error when the chained head cannot start", () => {
    const html = renderCard(
      headFinished({
        success: false,
        code: null,
        output_size: 0,
        mtp_path: null,
        mtp_size: 0,
        message:
          "The model converted, but the MTP head could not start: hf2jns_mtp was not found.",
      }),
    );
    expect(html).toContain("MTP head conversion failed");
    expect(html).toContain("hf2jns_mtp was not found");
    expect(html).not.toContain("Use this model");
  });
});
