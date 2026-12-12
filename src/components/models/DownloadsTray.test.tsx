import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import type { DownloadProgress } from "../../types";
import { DownloadsTray } from "./DownloadsTray";

const main =
  "/models/unsloth/gemma-4-E2B-it-GGUF/gemma-4-E2B-it-Q4_K_M.gguf";
const head = "/models/unsloth/gemma-4-E2B-it-GGUF/mtp-gemma-4-E2B-it.gguf";
const sidecar =
  "/models/unsloth/gemma-4-E2B-it-GGUF/gemma-4-E2B-it-Q4_K_M-mtp.jns";

function complete(overrides: Partial<DownloadProgress> = {}): DownloadProgress {
  return {
    id: "job-1",
    repo: "unsloth/gemma-4-E2B-it-GGUF",
    file: "mtp-gemma-4-E2B-it.gguf",
    downloaded: 4_096,
    total: 4_096,
    percent: 100,
    files_done: 2,
    files_total: 2,
    status: "complete",
    message: "Downloaded 2 file(s).",
    saved_path: "/models/unsloth/gemma-4-E2B-it-GGUF",
    matching_base: null,
    mtp_head: head,
    mtp_main: main,
    ...overrides,
  };
}

function render(
  builtHeads: Record<string, true>,
  mtpMain: string = main,
): string {
  return renderToStaticMarkup(
    <DownloadsTray
      downloads={{ "job-1": complete({ mtp_main: mtpMain }) }}
      onCancel={() => undefined}
      onPause={() => undefined}
      onResume={() => undefined}
      onClearFinished={() => undefined}
      onConvertHead={() => undefined}
      builtHeads={builtHeads}
    />,
  );
}

describe("DownloadsTray MTP head offer", () => {
  it("offers the conversion before the sidecar exists", () => {
    const html = render({});
    expect(html).toContain("Convert MTP head");
    expect(html).not.toContain("MTP sidecar built");
  });

  it("marks the offer done after the sidecar is built", () => {
    const html = render({ [sidecar]: true });
    expect(html).toContain("MTP sidecar built");
    expect(html).not.toContain("Convert MTP head");
  });

  it("matches the sidecar when the downloaded main is already .jns", () => {
    const jnsMain =
      "/models/unsloth/qwen4/Qwen4-35B-A3B-Q4_K_M.jns";
    const jnsSidecar =
      "/models/unsloth/qwen4/Qwen4-35B-A3B-Q4_K_M-mtp.jns";
    const html = render({ [jnsSidecar]: true }, jnsMain);
    expect(html).toContain("MTP sidecar built");
    expect(html).not.toContain("Convert MTP head");
  });
});
