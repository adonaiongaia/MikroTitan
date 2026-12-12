import { describe, expect, it } from "vitest";

import { mtpSidecarPath } from "./format";

describe("mtpSidecarPath", () => {
  it("names the sidecar beside a .jns main model", () => {
    expect(mtpSidecarPath("/models/qwen4/Qwen4-35B-A3B.jns")).toBe(
      "/models/qwen4/Qwen4-35B-A3B-mtp.jns",
    );
  });

  it("replaces a .gguf main extension", () => {
    expect(mtpSidecarPath("/models/qwen4/Qwen4-35B-A3B.gguf")).toBe(
      "/models/qwen4/Qwen4-35B-A3B-mtp.jns",
    );
  });

  it("keeps dots in the model name", () => {
    expect(mtpSidecarPath("/models/qwen3.8-flash-next.jns")).toBe(
      "/models/qwen3.8-flash-next-mtp.jns",
    );
  });
});
