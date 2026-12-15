import { describe, expect, it } from "vitest";

import { janasKvLabel, mtpSidecarPath } from "./format";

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

describe("janasKvLabel", () => {
  it("labels each Janas KV cache mode", () => {
    expect(janasKvLabel("auto")).toBe("auto");
    expect(janasKvLabel("8")).toBe("8-bit");
    expect(janasKvLabel("16")).toBe("16-bit");
    expect(janasKvLabel("k8v4")).toBe("k8v4");
    expect(janasKvLabel("fp16")).toBe("fp16");
    expect(janasKvLabel("f16")).toBe("fp16");
    expect(janasKvLabel("bf16")).toBe("bf16");
    expect(janasKvLabel("")).toBe("auto");
  });
});
