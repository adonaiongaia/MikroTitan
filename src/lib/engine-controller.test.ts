import { describe, expect, it } from "vitest";

import { effectiveSpecType, selectedLaunch } from "./engine-controller";
import type { ActiveEngineInfo, EngineSnapshot } from "../types";

function snapshot(patch: Partial<EngineSnapshot> = {}): EngineSnapshot {
  return {
    status: "ready",
    detail: "",
    pid: 41,
    model: "/models/qwen.gguf",
    port: 8081,
    started_at_ms: 1,
    ...patch,
  };
}

function active(kind: ActiveEngineInfo["kind"]): ActiveEngineInfo {
  return {
    kind,
    pid: 41,
    host: "127.0.0.1",
    port: 8081,
    model: kind === "llama" ? "/models/qwen.gguf" : "/models/janas.jns",
    context_window: 8192,
    mmproj_path: null,
    version: "b123",
    adapter: "test",
    warning: null,
    started_at_ms: 1,
  };
}

describe("effectiveSpecType", () => {
  it("claims draft-mtp only when a model can actually run it", () => {
    expect(effectiveSpecType("mtp", "", "", null, true)).toBe("draft-mtp");
    expect(effectiveSpecType("mtp", "", "", null, false)).toBeNull();
    expect(effectiveSpecType("mtp", "", "/models/mtp-head.gguf", null, false)).toBe(
      "draft-mtp",
    );
  });

  it("keeps a draft model on its own mode even in MTP mode", () => {
    expect(effectiveSpecType("mtp", "/models/draft.gguf", "", null, false)).toBe(
      "draft-simple",
    );
    expect(
      effectiveSpecType("mtp", "/models/draft.gguf", "", "draft-dflash", false),
    ).toBe("draft-dflash");
  });
});

describe("selectedLaunch", () => {
  it("is null while idle, even if the snapshot keeps the last model", () => {
    expect(
      selectedLaunch("llama", null, snapshot({ pid: null, model: null })),
    ).toBeNull();
    expect(selectedLaunch("llama", null, snapshot({ pid: null }))).toBeNull();
  });

  it("describes the running launch of the selected engine", () => {
    const launch = active("llama");
    expect(selectedLaunch("llama", launch, snapshot())).toBe(launch);
  });

  it("ignores the old child while a switch to the other engine is pending", () => {
    expect(selectedLaunch("janas", active("llama"), snapshot())).toBeNull();
  });

  it("does not trust a snapshot after the child exits", () => {
    expect(
      selectedLaunch("llama", active("llama"), snapshot({ pid: null })),
    ).toBeNull();
  });
});