import { describe, expect, it, vi } from "vitest";

import {
  companionFileFormat,
  filterCompanionsByMainFormat,
  pickRecommendedCompanion,
} from "./DownloadDialog";

vi.mock("../../lib/api", () => ({ api: {} }));
vi.mock("@tauri-apps/plugin-dialog", () => ({
  ask: async () => true,
  open: async () => null,
  save: async () => null,
}));

const projectors = [
  {
    path: "mmproj-model-F16.gguf",
    format: "gguf",
    recommended: true,
    size: 100,
    quant: "F16",
  },
  {
    path: "mmproj-model-Q8_0.gguf",
    format: "gguf",
    recommended: false,
    size: 60,
    quant: "Q8_0",
  },
  {
    path: "qwen3.5-4b.vision.jns",
    format: "jns",
    recommended: true,
    size: 80,
    quant: "JNS",
  },
];

const mtpHeads = [
  {
    path: "mtp-Qwen3.5-4B-Q8_0.gguf",
    format: "gguf",
    recommended: true,
    size: 40,
    quant: "Q8_0",
  },
  {
    path: "qwen3.5-4b-mtp-q4k.jns",
    format: "jns",
    recommended: true,
    size: 25,
    quant: "Q4_K_M",
  },
];

describe("download companion format filter", () => {
  it("infers the format from the format field or the .jns extension", () => {
    expect(companionFileFormat("qwen.vision.jns", "jns")).toBe("jns");
    expect(companionFileFormat("qwen.vision.jns")).toBe("jns");
    expect(companionFileFormat("mmproj-f16.gguf")).toBe("gguf");
    expect(companionFileFormat("file.bin", "gguf")).toBe("gguf");
  });

  it("offers only matching projectors and MTP heads for a Janas build", () => {
    const jnsProjectors = filterCompanionsByMainFormat(projectors, "jns");
    const jnsHeads = filterCompanionsByMainFormat(mtpHeads, "jns");
    expect(jnsProjectors.map((item) => item.path)).toEqual([
      "qwen3.5-4b.vision.jns",
    ]);
    expect(jnsHeads.map((item) => item.path)).toEqual([
      "qwen3.5-4b-mtp-q4k.jns",
    ]);
    expect(pickRecommendedCompanion(jnsProjectors)?.path).toBe(
      "qwen3.5-4b.vision.jns",
    );
    expect(pickRecommendedCompanion(jnsHeads)?.path).toBe(
      "qwen3.5-4b-mtp-q4k.jns",
    );
  });

  it("offers only GGUF mmproj and heads for a GGUF build", () => {
    const ggufProjectors = filterCompanionsByMainFormat(projectors, "gguf");
    const ggufHeads = filterCompanionsByMainFormat(mtpHeads, "gguf");
    expect(ggufProjectors.map((item) => item.path)).toEqual([
      "mmproj-model-F16.gguf",
      "mmproj-model-Q8_0.gguf",
    ]);
    expect(ggufHeads.map((item) => item.path)).toEqual([
      "mtp-Qwen3.5-4B-Q8_0.gguf",
    ]);
    expect(pickRecommendedCompanion(ggufProjectors)?.path).toBe(
      "mmproj-model-F16.gguf",
    );
    expect(pickRecommendedCompanion(ggufHeads)?.path).toBe(
      "mtp-Qwen3.5-4B-Q8_0.gguf",
    );
  });
});
