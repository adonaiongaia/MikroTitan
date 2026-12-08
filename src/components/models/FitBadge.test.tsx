import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import type { ModelFitEstimate } from "../../types";
import { FitBadge } from "./FitBadge";

function estimate(
  overrides: Partial<ModelFitEstimate> = {},
): ModelFitEstimate {
  return {
    tier: "requires_ssd_streaming",
    label: "SSD Stream (.jns)",
    reason:
      "42.0 GB working set exceeds 16.0 GB system RAM; stream the .jns from the SSD with janas-server.",
    file_size_bytes: 42_000_000_000,
    kv_cache_bytes: 0,
    runtime_overhead_bytes: 0,
    total_needed_bytes: 42_000_000_000,
    block_count: 80,
    recommended_gpu_layers: 0,
    recommended_ctx_size: 8192,
    uses_ssd_streaming: true,
    ...overrides,
  };
}

describe("FitBadge", () => {
  it("names SSD streaming on a .jns file", () => {
    const html = renderToStaticMarkup(
      <FitBadge fit={estimate()} format="JNS" />,
    );
    expect(html).toContain("SSD Stream (.jns)");
  });

  it("does not claim the .jns path for a GGUF", () => {
    const html = renderToStaticMarkup(
      <FitBadge fit={estimate()} format="GGUF" />,
    );
    expect(html).toContain("Exceeds RAM");
    expect(html).not.toContain("SSD Stream (.jns)");
    expect(html).toContain("compile it to .jns");
  });

  it("does not blame the drive for a GGUF that cannot load at all", () => {
    const html = renderToStaticMarkup(
      <FitBadge
        fit={estimate({
          tier: "tight_or_slow",
          label: "Exceeds RAM (Slow Disk)",
          reason:
            "42.0 GB working set exceeds 16.0 GB system RAM and the last storage benchmark was 120 MB/s (below 500 MB/s): SSD streaming will be I/O-bound.",
        })}
        format="GGUF"
      />,
    );
    expect(html).toContain("Exceeds RAM");
    expect(html).not.toContain("Slow Disk");
    expect(html).not.toContain("SSD streaming will be I/O-bound");
    expect(html).toContain("bottleneck .jns streaming");
  });

  it("keeps the slow-disk warning on a .jns file", () => {
    const html = renderToStaticMarkup(
      <FitBadge
        fit={estimate({
          tier: "tight_or_slow",
          label: "Exceeds RAM (Slow Disk)",
          reason:
            "42.0 GB working set exceeds 16.0 GB system RAM and the last storage benchmark was 120 MB/s (below 500 MB/s): SSD streaming will be I/O-bound.",
        })}
        format="JNS"
      />,
    );
    expect(html).toContain("Exceeds RAM (Slow Disk)");
    expect(html).toContain("too slow to stream comfortably");
  });

  it("keeps the regular label for a file that fits", () => {
    const html = renderToStaticMarkup(
      <FitBadge
        fit={estimate({
          tier: "fits_vram",
          label: "Fits VRAM",
          uses_ssd_streaming: false,
        })}
        format="GGUF"
      />,
    );
    expect(html).toContain("Fits VRAM");
  });
});
