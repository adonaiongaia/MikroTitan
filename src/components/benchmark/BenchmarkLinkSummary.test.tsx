import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import { BenchmarkMatrix } from "./BenchmarkMatrix";
import { BenchmarkProgressPanel } from "./BenchmarkProgressPanel";
import type {
  BenchmarkProgress,
  BenchmarkRunResult,
  BenchmarkSuite,
} from "./types";

function remoteResult(
  overrides: Partial<BenchmarkRunResult> = {},
): BenchmarkRunResult {
  return {
    target_id: "remote-a",
    target_label: "Remote A",
    engine: "remote",
    ttft_ms: 120,
    prefill_tps: 800,
    decode_tps: 60,
    total_duration_ms: 2000,
    tokens_generated: 128,
    peak_rss_bytes: null,
    ssd_bytes_read: null,
    peak_ssd_mbps: null,
    peak_iops: null,
    adapter_warnings: [],
    status: "completed",
    error: null,
    engine_version: "stub",
    adapter: "remote",
    ...overrides,
  };
}

const suite: BenchmarkSuite = {
  id: "suite-1",
  created_at_ms: 1_700_000_000_000,
  workload: {
    preset: "short",
    label: "Short chat",
    prompt: "Hi",
    seed: 1,
    temperature: 0.7,
    max_tokens: 128,
    structured: false,
  },
  warmup: true,
  targets: [],
  results: [
    remoteResult(),
    remoteResult({
      target_id: "remote-b",
      target_label: "Remote B",
      ttft_ms: 140,
      decode_tps: 55,
    }),
  ],
  hardware: {
    os: "Linux",
    arch: "x86_64",
    cpu: "Test CPU",
    cores: 8,
    mem_total_bytes: 16 * 1024 ** 3,
    gpu: {
      present: false,
      name: "",
      utilization: null,
      memory_used: null,
      memory_total: null,
    },
    npu: {
      present: false,
      name: "",
      utilization: null,
      memory_used: null,
      memory_total: null,
    },
  },
  status: "completed",
  error: null,
  duration_ms: 4000,
};

describe("Remote Link benchmark UI", () => {
  it("marks unmeasured summary cards for completed remote targets", () => {
    const html = renderToStaticMarkup(
      <BenchmarkMatrix
        suite={suite}
        copied={false}
        busy={false}
        onCopy={() => undefined}
      />,
    );
    expect(html.match(/Not measured for these targets\./g)).toHaveLength(2);
    expect(html).not.toContain("No completed target.");
    expect(html).toContain("Remote Link");
    expect(html).toMatch(/Remote A<\/span><span[^>]*>N\/A/);
  });

  it("hides local-only process metrics during a remote progress update", () => {
    const progress: BenchmarkProgress = {
      suite_id: "suite-1",
      target_index: 0,
      target_count: 1,
      target_id: "remote-a",
      target_label: "Remote A",
      engine: "remote",
      phase: "measuring",
      tokens_generated: 32,
      live_tps: 12.3,
      elapsed_ms: 1500,
      rss_bytes: 1024 * 1024,
      read_bytes_per_sec: 2048,
      read_ops_per_sec: 42,
      message: "Measuring remote stream",
    };
    const html = renderToStaticMarkup(
      <BenchmarkProgressPanel
        progress={progress}
        targetCount={1}
        maxTokens={128}
        busy
        onCancel={() => undefined}
      />,
    );
    expect(html).toContain(
      "Remote Link targets do not report local process or SSD metrics.",
    );
    expect(html).not.toContain("cached reads count as calls");
    expect(html).toMatch(/Peak RSS<\/p><p[^>]*>—<\/p>/);
    expect(html).toMatch(/SSD read \(gen\)<\/p><p[^>]*>—<\/p>/);
    expect(html).toMatch(/Read calls\/s<\/p><p[^>]*>—<\/p>/);
  });
});
