import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

import type { JnsMtpInspection, LibraryModel } from "../../types";
import {
  MtpActions,
  buildMtpCleanupItems,
  isLibraryModelVisible,
} from "./ModelLibraryView";

vi.mock("../../lib/api", () => ({ api: {} }));
vi.mock("@tauri-apps/plugin-dialog", () => ({
  ask: async () => true,
  open: async () => null,
  save: async () => null,
}));

const fit: LibraryModel["fit"] = {
  tier: "fits_vram",
  label: "Fits VRAM",
  reason: "test",
  file_size_bytes: 1_000_000,
  kv_cache_bytes: 0,
  runtime_overhead_bytes: 0,
  total_needed_bytes: 1_000_000,
  block_count: null,
  recommended_gpu_layers: 0,
  recommended_ctx_size: 4_096,
  uses_ssd_streaming: false,
};

function model(overrides: Partial<LibraryModel> = {}): LibraryModel {
  return {
    name: "qwen4",
    path: "/models/qwen4.jns",
    format: "JNS",
    size_bytes: 1_000_000,
    quant: "Q4_K_M",
    architecture: "Qwen4",
    parameters: "8B",
    publisher: "local",
    repo: "org/repo",
    downloaded_at: null,
    thinking: false,
    tools: false,
    capabilities_source: "test",
    duplicate: false,
    same_repo_count: 1,
    fit,
    lora: false,
    mmproj: false,
    mtp_sidecar: false,
    mtp_head: false,
    mtp_configured: true,
    mtp_sidecar_path: "/models/qwen4-mtp.jns",
    ...overrides,
  };
}

const main = model();
const sidecar = model({
  name: "qwen4-mtp",
  path: "/models/qwen4-mtp.jns",
  mtp_sidecar: true,
  mtp_configured: false,
  mtp_sidecar_path: null,
});
const head = model({
  name: "qwen4-mtp-q4k",
  path: "/models/qwen4-mtp-q4k.jns",
  mtp_head: true,
  mtp_configured: false,
  mtp_sidecar_path: null,
});
const nativeMain = model({
  name: "Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-Q4_K_M",
  path: "/models/Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-Q4_K_M.jns",
  mtp_configured: false,
  mtp_sidecar_path: null,
});

const inspection: JnsMtpInspection = {
  main: main.path,
  sidecar: "/models/qwen4-mtp.jns",
  sidecar_exists: true,
  heads: [
    {
      path: head.path,
      file_name: "qwen4-mtp-q4k.jns",
      size_bytes: 1_000,
      kind: "jns",
    },
  ],
};

function actions(target: LibraryModel): string {
  return renderToStaticMarkup(
    <MtpActions
      model={target}
      busy={false}
      canUnpair
      onUnpair={() => undefined}
      onCleanup={() => undefined}
    />,
  );
}

describe("Library MTP actions", () => {
  it("shows Unpair on the main row and hides MTP rows", () => {
    const visible = [main, sidecar, head, nativeMain].filter(
      isLibraryModelVisible,
    );
    expect(visible.map((entry) => entry.name)).toEqual([
      "qwen4",
      "Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-Q4_K_M",
    ]);

    const markup = actions(main);
    expect(markup).toContain("MTP paired");
    expect(markup).toContain("Unpair");
    expect(markup).toContain("MTP files");

    expect(actions(sidecar)).toBe("");
    expect(actions(head)).toBe("");
  });

  it("lists the hidden downloaded head for MTP cleanup", () => {
    const items = buildMtpCleanupItems(main, inspection, true);
    expect(items.map((item) => item.kind)).toEqual(["sidecar", "head"]);
    expect(items[1]).toMatchObject({
      path: head.path,
      label: "qwen4-mtp-q4k.jns",
      size_bytes: 1_000,
    });

    const withoutSidecar = model({
      mtp_configured: false,
      mtp_sidecar_path: null,
    });
    const headOnly = buildMtpCleanupItems(
      withoutSidecar,
      { ...inspection, sidecar_exists: false },
      true,
    );
    expect(headOnly.map((item) => item.kind)).toEqual(["head"]);
  });
});
