import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";

import type {
  CompanionCandidate,
  CompanionPairing,
  GgufCompanionInfo,
  LibraryModel,
} from "../../types";
import {
  CompanionRowBadges,
  isLibraryModelVisible,
  modelSearchText,
} from "./ModelLibraryView";
import { CompanionDrawer } from "./CompanionDrawer";
import { MoeBadge } from "./MoeBadge";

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
    moe: false,
    expert_count: null,
    expert_used_count: null,
    mtp_sidecar: false,
    mtp_head: false,
    mtp_configured: false,
    mtp_sidecar_path: null,
    ...overrides,
  };
}

function companionInfo(
  path: string,
  overrides: Partial<GgufCompanionInfo> = {},
): GgufCompanionInfo {
  return {
    path,
    file_name: path.split("/").pop() ?? path,
    role: "main_llm",
    architecture: "qwen35",
    name: "Qwen",
    tokenizer_model: null,
    vocab_size: null,
    context_length: null,
    projection_dim: null,
    moe: false,
    expert_count: null,
    expert_used_count: null,
    parameter_estimate: null,
    byte_size: 1_000_000,
    quant: "Q4_K_M",
    tensor_count: 0,
    vision_tensor_count: 0,
    vision_markers: [],
    vision_family: null,
    nextn_layers: 0,
    mtp_head: null,
    general_type: null,
    adapter_alpha: null,
    ...overrides,
  };
}

function candidate(
  path: string,
  overrides: Partial<CompanionCandidate> = {},
): CompanionCandidate {
  return {
    path,
    file_name: path.split("/").pop() ?? path,
    architecture: "qwen35",
    vocab_size: null,
    quant: "JNS",
    parameter_estimate: null,
    size_bytes: 50_000,
    score: 80,
    compatible: true,
    reasons: [],
    ...overrides,
  };
}

function pairing(
  engine: "llama" | "janas",
  overrides: Partial<CompanionPairing> = {},
): CompanionPairing {
  const mainPath =
    engine === "janas" ? "/models/qwen3.5-4b.jns" : "/models/qwen3.5-4b.gguf";
  return {
    engine,
    main: companionInfo(mainPath, {
      role: "vision_main",
      vision_family: "qwen3.5-vl",
    }),
    vision: {
      bound_path: null,
      recommended: null,
      candidates: [],
      missing: true,
      message: "Missing projector",
    },
    draft: {
      bound_path: null,
      recommended: null,
      candidates: [],
      paired: false,
      message: "No draft",
      combined_bytes: 0,
    },
    mtp: {
      bound_path: null,
      recommended: null,
      candidates: [],
      message: "No MTP head",
    },
    lora: {
      bound: [],
      candidates: [],
      message: "No LoRA",
      combined_bytes: 0,
    },
    combined_size_bytes: 1_000_000,
    estimated_runtime_bytes: 1_000_000,
    estimated_ram_bytes: 1_000_000,
    estimated_vram_bytes: 1_000_000,
    repo: null,
    active_bundle_id: null,
    cleanup: [],
    ...overrides,
  };
}

const jnsMain = model();
const hiddenSidecar = model({
  name: "qwen4-mtp",
  path: "/models/qwen4-mtp.jns",
  mtp_sidecar: true,
});
const hiddenHead = model({
  name: "qwen4-mtp-q4k",
  path: "/models/qwen4-mtp-q4k.jns",
  mtp_head: true,
});
const hiddenProjector = model({
  name: "qwen4.vision",
  path: "/models/qwen4.vision.jns",
  format: "JNS",
  mmproj: true,
});

describe("Library companion rows", () => {
  it("hides sidecars, heads and Janas vision encoders from the main list", () => {
    const visible = [jnsMain, hiddenSidecar, hiddenHead, hiddenProjector].filter(
      isLibraryModelVisible,
    );
    expect(visible.map((entry) => entry.name)).toEqual(["qwen4"]);
    // A GGUF mmproj is already hidden by the backend scan and keeps the same
    // visibility rule.
    const ggufMain = model({
      name: "qwen4",
      path: "/models/qwen4.gguf",
      format: "GGUF",
    });
    expect(isLibraryModelVisible(ggufMain)).toBe(true);
  });

  it("shows the same compact badges for a Janas row without draft or LoRA", () => {
    const info = companionInfo("/models/qwen3.5-4b.jns", {
      role: "vision_main",
      vision_family: "qwen3.5-vl",
    });
    const pairingValue = pairing("janas", {
      main: info,
      vision: {
        bound_path: null,
        recommended: candidate("/models/qwen3.5-4b-q8.vision.jns"),
        candidates: [candidate("/models/qwen3.5-4b-q8.vision.jns")],
        missing: true,
        message: "Missing projector",
      },
      mtp: {
        bound_path: null,
        recommended: candidate("/models/qwen3.5-4b-mtp-q4k.jns"),
        candidates: [candidate("/models/qwen3.5-4b-mtp-q4k.jns")],
        message: "MTP head available",
      },
    });
    const html = renderToStaticMarkup(
      <CompanionRowBadges
        model={jnsMain}
        info={info}
        pairing={pairingValue}
        busy={false}
        onQuickPair={() => undefined}
        onOpenPairing={() => undefined}
      />,
    );
    expect(html).toContain("Missing projector · Pair");
    expect(html).toContain("MTP head available · Pair");
    expect(html).not.toContain("Draft");
    expect(html).not.toContain("LoRA");
    expect(html).not.toContain("Pair MTP");
  });

  it("shows bound vision, MTP and llama-only speculation badges", () => {
    const ggufMain = model({
      name: "qwen3.5-4b",
      path: "/models/qwen3.5-4b.gguf",
      format: "GGUF",
    });
    const info = companionInfo(ggufMain.path, {
      role: "vision_main",
      vision_family: "qwen3.5-vl",
    });
    const draft = candidate("/models/qwen3.5-0.8b.gguf");
    const pairingValue = pairing("llama", {
      main: info,
      vision: {
        bound_path: "/models/mmproj-f16.gguf",
        recommended: null,
        candidates: [],
        missing: false,
        message: "Vision ready",
      },
      draft: {
        bound_path: draft.path,
        recommended: draft,
        candidates: [draft],
        paired: true,
        message: "Draft paired",
        combined_bytes: 500_000,
      },
      mtp: {
        bound_path: "/models/mtp-qwen.gguf",
        recommended: null,
        candidates: [],
        message: "MTP paired",
      },
      lora: {
        bound: [{ path: "/models/style.gguf", scale: 1 }],
        candidates: [],
        message: "LoRA bound",
        combined_bytes: 10_000,
      },
    });
    const html = renderToStaticMarkup(
      <CompanionRowBadges
        model={ggufMain}
        info={info}
        pairing={pairingValue}
        busy={false}
        onQuickPair={() => undefined}
        onOpenPairing={() => undefined}
      />,
    );
    expect(html).toContain("Vision ready");
    expect(html).toContain("MTP paired");
    expect(html).toContain("Draft paired");
    expect(html).toContain("LoRA ×1");
  });
});

describe("MoE badge", () => {
  it("shows expert counts and explains Direct CPU MoE Auto-Tune", () => {
    const html = renderToStaticMarkup(
      <MoeBadge moe expertCount={64} expertUsedCount={4} />,
    );
    expect(html).toContain("MoE");
    expect(html).toContain("64 experts");
    expect(html).toContain("4 active");
    expect(html).toContain("Direct CPU MoE");
  });

  it("marks an MoE whose header has no expert counts", () => {
    const html = renderToStaticMarkup(
      <MoeBadge moe expertCount={null} expertUsedCount={null} />,
    );
    expect(html).toContain("MoE");
    expect(html).toContain("expert weights");
  });

  it("renders nothing for a dense model", () => {
    expect(
      renderToStaticMarkup(
        <MoeBadge moe={false} expertCount={null} expertUsedCount={null} />,
      ),
    ).toBe("");
  });

  it("matches MoE search terms including counts and Auto-Tune", () => {
    const moe = model({
      moe: true,
      expert_count: 64,
      expert_used_count: 4,
    });
    const text = modelSearchText(moe);
    for (const term of [
      "moe",
      "mixture of experts",
      "64 experts",
      "4 active",
      "direct cpu moe",
      "auto-tune",
    ]) {
      expect(text).toContain(term);
    }
    const weightsOnly = modelSearchText(model({ moe: true }));
    expect(weightsOnly).toContain("expert weights");
    expect(modelSearchText(model())).not.toContain("moe");
  });
});

describe("shared CompanionDrawer", () => {
  const renderDrawer = (value: CompanionPairing) =>
    renderToStaticMarkup(
      <CompanionDrawer
        pairing={value}
        models={[]}
        onClose={() => undefined}
        onUse={async () => undefined}
        onChanged={() => undefined}
        onStartDownload={async () => "job"}
      />,
    );

  it("renders the shared sections and cleanup/unpair for Janas only", () => {
    const info = companionInfo("/models/qwen3.5-4b.jns", {
      role: "vision_main",
      vision_family: "qwen3.5-vl",
    });
    const value = pairing("janas", {
      main: info,
      repo: null,
      cleanup: [
        {
          path: "/models/qwen3.5-4b.vision.jns",
          label: "qwen3.5-4b.vision.jns",
          kind: "projector",
          size_bytes: 100,
          exists: true,
          paired: true,
        },
      ],
    });
    const html = renderDrawer(value);
    expect(html).toContain("Vision projector");
    expect(html).toContain("MTP head");
    expect(html).toContain("Companion files and cleanup");
    expect(html).toContain("Unpair");
    expect(html).toContain("Janas discovers");
    expect(html).toContain("Test pair");
    expect(html).toContain("Use bundle");
    expect(html).not.toContain("Speculative draft model");
    expect(html).not.toContain("LoRA adapters");
  });

  it("surfaces MoE expert counts and Direct CPU MoE Auto-Tune in the header", () => {
    const info = companionInfo("/models/lfm2.5-24b-a2b.gguf", {
      moe: true,
      expert_count: 64,
      expert_used_count: 4,
    });
    const html = renderDrawer(pairing("llama", { main: info, repo: null }));
    expect(html).toContain("MoE");
    expect(html).toContain("64 experts");
    expect(html).toContain("4 active");
    expect(html).toContain("Direct CPU MoE");
  });

  it("keeps draft and LoRA sections for a GGUF bundle", () => {
    const info = companionInfo("/models/qwen3.5-4b.gguf", {
      role: "vision_main",
      vision_family: "qwen3.5-vl",
    });
    const html = renderDrawer(
      pairing("llama", {
        main: info,
        repo: null,
      }),
    );
    expect(html).toContain("Vision projector");
    expect(html).toContain("MTP head");
    expect(html).toContain("Speculative draft model");
    expect(html).toContain("LoRA adapters");
    expect(html).not.toContain("Janas discovers");
  });
});
