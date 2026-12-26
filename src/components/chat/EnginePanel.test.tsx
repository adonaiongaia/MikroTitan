// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { DEFAULT_AGENT_PREFERENCES } from "../../hooks/useAgentPreferences";
import { DEFAULT_ENGINE_PREFERENCES } from "../../hooks/useEnginePreferences";
import { DEFAULT_APP_SETTINGS } from "../../lib/settingsDefaults";
import type { AppSettings, RemoteProfile } from "../../types";
import { AgentConfiguration, EnginePanel } from "./EnginePanel";

const apiMocks = vi.hoisted(() => ({
  agentApprovalRules: vi.fn(),
}));

vi.mock("../../lib/api", () => ({
  api: {
    agentApprovalRules: (...args: unknown[]) =>
      apiMocks.agentApprovalRules(...args),
  },
}));

vi.mock("@tauri-apps/plugin-dialog", () => ({
  ask: vi.fn(),
}));

vi.mock("@tauri-apps/api/core", () => ({
  invoke: vi.fn().mockRejectedValue(new Error("no tauri ipc in tests")),
}));

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT =
  true;

let root: Root | null = null;
let container: HTMLDivElement;

beforeEach(() => {
  apiMocks.agentApprovalRules.mockReset();
  apiMocks.agentApprovalRules.mockResolvedValue([]);
  container = document.createElement("div");
  document.body.appendChild(container);
});

afterEach(async () => {
  if (root) {
    await act(async () => {
      root?.unmount();
    });
    root = null;
  }
  container.remove();
});

async function renderConfiguration(
  settings: AppSettings | null,
  onApplyEngineSettings = vi.fn().mockResolvedValue(undefined),
) {
  root = createRoot(container);
  await act(async () => {
    root?.render(
      <AgentConfiguration
        preferences={{ ...DEFAULT_AGENT_PREFERENCES }}
        onUpdate={vi.fn()}
        settings={settings}
        onApplyEngineSettings={onApplyEngineSettings}
        onPickWorkspace={async () => undefined}
        onClearWorkspace={() => undefined}
        workspaceLocked={false}
        workspaceRoot=""
        approvalRulesVersion={0}
      />,
    );
  });
  return onApplyEngineSettings;
}

function guardInput(label: string): HTMLInputElement {
  const input = container.querySelector<HTMLInputElement>(
    `input[aria-label="${label}"]`,
  );
  if (!input) throw new Error(`missing input ${label}`);
  return input;
}

function guardToggle(label: string): HTMLButtonElement {
  const button = Array.from(
    container.querySelectorAll<HTMLButtonElement>('button[role="switch"]'),
  ).find((candidate) => candidate.textContent?.includes(label));
  if (!button) throw new Error(`missing toggle ${label}`);
  return button;
}

async function setInputValue(input: HTMLInputElement, value: string) {
  await act(async () => {
    const setter = Object.getOwnPropertyDescriptor(
      HTMLInputElement.prototype,
      "value",
    )?.set;
    setter?.call(input, value);
    input.dispatchEvent(new Event("input", { bubbles: true }));
  });
}

describe("AgentConfiguration guardrail controls", () => {
  it("shows the guardrail values stored in AppSettings", async () => {
    await renderConfiguration({
      ...DEFAULT_APP_SETTINGS,
      max_new_files_per_run: 7,
      max_mutations_per_run: 9,
      shell_new_file_spike_limit: 11,
      strict_read_before_edit: false,
      post_edit_syntax_check: true,
    });

    expect(guardInput("Max new files per run").value).toBe("7");
    expect(guardInput("Max file mutations per run").value).toBe("9");
    expect(guardInput("Shell file-spike limit").value).toBe("11");
    expect(
      guardToggle("Require read before edit").getAttribute("aria-checked"),
    ).toBe("false");
    expect(
      guardToggle("Tree-sitter syntax warnings").getAttribute("aria-checked"),
    ).toBe("true");
    expect(container.textContent).toContain("0 disables a numeric cap");
    expect(container.textContent).toContain("Values are saved in local settings");
  });

  it("sends clamped numeric patches and boolean toggles to AppSettings", async () => {
    const onApply = await renderConfiguration({ ...DEFAULT_APP_SETTINGS });

    await setInputValue(guardInput("Max new files per run"), "999");
    expect(onApply).toHaveBeenLastCalledWith({ max_new_files_per_run: 500 });

    await setInputValue(guardInput("Max file mutations per run"), "42");
    expect(onApply).toHaveBeenLastCalledWith({ max_mutations_per_run: 42 });

    await setInputValue(guardInput("Shell file-spike limit"), "0");
    expect(onApply).toHaveBeenLastCalledWith({
      shell_new_file_spike_limit: 0,
    });

    await act(async () => {
      guardToggle("Require read before edit").click();
    });
    expect(onApply).toHaveBeenLastCalledWith({
      strict_read_before_edit: false,
    });

    await act(async () => {
      guardToggle("Tree-sitter syntax warnings").click();
    });
    expect(onApply).toHaveBeenLastCalledWith({
      post_edit_syntax_check: false,
    });
  });

  it("disables the guardrail controls until settings load", async () => {
    const onApply = await renderConfiguration(null);

    expect(guardInput("Max new files per run").disabled).toBe(true);
    expect(guardInput("Max file mutations per run").disabled).toBe(true);
    expect(guardInput("Shell file-spike limit").disabled).toBe(true);
    expect(guardToggle("Require read before edit").disabled).toBe(true);
    expect(guardToggle("Tree-sitter syntax warnings").disabled).toBe(true);

    await act(async () => {
      guardToggle("Require read before edit").click();
    });
    expect(onApply).not.toHaveBeenCalled();
  });
});

function enginePanelProps(
  settings: AppSettings,
  activeEngine: "janas" | "llama" | "remote",
) {
  const noop = vi.fn(async () => undefined);
  return {
    collapsed: false,
    onToggle: vi.fn(),
    preferences: { ...DEFAULT_ENGINE_PREFERENCES },
    globalPreferences: { ...DEFAULT_ENGINE_PREFERENCES },
    onUpdate: vi.fn(),
    settings,
    activeEngine,
    activeInfo: null,
    engineTelemetry: null,
    engineRunning: false,
    engineBusy: false,
    engineStatus: "disconnected" as const,
    janasCalibrationReady: false,
    janasCalibrationSupported: false,
    adapterWarning: null,
    onDismissAdapterWarning: vi.fn(),
    onOpenEngineSetup: vi.fn(),
    onOpenModelLibrary: vi.fn(),
    onSwitchEngine: noop,
    onStopEngine: noop,
    onApplyEngineSettings: noop,
    onAdoptSettings: vi.fn(),
    samplingOverrides: null,
    onSamplingOverridesChange: vi.fn(),
    onPromoteGlobalSampling: vi.fn(),
    onRefreshSettings: noop,
    onRestartEngine: noop,
    onReset: noop,
    agentPreferences: { ...DEFAULT_AGENT_PREFERENCES },
    onAgentUpdate: vi.fn(),
    onPickWorkspace: noop,
    onClearWorkspace: vi.fn(),
    workspaceLocked: false,
    systemPrompt: "",
    onSystemPromptChange: vi.fn(),
    explicitArtifactTags: false,
    onExplicitArtifactTagsChange: vi.fn(),
    usingDefaultPrompt: true,
    onUseDefaultPrompt: vi.fn(),
    onMakeDefaultPrompt: vi.fn(),
    personas: [],
    onAddPersona: vi.fn(() => null),
    onUpdatePersona: vi.fn(() => null),
    onDeletePersona: vi.fn(),
    workspaceRoot: "",
    approvalRulesVersion: 0,
    usage: null,
    elapsedMs: null,
    firstTokenMs: null,
    liveBytes: 0,
    streaming: false,
    startedAtMs: null,
  };
}

const remoteProfile: RemoteProfile = {
  id: "remote-test",
  name: "Home LAN",
  base_url: "http://192.168.1.50:8080",
  api_key: null,
  default_model: "llama-3",
  context_window_override: null,
  tls_insecure_skip_verify: false,
  custom_headers: null,
};

async function renderEnginePanel(
  settings: AppSettings,
  activeEngine: "janas" | "llama" | "remote",
) {
  root = createRoot(container);
  await act(async () => {
    root?.render(<EnginePanel {...enginePanelProps(settings, activeEngine)} />);
  });
  await act(async () => {
    await Promise.resolve();
    await Promise.resolve();
  });
}

describe("EnginePanel Link mode mounts only Link controls", () => {
  it("mounts the Link connection card and unmounts local-only sections", async () => {
    await renderEnginePanel(
      {
        ...DEFAULT_APP_SETTINGS,
        remote_profiles: [remoteProfile],
        active_remote_profile_id: remoteProfile.id,
      },
      "remote",
    );

    expect(
      container.querySelector('[data-testid="link-connection-card"]'),
    ).not.toBeNull();
    expect(container.textContent).toContain("Remote Link");
    expect(container.textContent).toContain("Test & Fetch Models");
    // Local-only controls are unmounted instead of hidden.
    expect(container.textContent).not.toContain("Model profile");
    expect(container.textContent).not.toContain("Active model");
    expect(container.textContent).not.toContain("Apply runtime");
    expect(container.textContent).not.toContain("GPU offload");
    expect(container.textContent).not.toContain("Machine calibration");
    expect(container.textContent).not.toContain("llama.cpp binary");
    // The engine switch still offers all three engines.
    const engineButtons = Array.from(container.querySelectorAll("button")).filter(
      (button) =>
        ["Janas", "Llama", "Link"].includes(
          button.querySelector("span")?.textContent?.trim() ?? "",
        ),
    );
    expect(engineButtons.length).toBeGreaterThanOrEqual(3);
    // Sampling stays available in Link mode.
    expect(container.textContent).toContain("Sampling");
  });

  it("mounts local controls and unmounts the Link card for a local engine", async () => {
    await renderEnginePanel(
      {
        ...DEFAULT_APP_SETTINGS,
        remote_profiles: [remoteProfile],
        active_remote_profile_id: remoteProfile.id,
      },
      "llama",
    );

    expect(
      container.querySelector('[data-testid="link-connection-card"]'),
    ).toBeNull();
    expect(container.textContent).not.toContain("Test & Fetch Models");
    expect(container.textContent).toContain("Model profile");
    expect(container.textContent).toContain("Active model");
    expect(container.textContent).toContain("Apply runtime");
  });
});
