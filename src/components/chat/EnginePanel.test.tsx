// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { DEFAULT_AGENT_PREFERENCES } from "../../hooks/useAgentPreferences";
import { DEFAULT_APP_SETTINGS } from "../../lib/settingsDefaults";
import type { AppSettings } from "../../types";
import { AgentConfiguration } from "./EnginePanel";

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
