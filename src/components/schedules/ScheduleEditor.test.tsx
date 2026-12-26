// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { ScheduledTask } from "../../types";
import { ScheduleEditor } from "./ScheduleEditor";

const apiMocks = vi.hoisted(() => ({
  scanLocalModels: vi.fn(),
  libraryModels: vi.fn(),
  scheduleSave: vi.fn(),
}));

vi.mock("../../hooks/useSettings", () => ({
  useSettings: () => ({ settings: null }),
}));

vi.mock("../../hooks/usePersistentState", () => ({
  usePersistentState: () => [[], vi.fn()],
}));

vi.mock("../../lib/api", () => ({
  api: {
    scanLocalModels: (...args: unknown[]) => apiMocks.scanLocalModels(...args),
    libraryModels: (...args: unknown[]) => apiMocks.libraryModels(...args),
    scheduleSave: (...args: unknown[]) => apiMocks.scheduleSave(...args),
  },
}));

vi.mock("@tauri-apps/plugin-dialog", () => ({
  open: vi.fn(),
}));

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT =
  true;

let root: Root | null = null;
let container: HTMLDivElement;

function existingTask(overrides: Partial<ScheduledTask> = {}): ScheduledTask {
  return {
    id: "task-1",
    name: "Morning digest",
    enabled: true,
    scheduleType: "interval",
    intervalMinutes: 30,
    dailyTime: "08:00",
    daysOfWeek: [],
    onceAt: null,
    runIfMissed: false,
    startingPrompt: "Summarise the repository.",
    engineConfig: {
      engine: "janas",
      modelPath: "",
      temperature: 0.7,
      topP: 0.95,
      topK: 40,
    },
    workspaceId: "",
    mcpToolScopes: [],
    unloadAfterRun: true,
    maxAgentSteps: 10,
    executionTimeoutSeconds: 300,
    maxNewFilesPerRun: null,
    shellNewFileSpikeLimit: null,
    lastRunAt: null,
    lastStatus: null,
    ...overrides,
  };
}

async function flush() {
  await act(async () => {
    await Promise.resolve();
    await Promise.resolve();
  });
}

beforeEach(() => {
  apiMocks.scanLocalModels.mockReset();
  apiMocks.libraryModels.mockReset();
  apiMocks.scheduleSave.mockReset();
  apiMocks.scanLocalModels.mockResolvedValue([]);
  apiMocks.libraryModels.mockResolvedValue([]);
  apiMocks.scheduleSave.mockImplementation(async (task: ScheduledTask) => task);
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

async function renderEditor(task: ScheduledTask | null) {
  const onSaved = vi.fn();
  root = createRoot(container);
  await act(async () => {
    root?.render(
      <ScheduleEditor
        task={task}
        onClose={vi.fn()}
        onSaved={onSaved}
      />,
    );
  });
  await flush();
  return { onSaved };
}

function guardInput(label: string): HTMLInputElement {
  const input = container.querySelector<HTMLInputElement>(
    `input[aria-label="${label}"]`,
  );
  if (!input) throw new Error(`missing input ${label}`);
  return input;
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

async function save() {
  const button = Array.from(container.querySelectorAll("button")).find(
    (candidate) => candidate.textContent?.includes("Save changes"),
  );
  if (!button) throw new Error("missing Save changes button");
  await act(async () => {
    button.click();
    await Promise.resolve();
    await Promise.resolve();
  });
  await flush();
}

describe("ScheduleEditor guardrail overrides", () => {
  it("shows blank overrides for a new task with 5 and 10 hints", async () => {
    await renderEditor(null);

    const maxFiles = guardInput("Max new files per run");
    const shellSpike = guardInput("Shell file-spike limit");
    expect(maxFiles.value).toBe("");
    expect(maxFiles.placeholder).toBe("5");
    expect(shellSpike.value).toBe("");
    expect(shellSpike.placeholder).toBe("10");
    expect(container.textContent).toContain(
      "Default 5 for scheduled runs. Blank uses 5; 0 disables the cap.",
    );
    expect(container.textContent).toContain(
      "Default 10 for scheduled runs. Blank uses 10; 0 disables the watchdog.",
    );
  });

  it("loads saved overrides and submits edited values to scheduleSave", async () => {
    const { onSaved } = await renderEditor(
      existingTask({
        maxNewFilesPerRun: 7,
        shellNewFileSpikeLimit: 12,
      }),
    );

    const maxFiles = guardInput("Max new files per run");
    const shellSpike = guardInput("Shell file-spike limit");
    expect(maxFiles.value).toBe("7");
    expect(shellSpike.value).toBe("12");

    await setInputValue(maxFiles, "8");
    await setInputValue(shellSpike, "15");
    await save();

    expect(apiMocks.scheduleSave).toHaveBeenCalledTimes(1);
    expect(apiMocks.scheduleSave).toHaveBeenCalledWith(
      expect.objectContaining({
        name: "Morning digest",
        maxNewFilesPerRun: 8,
        shellNewFileSpikeLimit: 15,
      }),
    );
    expect(onSaved).toHaveBeenCalledTimes(1);
  });

  it("clamps overrides to 0-500 and keeps zero as an explicit disable", async () => {
    await renderEditor(existingTask());

    const maxFiles = guardInput("Max new files per run");
    const shellSpike = guardInput("Shell file-spike limit");
    await setInputValue(maxFiles, "999");
    await setInputValue(shellSpike, "0");
    expect(maxFiles.value).toBe("500");
    expect(shellSpike.value).toBe("0");

    await save();
    expect(apiMocks.scheduleSave).toHaveBeenCalledWith(
      expect.objectContaining({
        maxNewFilesPerRun: 500,
        shellNewFileSpikeLimit: 0,
      }),
    );
  });

  it("clears overrides back to null so the scheduled defaults apply", async () => {
    await renderEditor(
      existingTask({
        maxNewFilesPerRun: 7,
        shellNewFileSpikeLimit: 12,
      }),
    );

    await setInputValue(guardInput("Max new files per run"), "");
    await setInputValue(guardInput("Shell file-spike limit"), "");
    await save();

    expect(apiMocks.scheduleSave).toHaveBeenCalledWith(
      expect.objectContaining({
        maxNewFilesPerRun: null,
        shellNewFileSpikeLimit: null,
      }),
    );
  });
});
