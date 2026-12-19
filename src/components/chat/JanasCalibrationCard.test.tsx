// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { JanasCalibrationState } from "../../types";
import { JanasCalibrationCard } from "./JanasCalibrationCard";

const apiMocks = vi.hoisted(() => ({
  getJanasCalibration: vi.fn(),
  startJanasCalibration: vi.fn(),
  stopJanasCalibration: vi.fn(),
  acceptJanasCalibrationHardware: vi.fn(),
}));

vi.mock("../../lib/api", () => ({
  api: {
    getJanasCalibration: () => apiMocks.getJanasCalibration(),
    startJanasCalibration: (retune: boolean) =>
      apiMocks.startJanasCalibration(retune),
    stopJanasCalibration: () => apiMocks.stopJanasCalibration(),
    acceptJanasCalibrationHardware: () =>
      apiMocks.acceptJanasCalibrationHardware(),
  },
}));

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT =
  true;

type CardProps = {
  ready: boolean;
  supported: boolean;
  streaming: boolean;
  manualPlacement: boolean;
};

const defaultProps: CardProps = {
  ready: true,
  supported: true,
  streaming: false,
  manualPlacement: false,
};

function calibrationState(
  overrides: Partial<JanasCalibrationState> = {},
): JanasCalibrationState {
  return {
    tuned: 0,
    running: false,
    fraction: 0,
    seconds: 0,
    kind: null,
    devices: "CPU",
    threads: 8,
    loading: false,
    long: false,
    hardware: "same",
    changes: "",
    eco_cost: { prompt: -1, reply: -1 },
    error: "",
    ...overrides,
  };
}

let root: Root | null = null;
let container: HTMLDivElement;

async function flush(): Promise<void> {
  await act(async () => {
    await Promise.resolve();
    await Promise.resolve();
  });
}

async function mount(
  overrides: Partial<CardProps> = {},
): Promise<{ rerender: (next: Partial<CardProps>) => Promise<void> }> {
  container = document.createElement("div");
  document.body.appendChild(container);
  root = createRoot(container);
  const props: CardProps = { ...defaultProps, ...overrides };
  await act(async () => {
    root?.render(<JanasCalibrationCard {...props} />);
  });
  await flush();
  return {
    async rerender(next) {
      Object.assign(props, next);
      await act(async () => {
        root?.render(<JanasCalibrationCard {...props} />);
      });
      await flush();
    },
  };
}

function text(): string {
  return container.textContent ?? "";
}

function button(label: string): HTMLButtonElement {
  const match = Array.from(container.querySelectorAll("button")).find((node) =>
    (node.textContent ?? "").includes(label),
  );
  if (!match) throw new Error(`No button with label "${label}"`);
  return match as HTMLButtonElement;
}

function hasButton(label: string): boolean {
  return Array.from(container.querySelectorAll("button")).some((node) =>
    (node.textContent ?? "").includes(label),
  );
}

async function click(target: HTMLButtonElement): Promise<void> {
  await act(async () => {
    target.dispatchEvent(new MouseEvent("click", { bubbles: true }));
  });
  await flush();
}

async function advance(ms: number): Promise<void> {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms);
  });
  await flush();
}

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
  apiMocks.getJanasCalibration.mockReset();
  apiMocks.startJanasCalibration.mockReset();
  apiMocks.stopJanasCalibration.mockReset();
  apiMocks.acceptJanasCalibrationHardware.mockReset();
});

afterEach(async () => {
  if (root) {
    await act(async () => {
      root?.unmount();
    });
    root = null;
  }
  container?.remove();
  vi.useRealTimers();
});

describe("JanasCalibrationCard", () => {
  it("does not start calibration automatically and polls status only", async () => {
    apiMocks.getJanasCalibration.mockResolvedValue(calibrationState());

    const card = await mount({ ready: false, supported: false });
    expect(apiMocks.getJanasCalibration).not.toHaveBeenCalled();
    expect(text()).toContain("Calibration never starts on its own");

    await card.rerender({ ready: true, supported: false });
    expect(apiMocks.getJanasCalibration).not.toHaveBeenCalled();
    expect(text()).toContain("does not advertise calibration");

    await card.rerender({ ready: true, supported: true });
    expect(apiMocks.getJanasCalibration).toHaveBeenCalledTimes(1);
    expect(text()).toContain("Machine calibration");
    expect(text()).toContain("Not calibrated");
    expect(text()).toContain("Calibrate for this machine");

    await advance(4_000);
    expect(apiMocks.getJanasCalibration).toHaveBeenCalledTimes(2);
    expect(apiMocks.startJanasCalibration).not.toHaveBeenCalled();
    expect(apiMocks.stopJanasCalibration).not.toHaveBeenCalled();
    expect(apiMocks.acceptJanasCalibrationHardware).not.toHaveBeenCalled();
  });

  it("polls through loading, running and finished states", async () => {
    const loading = calibrationState({
      tuned: 1,
      running: true,
      fraction: 0.1,
      seconds: 12,
      kind: null,
      loading: true,
    });
    const running = calibrationState({
      tuned: 1,
      running: true,
      fraction: 0.5,
      seconds: 65,
      kind: "replies",
      devices: "CPU + GPU",
      threads: 8,
      long: true,
    });
    const finished = calibrationState({
      tuned: 2,
      fraction: 1,
      seconds: 120,
      kind: "replies",
      devices: "CPU + GPU",
      threads: 8,
    });
    apiMocks.getJanasCalibration
      .mockResolvedValueOnce(loading)
      .mockResolvedValueOnce(running)
      .mockResolvedValueOnce(finished)
      .mockResolvedValue(finished);

    await mount();
    expect(apiMocks.getJanasCalibration).toHaveBeenCalledTimes(1);
    expect(text()).toContain("Calibrating");
    expect(text()).toContain("Loading the expert cache…");
    expect(hasButton("Stop calibration")).toBe(true);
    expect(hasButton("Calibrate for this machine")).toBe(false);

    await advance(1_000);
    expect(apiMocks.getJanasCalibration).toHaveBeenCalledTimes(2);
    expect(text()).toContain("Measuring reply tokens");
    expect(text()).toContain("50% · 1m 5s");
    expect(text()).toContain("CPU + GPU · 8 threads");
    expect(text()).toContain("This model can take tens of minutes.");
    const progress = container.querySelector('[role="progressbar"]');
    expect(progress?.getAttribute("aria-valuenow")).toBe("50");

    await advance(1_000);
    expect(apiMocks.getJanasCalibration).toHaveBeenCalledTimes(3);
    expect(text()).toContain("Tuned for this machine");
    expect(text()).toContain("Retune for this machine");
    expect(text()).toContain(
      "Calibration finished. Janas uses the new choices now and saved them for the next start.",
    );
    expect(hasButton("Stop calibration")).toBe(false);
    expect(container.querySelector('[role="progressbar"]')).toBeNull();
  });

  it("shows a polling error and retries on demand", async () => {
    const idle = calibrationState({ tuned: 1 });
    apiMocks.getJanasCalibration
      .mockRejectedValueOnce(new Error("server is not answering"))
      .mockResolvedValueOnce(idle);

    await mount();
    expect(text()).toContain("server is not answering");

    await click(button("Retry status"));
    expect(apiMocks.getJanasCalibration).toHaveBeenCalledTimes(2);
    expect(text()).toContain("Partly calibrated");
    expect(text()).toContain("Continue calibration");
    expect(text()).not.toContain("server is not answering");
  });

  it("locks starting calibration while a reply is streaming", async () => {
    apiMocks.getJanasCalibration.mockResolvedValue(calibrationState());
    apiMocks.startJanasCalibration.mockResolvedValue(
      calibrationState({ running: true, fraction: 0.05 }),
    );

    const card = await mount({ streaming: true });
    const calibrate = button("Calibrate for this machine");
    expect(calibrate.disabled).toBe(true);
    expect(calibrate.title).toContain("Wait for the current reply");
    expect(text()).toContain(
      "Wait for the current reply or agent run to finish before calibrating.",
    );
    expect(apiMocks.startJanasCalibration).not.toHaveBeenCalled();

    await card.rerender({ streaming: false });
    expect(button("Calibrate for this machine").disabled).toBe(false);
    await click(button("Calibrate for this machine"));
    expect(apiMocks.startJanasCalibration).toHaveBeenCalledTimes(1);
    expect(apiMocks.startJanasCalibration).toHaveBeenCalledWith(false);
  });

  it("stops a running calibration and keeps the measured passes", async () => {
    const running = calibrationState({
      tuned: 1,
      running: true,
      fraction: 0.4,
      seconds: 30,
      kind: "drafts",
    });
    const stopped = calibrationState({
      tuned: 1,
      fraction: 0.4,
      seconds: 30,
      kind: "drafts",
    });
    apiMocks.getJanasCalibration
      .mockResolvedValueOnce(running)
      .mockResolvedValue(stopped);
    apiMocks.stopJanasCalibration.mockResolvedValue(stopped);

    await mount();
    await click(button("Stop calibration"));

    expect(apiMocks.stopJanasCalibration).toHaveBeenCalledTimes(1);
    expect(apiMocks.startJanasCalibration).not.toHaveBeenCalled();
    expect(text()).toContain("Partly calibrated");
    expect(text()).toContain("Continue calibration");
    expect(text()).toContain("Calibration stopped. The passes already measured are kept; continue when you are ready.");
    expect(hasButton("Stop calibration")).toBe(false);
  });

  it("offers Retune on changed hardware and blocks it while streaming", async () => {
    const changed = calibrationState({
      tuned: 2,
      hardware: "changed",
      changes: "gpu: driver 1 -> 2\nthreads: 8 -> 12",
    });
    const retuning = calibrationState({
      tuned: 2,
      running: true,
      fraction: 0.02,
      hardware: "same",
    });
    apiMocks.getJanasCalibration
      .mockResolvedValueOnce(changed)
      .mockResolvedValue(retuning);
    apiMocks.startJanasCalibration.mockResolvedValue(retuning);

    const card = await mount({ streaming: true });
    expect(text()).toContain("Hardware changed since this model was tuned.");
    expect(text()).toContain("gpu: driver 1 -> 2");
    expect(text()).toContain("threads: 8 -> 12");
    expect(button("Retune").disabled).toBe(true);
    expect(button("Keep current tuning").disabled).toBe(false);

    await card.rerender({ streaming: false });
    expect(button("Retune").disabled).toBe(false);
    await click(button("Retune"));
    expect(apiMocks.startJanasCalibration).toHaveBeenCalledTimes(1);
    expect(apiMocks.startJanasCalibration).toHaveBeenCalledWith(true);
    expect(apiMocks.acceptJanasCalibrationHardware).not.toHaveBeenCalled();
    expect(text()).toContain("Calibrating");
  });

  it("keeps the current tuning on changed hardware and clears the banner", async () => {
    const changed = calibrationState({
      tuned: 2,
      hardware: "changed",
      changes: "gpu: driver 1 -> 2",
    });
    const accepted = calibrationState({
      tuned: 2,
      hardware: "same",
      changes: "",
    });
    apiMocks.getJanasCalibration
      .mockResolvedValueOnce(changed)
      .mockResolvedValue(accepted);
    apiMocks.acceptJanasCalibrationHardware.mockResolvedValue(accepted);

    await mount();
    expect(text()).toContain("Hardware changed since this model was tuned.");
    await click(button("Keep current tuning"));

    expect(apiMocks.acceptJanasCalibrationHardware).toHaveBeenCalledTimes(1);
    expect(apiMocks.startJanasCalibration).not.toHaveBeenCalled();
    expect(apiMocks.stopJanasCalibration).not.toHaveBeenCalled();
    expect(text()).not.toContain("Hardware changed since this model was tuned.");
    expect(text()).toContain("Kept the current tuning choices for this hardware.");
    expect(text()).toContain("Retune for this machine");
  });
});
