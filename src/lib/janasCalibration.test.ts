import { describe, expect, it } from "vitest";

import {
  calibrationPassLabel,
  calibrationPercent,
  calibrationPrimaryAction,
  calibrationStatusLabel,
  formatCalibrationDuration,
} from "./janasCalibration";
import type { JanasCalibrationState } from "../types";

function state(
  changes: Partial<JanasCalibrationState> = {},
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
    ...changes,
  };
}

describe("Janas calibration helpers", () => {
  it("labels each tuning state and running calibration", () => {
    expect(calibrationStatusLabel(null)).toBe("Checking…");
    expect(calibrationStatusLabel(state({ tuned: 0 }))).toBe("Not calibrated");
    expect(calibrationStatusLabel(state({ tuned: 1 }))).toBe(
      "Partly calibrated",
    );
    expect(calibrationStatusLabel(state({ tuned: 2 }))).toBe(
      "Tuned for this machine",
    );
    expect(
      calibrationStatusLabel(state({ tuned: 1, running: true })),
    ).toBe("Calibrating");
  });

  it("chooses calibrate, continue or retune from the saved progress", () => {
    expect(calibrationPrimaryAction(null)).toBeNull();
    expect(calibrationPrimaryAction(state({ running: true }))).toBeNull();
    expect(calibrationPrimaryAction(state({ tuned: 0 }))).toEqual({
      retune: false,
      label: "Calibrate for this machine",
    });
    expect(calibrationPrimaryAction(state({ tuned: 1 }))).toEqual({
      retune: false,
      label: "Continue calibration",
    });
    expect(calibrationPrimaryAction(state({ tuned: 2 }))).toEqual({
      retune: true,
      label: "Retune for this machine",
    });
  });

  it("formats progress, pass names and elapsed time", () => {
    expect(calibrationPercent(null)).toBe(0);
    expect(calibrationPercent(state({ fraction: 0.426 }))).toBe(43);
    expect(calibrationPercent(state({ fraction: 2 }))).toBe(100);
    expect(calibrationPercent(state({ fraction: Number.NaN }))).toBe(0);
    expect(calibrationPassLabel("replies")).toBe("reply tokens");
    expect(calibrationPassLabel("drafts")).toBe("draft checks");
    expect(calibrationPassLabel("prompts")).toBe("prompts");
    expect(calibrationPassLabel("short turns")).toBe("short turns");
    expect(calibrationPassLabel(null)).toBe("preparing");
    expect(calibrationPassLabel("vision")).toBe("vision");
    expect(formatCalibrationDuration(-4)).toBe("0s");
    expect(formatCalibrationDuration(45)).toBe("45s");
    expect(formatCalibrationDuration(192)).toBe("3m 12s");
    expect(formatCalibrationDuration(3_900)).toBe("1h 5m");
  });
});
