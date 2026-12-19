import type { JanasCalibrationState } from "../types";

/** Whole-number progress for the calibration bar, clamped to 0–100. */
export function calibrationPercent(
  state: JanasCalibrationState | null | undefined,
): number {
  const fraction = state?.fraction ?? 0;
  if (!Number.isFinite(fraction)) return 0;
  return Math.round(Math.max(0, Math.min(1, fraction)) * 100);
}

/** Short label for the calibration card's status pill. */
export function calibrationStatusLabel(
  state: JanasCalibrationState | null | undefined,
): string {
  if (!state) return "Checking…";
  if (state.running) return "Calibrating";
  if (state.tuned >= 2) return "Tuned for this machine";
  if (state.tuned >= 1) return "Partly calibrated";
  return "Not calibrated";
}

/** Human name for the kind of pass the server is measuring. */
export function calibrationPassLabel(kind: string | null | undefined): string {
  const normalized = (kind ?? "").trim().toLowerCase();
  switch (normalized) {
    case "replies":
      return "reply tokens";
    case "drafts":
      return "draft checks";
    case "prompts":
      return "prompts";
    case "short turns":
      return "short turns";
    case "":
      return "preparing";
    default:
      return kind?.trim() || "preparing";
  }
}

/** Compact elapsed time such as `45s`, `3m 12s` or `1h 4m`. */
export function formatCalibrationDuration(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds <= 0) return "0s";
  const whole = Math.floor(seconds);
  const hours = Math.floor(whole / 3600);
  const minutes = Math.floor((whole % 3600) / 60);
  const rest = whole % 60;
  if (hours > 0) return `${hours}h ${minutes}m`;
  if (minutes > 0) return `${minutes}m ${rest}s`;
  return `${rest}s`;
}

export interface CalibrationPrimaryAction {
  /** True forgets the saved choices first (`/retune`). */
  retune: boolean;
  label: string;
}

/**
 * The next action for an idle model, or null while calibration is running.
 * A partly tuned model continues from its saved passes instead of retuning.
 */
export function calibrationPrimaryAction(
  state: JanasCalibrationState | null | undefined,
): CalibrationPrimaryAction | null {
  if (!state || state.running) return null;
  if (state.tuned >= 2) {
    return { retune: true, label: "Retune for this machine" };
  }
  if (state.tuned === 1) {
    return { retune: false, label: "Continue calibration" };
  }
  return { retune: false, label: "Calibrate for this machine" };
}
