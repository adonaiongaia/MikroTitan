import type { ScheduleLastStatus, ScheduledTask } from "../types";

/** Weekday options in the order the schedule editor shows them. */
export const WEEKDAYS: Array<{ value: number; label: string }> = [
  { value: 1, label: "Mon" },
  { value: 2, label: "Tue" },
  { value: 3, label: "Wed" },
  { value: 4, label: "Thu" },
  { value: 5, label: "Fri" },
  { value: 6, label: "Sat" },
  { value: 0, label: "Sun" },
];

export function formatInterval(minutes: number): string {
  const safe = Math.max(1, Math.round(minutes));
  if (safe % 1440 === 0) {
    const days = safe / 1440;
    return `${days} day${days === 1 ? "" : "s"}`;
  }
  if (safe % 60 === 0) {
    const hours = safe / 60;
    return `${hours} hour${hours === 1 ? "" : "s"}`;
  }
  return `${safe} minute${safe === 1 ? "" : "s"}`;
}

export function formatScheduleDateTime(ms: number): string {
  if (!Number.isFinite(ms)) return "";
  return new Date(ms).toLocaleString([], {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function weekdayLabel(days: number[]): string {
  if (!days.length || days.length >= 7) return "Every day";
  const ordered = WEEKDAYS.filter((day) => days.includes(day.value)).map(
    (day) => day.label,
  );
  return ordered.length ? ordered.join(", ") : "Every day";
}

export function describeSchedule(task: ScheduledTask): string {
  if (task.scheduleType === "interval") {
    return `Every ${formatInterval(task.intervalMinutes)}`;
  }
  if (task.scheduleType === "daily") {
    return `${weekdayLabel(task.daysOfWeek)} at ${task.dailyTime}`;
  }
  return task.onceAt
    ? `Once on ${formatScheduleDateTime(task.onceAt)}`
    : "One time";
}

/** Human countdown for the Next Run field. */
export function formatCountdown(
  nextRunAt: number | null | undefined,
  enabled: boolean,
  now: number,
): string {
  if (!enabled) return "Paused";
  if (nextRunAt == null) return "Completed";
  const diff = nextRunAt - now;
  if (diff <= 0) return "Due now";
  const totalSeconds = Math.ceil(diff / 1000);
  const days = Math.floor(totalSeconds / 86_400);
  const hours = Math.floor((totalSeconds % 86_400) / 3_600);
  const minutes = Math.floor((totalSeconds % 3_600) / 60);
  const seconds = totalSeconds % 60;
  if (days > 0) return `in ${days}d ${hours}h`;
  if (hours > 0) return `in ${hours}h ${minutes}m`;
  if (minutes > 0) return `in ${minutes}m ${seconds}s`;
  return `in ${seconds}s`;
}

export function formatLastRun(ms: number | null | undefined): string {
  if (!ms) return "Never";
  return formatScheduleDateTime(ms);
}

export const LAST_STATUS_META: Record<
  Exclude<ScheduleLastStatus, null>,
  { label: string; className: string }
> = {
  success: {
    label: "Success",
    className: "border-emerald-400/20 bg-emerald-400/10 text-emerald-300",
  },
  error: {
    label: "Error",
    className: "border-rose-400/20 bg-rose-500/10 text-rose-300",
  },
  skipped: {
    label: "Skipped",
    className: "border-amber-400/20 bg-amber-400/10 text-amber-300",
  },
};

/** `datetime-local` value for an epoch timestamp, in local time. */
export function toLocalInputValue(ms: number | null | undefined): string {
  if (!ms || !Number.isFinite(ms)) return "";
  const date = new Date(ms);
  const pad = (value: number) => String(value).padStart(2, "0");
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(
    date.getDate(),
  )}T${pad(date.getHours())}:${pad(date.getMinutes())}`;
}

export function fromLocalInputValue(value: string): number | null {
  if (!value.trim()) return null;
  const parsed = new Date(value);
  const time = parsed.getTime();
  return Number.isFinite(time) ? time : null;
}
