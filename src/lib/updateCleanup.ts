import type { AppUpdateCleanupPreview } from "../types";

function plural(count: number, singular: string, pluralForm: string): string {
  return `${count} ${count === 1 ? singular : pluralForm}`;
}

/// The backend is authoritative for what cleanup will keep and remove. This
/// only turns that preview into the text the user confirms.
export function cleanupConfirmation(preview: AppUpdateCleanupPreview): string {
  const lines = ["Remove old recovery files?", ""];
  if (preview.kept.length === 0) {
    lines.push("No .bak recovery point will remain.");
  } else if (preview.kept.length === 1) {
    lines.push(`${preview.kept[0]} will be kept as the recovery point.`);
  } else {
    lines.push(
      `${preview.kept.join(" and ")} will be kept as recovery points.`,
    );
  }
  if (preview.other_backup_count > 0) {
    lines.push(
      `${plural(
        preview.other_backup_count,
        "other valid .bak recovery point",
        "other valid .bak recovery points",
      )} will also be removed.`,
    );
  }
  lines.push(
    preview.parked_count > 0
      ? `${plural(
          preview.parked_count,
          "parked build",
          "parked builds",
        )} will be removed.`
      : "No valid parked builds are present.",
  );
  if (preview.invalid_count > 0) {
    lines.push(
      `${plural(
        preview.invalid_count,
        "invalid regular managed file",
        "invalid regular managed files",
      )} will also be removed.`,
    );
  }
  return lines.join("\n");
}
