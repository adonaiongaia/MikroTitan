import { describe, expect, it } from "vitest";

import type { AppUpdateCleanupPreview } from "../types";
import { cleanupConfirmation } from "./updateCleanup";

function preview(
  overrides: Partial<AppUpdateCleanupPreview> = {},
): AppUpdateCleanupPreview {
  return {
    kept: [],
    other_backup_count: 0,
    parked_count: 0,
    invalid_count: 0,
    ...overrides,
  };
}

describe("cleanupConfirmation", () => {
  it("says no .bak will remain when only parked builds are present", () => {
    const message = cleanupConfirmation(preview({ parked_count: 2 }));

    expect(message).toContain("No .bak recovery point will remain.");
    expect(message).toContain("2 parked builds will be removed.");
    expect(message).not.toContain("other valid .bak");
  });

  it("says no .bak will remain when the list is otherwise empty", () => {
    const message = cleanupConfirmation(preview());

    expect(message).toContain("No .bak recovery point will remain.");
    expect(message).toContain("No valid parked builds are present.");
    expect(message).not.toContain("invalid regular managed");
  });

  it("says no .bak will remain when only invalid regular files are present", () => {
    const message = cleanupConfirmation(preview({ invalid_count: 1 }));

    expect(message).toContain("No .bak recovery point will remain.");
    expect(message).toContain("No valid parked builds are present.");
    expect(message).toContain(
      "1 invalid regular managed file will also be removed.",
    );
  });

  it("names the kept point and every other removal", () => {
    const message = cleanupConfirmation(
      preview({
        kept: [".MikroTitan_0.2.2_amd64.AppImage.bak"],
        other_backup_count: 1,
        parked_count: 1,
        invalid_count: 1,
      }),
    );

    expect(message).toContain(
      ".MikroTitan_0.2.2_amd64.AppImage.bak will be kept as the recovery point.",
    );
    expect(message).toContain(
      "1 other valid .bak recovery point will also be removed.",
    );
    expect(message).toContain("1 parked build will be removed.");
    expect(message).toContain(
      "1 invalid regular managed file will also be removed.",
    );
  });

  it("names both kept recovery points", () => {
    const message = cleanupConfirmation(
      preview({
        kept: [
          ".MikroTitan_0.2.2_amd64.AppImage.bak",
          ".MikroTitan_0.2.1_amd64.AppImage.bak",
        ],
        other_backup_count: 1,
      }),
    );

    expect(message).toContain(
      ".MikroTitan_0.2.2_amd64.AppImage.bak and .MikroTitan_0.2.1_amd64.AppImage.bak will be kept as recovery points.",
    );
    expect(message).toContain(
      "1 other valid .bak recovery point will also be removed.",
    );
  });

  it("pluralizes multiple other backups and invalid files", () => {
    const message = cleanupConfirmation(
      preview({
        kept: [".MikroTitan_0.2.2_amd64.AppImage.bak"],
        other_backup_count: 2,
        invalid_count: 2,
      }),
    );

    expect(message).toContain(
      "2 other valid .bak recovery points will also be removed.",
    );
    expect(message).toContain(
      "2 invalid regular managed files will also be removed.",
    );
  });

  it("keeps a same-version or newer point when the backend names it", () => {
    const message = cleanupConfirmation(
      preview({ kept: [".MikroTitan_0.2.3_amd64.AppImage.bak"] }),
    );

    expect(message).toContain(
      ".MikroTitan_0.2.3_amd64.AppImage.bak will be kept as the recovery point.",
    );
    expect(message).not.toContain("No .bak recovery point will remain.");
  });
});
