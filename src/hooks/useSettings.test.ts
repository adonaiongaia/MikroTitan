import { beforeEach, describe, expect, it, vi } from "vitest";

import { DEFAULT_APP_SETTINGS } from "../lib/settingsDefaults";
import type { AppSettings } from "../types";

const { getSettings, saveSettings } = vi.hoisted(() => ({
  getSettings: vi.fn(),
  saveSettings: vi.fn(),
}));

vi.mock("../lib/api", () => ({
  api: {
    getSettings: () => getSettings(),
    saveSettings: (next: AppSettings) => saveSettings(next),
  },
}));

const { persistSettings } = await import("./useSettings");

describe("persistSettings", () => {
  beforeEach(() => {
    getSettings.mockReset();
    saveSettings.mockReset();
  });

  it("serializes writes and merges each patch onto the newest settings", async () => {
    const base: AppSettings = {
      ...DEFAULT_APP_SETTINGS,
      voice_input_enabled: false,
      gateway_enabled: false,
      agent_sandbox_mode: "strict",
    };
    getSettings.mockResolvedValue(base);
    saveSettings.mockImplementation(async (next: AppSettings) => next);

    // Both clicks happen before either write resolves, the exact race that
    // used to let the second snapshot revert the first toggle.
    const [voice, gateway] = await Promise.all([
      persistSettings({ voice_input_enabled: true }),
      persistSettings({ gateway_enabled: true }),
    ]);

    expect(saveSettings).toHaveBeenCalledTimes(2);
    const second: AppSettings = saveSettings.mock.calls[1][0];
    expect(second.voice_input_enabled).toBe(true);
    expect(second.gateway_enabled).toBe(true);
    // Fields neither patch names are carried over untouched.
    expect(second.agent_sandbox_mode).toBe("strict");
    expect(voice.voice_input_enabled).toBe(true);
    expect(gateway.gateway_enabled).toBe(true);
  });

  it("keeps the queue usable after a failed write", async () => {
    getSettings.mockResolvedValue({ ...DEFAULT_APP_SETTINGS });
    saveSettings
      .mockRejectedValueOnce(new Error("disk full"))
      .mockImplementationOnce(async (next: AppSettings) => next);

    await expect(persistSettings({ voice_auto_send: true })).rejects.toThrow(
      "disk full",
    );

    const saved = await persistSettings({ voice_strip_non_speech: false });
    expect(saved.voice_strip_non_speech).toBe(false);
    expect(saved.voice_auto_send).toBe(false);
  });
});
