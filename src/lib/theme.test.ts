// @vitest-environment jsdom
import { beforeEach, describe, expect, it } from "vitest";

import { applyTheme, DEFAULT_THEME, readTheme, THEME_STORAGE_KEY } from "./theme";

const LEGACY_KEY = "janas.theme";

const memoryStorage = new Map<string, string>();
Object.defineProperty(window, "localStorage", {
  configurable: true,
  value: {
    getItem: (key: string) => memoryStorage.get(key) ?? null,
    setItem: (key: string, value: string) => {
      memoryStorage.set(key, String(value));
    },
    removeItem: (key: string) => {
      memoryStorage.delete(key);
    },
    clear: () => {
      memoryStorage.clear();
    },
  },
});

beforeEach(() => {
  memoryStorage.clear();
  delete document.documentElement.dataset.theme;
});

describe("theme storage migration", () => {
  it("moves a legacy janas.theme value to the mikrotitan key", () => {
    window.localStorage.setItem(LEGACY_KEY, "ember");

    expect(readTheme()).toBe("ember");
    expect(window.localStorage.getItem(THEME_STORAGE_KEY)).toBe("ember");
    expect(window.localStorage.getItem(LEGACY_KEY)).toBeNull();
  });

  it("prefers the new key over a leftover legacy value", () => {
    window.localStorage.setItem(THEME_STORAGE_KEY, "tide");
    window.localStorage.setItem(LEGACY_KEY, "ember");

    expect(readTheme()).toBe("tide");
    expect(window.localStorage.getItem(THEME_STORAGE_KEY)).toBe("tide");
  });

  it("falls back to the default for an invalid legacy value", () => {
    window.localStorage.setItem(LEGACY_KEY, "neon");

    expect(readTheme()).toBe(DEFAULT_THEME);
  });

  it("writes the new key when a theme is applied", () => {
    applyTheme("tide");

    expect(window.localStorage.getItem(THEME_STORAGE_KEY)).toBe("tide");
    expect(window.localStorage.getItem(LEGACY_KEY)).toBeNull();
    expect(document.documentElement.dataset.theme).toBe("tide");
  });
});
