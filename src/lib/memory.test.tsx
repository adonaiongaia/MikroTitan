// @vitest-environment jsdom
import { act, type ReactNode } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { useMemory } from "./memory";

const apiMocks = vi.hoisted(() => ({
  memoryList: vi.fn(),
  saveToMemoryBank: vi.fn(),
}));

vi.mock("./api", () => ({
  api: {
    memoryList: (...args: unknown[]) => apiMocks.memoryList(...args),
    saveToMemoryBank: (...args: unknown[]) =>
      apiMocks.saveToMemoryBank(...args),
  },
  Events: { memoryChanged: "memory://changed" },
}));

vi.mock("@tauri-apps/api/event", () => ({
  listen: vi.fn(() => Promise.resolve(vi.fn())),
}));

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT =
  true;

const STORAGE_KEY = "mikrotitan.memory.v1";
const LEGACY_KEY = "janas.memory.v1";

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

let root: Root | null = null;
let container: HTMLDivElement;

function Probe() {
  const state = useMemory();
  return <div>{`${state.loading}|${state.facts.length}`}</div>;
}

async function flush(): Promise<void> {
  for (let index = 0; index < 40; index += 1) {
    await act(async () => {
      await Promise.resolve();
    });
  }
}

async function mount(node: ReactNode): Promise<void> {
  container = document.createElement("div");
  document.body.appendChild(container);
  root = createRoot(container);
  await act(async () => {
    root?.render(node);
  });
  await flush();
}

beforeEach(() => {
  memoryStorage.clear();
  apiMocks.memoryList.mockReset();
  apiMocks.saveToMemoryBank.mockReset();
  apiMocks.memoryList.mockResolvedValue([]);
  apiMocks.saveToMemoryBank.mockImplementation(async (text: string) => ({
    id: `fact-${text}`,
    text,
    created_at: 1,
  }));
});

afterEach(async () => {
  if (root) {
    await act(async () => {
      root?.unmount();
    });
    root = null;
  }
  container?.remove();
});

describe("memory storage migration", () => {
  it("copies janas.memory.v1 to the new key, then moves the facts into the bank", async () => {
    const legacy = JSON.stringify(["keep this fact", { text: "also keep" }]);
    memoryStorage.set(LEGACY_KEY, legacy);
    const seenAtSave: Array<{
      current: string | null;
      legacy: string | null;
    }> = [];
    apiMocks.saveToMemoryBank.mockImplementation(async (text: string) => {
      seenAtSave.push({
        current: memoryStorage.get(STORAGE_KEY) ?? null,
        legacy: memoryStorage.get(LEGACY_KEY) ?? null,
      });
      return { id: `fact-${text}`, text, created_at: 1 };
    });

    await mount(<Probe />);

    expect(apiMocks.saveToMemoryBank).toHaveBeenCalledWith("keep this fact");
    expect(apiMocks.saveToMemoryBank).toHaveBeenCalledWith("also keep");
    // The data lives under the new key while the bank import runs.
    expect(seenAtSave).toEqual([
      { current: legacy, legacy: null },
      { current: legacy, legacy: null },
    ]);
    // Both keys are removed after a complete import.
    expect(memoryStorage.has(STORAGE_KEY)).toBe(false);
    expect(memoryStorage.has(LEGACY_KEY)).toBe(false);
  });

  it("migrates pending data from the new key", async () => {
    memoryStorage.set(STORAGE_KEY, JSON.stringify(["new key fact"]));

    await mount(<Probe />);

    expect(apiMocks.saveToMemoryBank).toHaveBeenCalledWith("new key fact");
    expect(memoryStorage.has(STORAGE_KEY)).toBe(false);
  });

  it("keeps the pending facts under the new key when the bank is unavailable", async () => {
    const legacy = JSON.stringify(["still pending"]);
    memoryStorage.set(LEGACY_KEY, legacy);
    apiMocks.saveToMemoryBank.mockRejectedValue(new Error("disk unavailable"));

    await mount(<Probe />);

    expect(memoryStorage.get(STORAGE_KEY)).toBe(legacy);
    expect(memoryStorage.has(LEGACY_KEY)).toBe(false);
  });

  it("removes malformed legacy data", async () => {
    memoryStorage.set(LEGACY_KEY, JSON.stringify({ not: "an array" }));

    await mount(<Probe />);

    expect(apiMocks.saveToMemoryBank).not.toHaveBeenCalled();
    expect(memoryStorage.has(STORAGE_KEY)).toBe(false);
    expect(memoryStorage.has(LEGACY_KEY)).toBe(false);
  });
});
