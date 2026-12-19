// @vitest-environment jsdom
import { act, type ReactNode } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { SymbolIndexProgress, SymbolIndexStats } from "../types";
import { useWorkspaceSymbols } from "./useWorkspaceSymbols";

const apiMocks = vi.hoisted(() => ({
  symbolsIndexWorkspace: vi.fn(),
  symbolsUnwatchWorkspace: vi.fn(),
}));

const eventState = vi.hoisted(() => ({
  handlers: new Map<string, Array<(event: { payload: unknown }) => void>>(),
  unlisteners: [] as Array<ReturnType<typeof vi.fn>>,
}));

vi.mock("../lib/api", () => ({
  api: {
    symbolsIndexWorkspace: (...args: unknown[]) =>
      apiMocks.symbolsIndexWorkspace(...args),
    symbolsUnwatchWorkspace: (...args: unknown[]) =>
      apiMocks.symbolsUnwatchWorkspace(...args),
  },
  Events: {
    symbolIndexProgress: "symbols://index-progress",
    agentDone: "agent:done",
  },
}));

vi.mock("@tauri-apps/api/event", () => ({
  listen: vi.fn(
    (
      eventName: string,
      handler: (event: { payload: unknown }) => void,
    ) => {
      const list = eventState.handlers.get(eventName) ?? [];
      list.push(handler);
      eventState.handlers.set(eventName, list);
      const unlisten = vi.fn();
      eventState.unlisteners.push(unlisten);
      return Promise.resolve(unlisten);
    },
  ),
}));

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT =
  true;

type HookState = ReturnType<typeof useWorkspaceSymbols>;

let root: Root | null = null;
let container: HTMLDivElement;
let latest: HookState | null = null;

function Probe({ workspaceRoot }: { workspaceRoot: string }) {
  const state = useWorkspaceSymbols(workspaceRoot);
  latest = state;
  return (
    <div>{`${state.count ?? "null"}|${state.indexing}|${state.indexVersion}`}</div>
  );
}

function stats(workspaceRoot: string, symbolCount: number): SymbolIndexStats {
  return {
    workspace_root: workspaceRoot,
    files_total: 1,
    files_indexed: 1,
    files_unchanged: 0,
    files_removed: 0,
    symbol_count: symbolCount,
    elapsed_ms: 1,
    from_cache: false,
  };
}

function progress(
  workspaceRoot: string,
  phase: string,
  symbolCount: number,
): SymbolIndexProgress {
  return {
    workspace_root: workspaceRoot,
    indexed_files: 1,
    total_files: 1,
    symbol_count: symbolCount,
    phase,
  };
}

async function flush(): Promise<void> {
  for (let index = 0; index < 8; index += 1) {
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

async function rerender(node: ReactNode): Promise<void> {
  await act(async () => {
    root?.render(node);
  });
  await flush();
}

async function emitEvent(
  eventName: string,
  payload: unknown,
): Promise<void> {
  const handlers = eventState.handlers.get(eventName) ?? [];
  await act(async () => {
    for (const handler of [...handlers]) {
      handler({ payload });
    }
  });
  await flush();
}

beforeEach(() => {
  apiMocks.symbolsIndexWorkspace.mockReset();
  apiMocks.symbolsUnwatchWorkspace.mockReset();
  apiMocks.symbolsUnwatchWorkspace.mockResolvedValue(undefined);
  eventState.handlers.clear();
  eventState.unlisteners.length = 0;
  latest = null;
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

describe("useWorkspaceSymbols", () => {
  it("unwatches the previous workspace and unlistens when switching or clearing", async () => {
    apiMocks.symbolsIndexWorkspace.mockImplementation(
      async (workspace: string) => stats(workspace, 3),
    );

    await mount(<Probe workspaceRoot="/tmp/a" />);
    expect(apiMocks.symbolsIndexWorkspace).toHaveBeenCalledWith("/tmp/a", false);
    expect(eventState.handlers.get("symbols://index-progress")).toHaveLength(1);
    expect(eventState.handlers.get("agent:done")).toHaveLength(1);
    expect(eventState.unlisteners).toHaveLength(2);
    expect(latest?.count).toBe(3);

    await rerender(<Probe workspaceRoot="/tmp/b" />);
    expect(apiMocks.symbolsUnwatchWorkspace).toHaveBeenCalledWith("/tmp/a");
    expect(eventState.unlisteners[0]).toHaveBeenCalledTimes(1);
    expect(eventState.unlisteners[1]).toHaveBeenCalledTimes(1);
    expect(apiMocks.symbolsIndexWorkspace).toHaveBeenLastCalledWith(
      "/tmp/b",
      false,
    );
    expect(latest?.count).toBe(3);

    await rerender(<Probe workspaceRoot="   " />);
    expect(apiMocks.symbolsUnwatchWorkspace).toHaveBeenLastCalledWith("/tmp/b");
    expect(apiMocks.symbolsUnwatchWorkspace).toHaveBeenCalledTimes(2);
    expect(apiMocks.symbolsIndexWorkspace).toHaveBeenCalledTimes(2);
    expect(eventState.unlisteners[2]).toHaveBeenCalledTimes(1);
    expect(eventState.unlisteners[3]).toHaveBeenCalledTimes(1);
    expect(latest?.count).toBeNull();

    await act(async () => {
      root?.unmount();
    });
    root = null;
    // The cleared workspace never registered listeners or a watcher.
    expect(apiMocks.symbolsUnwatchWorkspace).toHaveBeenCalledTimes(2);
    for (const unlisten of eventState.unlisteners) {
      expect(unlisten).toHaveBeenCalledTimes(1);
    }
  });

  it("increments indexVersion for matching done progress and refreshes on agent completion", async () => {
    apiMocks.symbolsIndexWorkspace
      .mockResolvedValueOnce(stats("/canonical/a", 2))
      .mockResolvedValueOnce(stats("/canonical/a", 6));

    await mount(<Probe workspaceRoot="/tmp/a" />);
    expect(latest?.count).toBe(2);
    expect(latest?.indexVersion).toBe(0);

    // Progress from another workspace must not change the count or version.
    await emitEvent("symbols://index-progress", progress("/other", "done", 99));
    expect(latest?.count).toBe(2);
    expect(latest?.indexVersion).toBe(0);

    // A non-final phase updates the spinner and count without bumping version.
    await emitEvent(
      "symbols://index-progress",
      progress("/canonical/a", "indexing", 3),
    );
    expect(latest?.indexing).toBe(true);
    expect(latest?.count).toBe(3);
    expect(latest?.indexVersion).toBe(0);

    // A matching done event bumps the version once for the open drawer.
    await emitEvent(
      "symbols://index-progress",
      progress("/canonical/a", "done", 4),
    );
    expect(latest?.indexing).toBe(false);
    expect(latest?.count).toBe(4);
    expect(latest?.indexVersion).toBe(1);

    // agent:done re-runs the incremental index through the same hook.
    await emitEvent("agent:done", {});
    expect(apiMocks.symbolsIndexWorkspace).toHaveBeenCalledTimes(2);
    expect(latest?.count).toBe(6);
    expect(latest?.indexVersion).toBe(1);
  });
});
