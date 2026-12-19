import { useCallback, useEffect, useRef, useState } from "react";
import { listen } from "@tauri-apps/api/event";

import { api, Events } from "../lib/api";
import type { SymbolIndexProgress } from "../types";

export interface WorkspaceSymbolsState {
  count: number | null;
  indexing: boolean;
  /** Bumps after each finished index refresh, including watcher updates. */
  indexVersion: number;
  refresh: () => Promise<void>;
}

/**
 * Keeps ChatView's symbol pill and Symbols drawer in sync with the pinned
 * workspace: loads the incremental index, listens for progress and agent
 * completion, counts finished refreshes, and stops the backend watcher when
 * the workspace changes or the view unmounts.
 */
export function useWorkspaceSymbols(
  workspaceRoot: string,
): WorkspaceSymbolsState {
  const [count, setCount] = useState<number | null>(null);
  const [indexing, setIndexing] = useState(false);
  const [indexVersion, setIndexVersion] = useState(0);
  const workspaceRef = useRef("");
  const canonicalRootRef = useRef("");

  const refresh = useCallback(async () => {
    const workspace = workspaceRoot;
    if (!workspace.trim()) return;
    setIndexing(true);
    try {
      const stats = await api.symbolsIndexWorkspace(workspace, false);
      if (workspaceRef.current !== workspace) return;
      canonicalRootRef.current = stats.workspace_root ?? "";
      setCount(stats.symbol_count);
    } catch {
      if (workspaceRef.current !== workspace) return;
      setCount((previous) => previous ?? 0);
    } finally {
      if (workspaceRef.current === workspace) {
        setIndexing(false);
      }
    }
  }, [workspaceRoot]);

  useEffect(() => {
    let cancelled = false;
    let unlistenProgress: (() => void) | undefined;
    let unlistenDone: (() => void) | undefined;
    workspaceRef.current = workspaceRoot;
    canonicalRootRef.current = "";
    setCount(null);
    setIndexing(false);
    if (!workspaceRoot.trim()) return;
    void (async () => {
      try {
        const offProgress = await listen<SymbolIndexProgress>(
          Events.symbolIndexProgress,
          (event) => {
            if (cancelled) return;
            const progress = event.payload;
            const matchesRoot =
              !progress.workspace_root ||
              progress.workspace_root === workspaceRoot ||
              progress.workspace_root === canonicalRootRef.current;
            if (!matchesRoot) return;
            setIndexing(progress.phase !== "done");
            setCount(progress.symbol_count);
            if (progress.phase === "done") {
              setIndexVersion((value) => value + 1);
            }
          },
        );
        if (cancelled) {
          offProgress();
          return;
        }
        unlistenProgress = offProgress;
        const offDone = await listen(Events.agentDone, () => {
          if (!cancelled) void refresh();
        });
        if (cancelled) {
          offDone();
          return;
        }
        unlistenDone = offDone;
        await refresh();
      } catch {
        // Running outside Tauri (tests or a plain browser preview): the pill
        // stays at zero instead of failing the chat view.
      }
    })();
    return () => {
      cancelled = true;
      unlistenProgress?.();
      unlistenDone?.();
      // Switching away or clearing the workspace stops its watcher so long
      // sessions never keep old folders watched.
      if (workspaceRoot.trim()) {
        void api.symbolsUnwatchWorkspace(workspaceRoot).catch(() => undefined);
      }
    };
  }, [workspaceRoot, refresh]);

  return { count, indexing, indexVersion, refresh };
}
