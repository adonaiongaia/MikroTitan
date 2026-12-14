import { useCallback, useEffect, useRef, useState } from "react";
import { listen } from "@tauri-apps/api/event";

import { api, Events } from "../lib/api";
import { errorMessage } from "../lib/format";
import { subscribeGitChanged } from "../lib/git";
import type { GitBranchList, GitStatusReport } from "../types";

export interface GitWorkspaceState {
  /** Null until the first read, or when the folder is not a repository. */
  report: GitStatusReport | null;
  branches: GitBranchList | null;
  loading: boolean;
  error: string | null;
  refresh: () => Promise<void>;
}

/**
 * Read the pinned workspace's Git state and keep it current. A chat undo and an
 * `agent:done` event both trigger a refresh, so the composer pill never shows a
 * count from before the agent touched the tree. There is no timer.
 */
export function useGitWorkspace(workspaceRoot: string): GitWorkspaceState {
  const root = workspaceRoot.trim();
  const [report, setReport] = useState<GitStatusReport | null>(null);
  const [branches, setBranches] = useState<GitBranchList | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const requestId = useRef(0);

  const refresh = useCallback(async () => {
    const current = requestId.current + 1;
    requestId.current = current;
    if (!root) {
      setReport(null);
      setBranches(null);
      setError(null);
      setLoading(false);
      return;
    }
    setLoading(true);
    try {
      const next = await api.gitStatus(root);
      if (current !== requestId.current) return;
      setReport(next);
      setError(null);
      if (next.is_repo) {
        try {
          const list = await api.gitBranches(root);
          if (current === requestId.current) setBranches(list);
        } catch {
          // The dropdown keeps its previous list; the changes view still works.
        }
      } else {
        setBranches(null);
      }
    } catch (err) {
      if (current !== requestId.current) return;
      setReport(null);
      setBranches(null);
      setError(errorMessage(err));
    } finally {
      if (current === requestId.current) setLoading(false);
    }
  }, [root]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  // Agent undo, per-file undo and "keep" all run as commands, so they signal
  // the refresh themselves instead of waiting for an event.
  useEffect(() => subscribeGitChanged(() => void refresh()), [refresh]);

  useEffect(() => {
    let unlisten: (() => void) | undefined;
    let cancelled = false;
    void listen(Events.agentDone, () => void refresh())
      .then((stop) => {
        if (cancelled) stop();
        else unlisten = stop;
      })
      .catch(() => {
        // Outside Tauri (tests, plain Vite) there is no event bridge.
      });
    return () => {
      cancelled = true;
      unlisten?.();
    };
  }, [refresh]);

  return { report, branches, loading, error, refresh };
}
