import { useEffect, useMemo, useState, type ReactNode } from "react";
import {
  ArrowDownToLine,
  ArrowUpFromLine,
  Check,
  ChevronLeft,
  ClipboardCopy,
  Copy,
  ExternalLink,
  FileDiff,
  GitBranch,
  GitCommitHorizontal,
  GitCompare,
  History,
  Loader2,
  Plus,
  RefreshCw,
  Send,
  Sparkles,
  Undo2,
  X,
} from "lucide-react";

import { useKeyboardShortcuts } from "../../hooks/useKeyboardShortcuts";
import { usePersistentState } from "../../hooks/usePersistentState";
import { api } from "../../lib/api";
import { cn } from "../../lib/cn";
import { errorMessage } from "../../lib/format";
import {
  buildDiffAttachment,
  buildReviewSections,
  diffLineBudget,
  gitChangeCount,
  gitCommitState,
  gitDiffStats,
  gitStatusLabel,
  GIT_EDITORS,
  parseUnifiedDiff,
} from "../../lib/git";
import type {
  GitBranchList,
  GitCommitSummary,
  GitFileChange,
  GitReviewDiff,
  GitStatusReport,
} from "../../types";
import { Button } from "../ui/Button";

/** The compact `main • 3` pill the composer shows under an agent prompt. */
export function GitBadge({
  branch,
  changes,
  onClick,
}: {
  branch: string;
  changes: number;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      title="Open Git changes"
      className="inline-flex shrink-0 items-center gap-1 rounded-md border border-white/10 bg-white/[0.04] px-1.5 py-0.5 text-[9px] font-medium text-slate-400 transition hover:border-acid-400/40 hover:bg-acid-400/10 hover:text-acid-200"
    >
      <GitBranch className="h-2.5 w-2.5 text-acid-500/80" />
      <span className="max-w-[8rem] truncate font-mono">{branch}</span>
      <span className="text-slate-600">•</span>
      <span className="tabular-nums">{changes}</span>
    </button>
  );
}

interface GitDrawerProps {
  open: boolean;
  onClose: () => void;
  workspaceRoot: string;
  report: GitStatusReport | null;
  branches: GitBranchList | null;
  loading: boolean;
  error: string | null;
  onRefresh: () => Promise<void>;
  /** Append a prepared diff block to the active chat's composer. */
  onSendDiff: (text: string) => void;
  /** The local engine is ready for the one-shot commit draft. */
  engineReady: boolean;
}

type Tab = "changes" | "review" | "history";

// The editor choice only applies where the app launches a Linux editor.
const IS_LINUX =
  typeof navigator !== "undefined" && /linux/i.test(navigator.userAgent);
type Selection = { path: string; staged: boolean };

/**
 * The workspace Git view. Every action shells out through `api`; the drawer
 * re-reads the status after each one, so the groups always describe the tree on
 * disk instead of an optimistic guess.
 */
export function GitDrawer({
  open,
  onClose,
  workspaceRoot,
  report,
  branches,
  loading,
  error,
  onRefresh,
  onSendDiff,
  engineReady,
}: GitDrawerProps) {
  const [tab, setTab] = useState<Tab>("changes");
  const [selection, setSelection] = useState<Selection | null>(null);
  const [diff, setDiff] = useState("");
  const [diffLoading, setDiffLoading] = useState(false);
  const [message, setMessage] = useState("");
  const [busy, setBusy] = useState<string | null>(null);
  const [confirmDiscard, setConfirmDiscard] = useState<string | null>(null);
  const [localError, setLocalError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [creating, setCreating] = useState(false);
  const [newBranch, setNewBranch] = useState("");
  const [history, setHistory] = useState<GitCommitSummary[]>([]);
  const [historyHash, setHistoryHash] = useState<string | null>(null);
  const [editor, setEditor] = usePersistentState("janas.gitEditor", "");
  const [review, setReview] = useState<GitReviewDiff | null>(null);
  const [reviewLoading, setReviewLoading] = useState(false);
  const [reviewFailed, setReviewFailed] = useState(false);
  const [confirmUndo, setConfirmUndo] = useState<string | null>(null);

  // Escape closes this drawer before the global fallback can stop a stream.
  useKeyboardShortcuts({ dismiss: onClose }, { priority: 70, enabled: open });

  const commit = useMemo(() => gitCommitState(report, message), [report, message]);
  const changes = gitChangeCount(report);
  // AI Generate drafts a commit, which cannot include an untracked file yet.
  const canDraft = report
    ? report.staged.length + report.unstaged.length > 0
    : false;
  const canSend = report
    ? canDraft || report.untracked.length > 0
    : false;

  useEffect(() => {
    if (!open) {
      setLocalError(null);
      setNotice(null);
      setConfirmDiscard(null);
      setConfirmUndo(null);
      setReview(null);
      setReviewFailed(false);
    }
  }, [open]);

  // Load the selected file's diff. A stale reply is dropped when the user
  // switches files before the process answers.
  useEffect(() => {
    if (!open || !selection) {
      setDiff("");
      return;
    }
    let cancelled = false;
    setDiffLoading(true);
    void api
      .gitDiff(workspaceRoot, selection.path, selection.staged)
      .then((text) => {
        if (!cancelled) setDiff(text);
      })
      .catch((err) => {
        if (!cancelled) setLocalError(errorMessage(err));
      })
      .finally(() => {
        if (!cancelled) setDiffLoading(false);
      });
    return () => {
      cancelled = true;
    };
    // `report` is in the list so staging or unstaging the open file reloads the
    // diff from the group it now belongs to.
  }, [open, selection, workspaceRoot, report]);

  // The last 15 commits, re-read when the tab opens and after every commit or
  // refresh.
  useEffect(() => {
    if (!open || tab !== "history" || !report?.is_repo) return;
    let cancelled = false;
    void api
      .gitLog(workspaceRoot, 15)
      .then((commits) => {
        if (!cancelled) setHistory(commits);
      })
      .catch(() => {
        if (!cancelled) setHistory([]);
      });
    return () => {
      cancelled = true;
    };
  }, [open, tab, report, workspaceRoot]);

  // A commit diff replaces the file diff in the lower pane.
  useEffect(() => {
    if (!open || !historyHash) return;
    let cancelled = false;
    setDiffLoading(true);
    void api
      .gitShow(workspaceRoot, historyHash)
      .then((text) => {
        if (!cancelled) setDiff(text);
      })
      .catch((err) => {
        if (!cancelled) setLocalError(errorMessage(err));
      })
      .finally(() => {
        if (!cancelled) setDiffLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [open, historyHash, workspaceRoot]);

  // The review view reads one combined diff for the whole workspace. It reloads
  // whenever the status refreshes, so staged and unstaged text stays current.
  useEffect(() => {
    if (!open || tab !== "review" || !report?.is_repo) return;
    let cancelled = false;
    setReviewLoading(true);
    setReviewFailed(false);
    // One backend read builds the staged, unstaged and untracked diffs, so the
    // count of Git processes does not grow with the number of new files.
    void api
      .gitReviewDiff(workspaceRoot)
      .then((result) => {
        if (!cancelled) setReview(result);
      })
      .catch((err) => {
        if (!cancelled) {
          setLocalError(errorMessage(err));
          setReviewFailed(true);
        }
      })
      .finally(() => {
        if (!cancelled) setReviewLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [open, tab, report, workspaceRoot]);

  if (!open) return null;

  const run = async (key: string, action: () => Promise<void>) => {
    setBusy(key);
    setLocalError(null);
    setNotice(null);
    try {
      await action();
      await onRefresh();
    } catch (err) {
      setLocalError(errorMessage(err));
    } finally {
      setBusy(null);
    }
  };

  const copyText = async (label: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setNotice(`${label} copied.`);
    } catch {
      setLocalError("Could not copy to the clipboard.");
    }
  };

  const openFile = async (path: string) => {
    setLocalError(null);
    try {
      await api.gitOpenFile(workspaceRoot, path, editor || null);
    } catch (err) {
      setLocalError(errorMessage(err));
    }
  };

  const stage = (paths: string[]) =>
    run(`stage:${paths.join(",")}`, () => api.gitStageFiles(workspaceRoot, paths));
  const unstage = (paths: string[]) =>
    run(`unstage:${paths.join(",")}`, () => api.gitUnstageFiles(workspaceRoot, paths));
  const finishDiscard = (path: string) => {
    setConfirmDiscard(null);
    if (selection?.path === path) setSelection(null);
  };
  const discard = (path: string) =>
    run(`discard:${path}`, () => api.gitDiscardFile(workspaceRoot, path)).then(
      () => finishDiscard(path),
    );
  // An untracked file has no stored version to restore, so discarding it
  // deletes it after the same second click.
  const discardUntracked = (path: string) =>
    run(`discard-untracked:${path}`, () =>
      api.gitDiscardUntrackedFile(workspaceRoot, path),
    ).then(() => finishDiscard(path));

  const createCommit = () =>
    run("commit", async () => {
      const summary = await api.gitCommit(workspaceRoot, message);
      setMessage("");
      setSelection(null);
      setNotice(`Committed ${summary.hash} · ${summary.subject}`);
    });

  const generateMessage = () =>
    run("generate", async () => {
      const subject = await api.gitDraftCommitMessage(workspaceRoot);
      setMessage(subject);
    });

  // A soft reset keeps every change in the index; only the commit is undone.
  const undoCommit = () =>
    run("undo-commit", async () => {
      await api.gitUndoLastCommit(workspaceRoot);
      setConfirmUndo(null);
      setSelection(null);
      setHistoryHash(null);
      setNotice("The last commit is undone. Its changes are staged.");
    });

  const sendDiff = () =>
    run("send", async () => {
      // One read gives all three groups, so a new file can be discussed before
      // it is staged.
      const diff = await api.gitReviewDiff(workspaceRoot);
      const attachment = buildDiffAttachment({
        branch: report?.branch ?? null,
        staged: diff.staged,
        unstaged: diff.unstaged,
        untracked: diff.untracked,
      });
      if (!attachment) {
        setLocalError("There is no change to attach. Edit a file first.");
        return;
      }
      // The composer now holds the diff; the drawer closes in the handler.
      onSendDiff(attachment);
    });

  const switchBranch = (branch: string, create: boolean) =>
    run(create ? "create-branch" : `branch:${branch}`, async () => {
      await api.gitCheckout(workspaceRoot, branch, create);
      if (create) {
        setNewBranch("");
        setCreating(false);
      }
      setSelection(null);
      setHistoryHash(null);
    });

  const visibleError = localError ?? error;

  return (
    <div className="fixed inset-0 z-50 flex justify-end">
      <button
        type="button"
        aria-label="Close Git drawer"
        onClick={onClose}
        className="absolute inset-0 bg-ink-950/60 backdrop-blur-[2px]"
      />
      <aside className="relative flex h-full w-full max-w-[460px] flex-col border-l border-white/10 bg-ink-900 shadow-panel animate-fade-in">
        <header className="shrink-0 border-b border-white/5 px-4 py-3">
          <div className="flex items-center gap-2">
            <GitBranch className="h-3.5 w-3.5 text-acid-400/80" />
            <span className="text-[10px] font-semibold uppercase tracking-[0.16em] text-slate-300">
              Git
            </span>
            <span
              className="truncate text-[9px] text-slate-600"
              title={workspaceRoot}
            >
              {workspaceRoot}
            </span>
            <div className="ml-auto flex items-center gap-1">
              <button
                type="button"
                onClick={() => void onRefresh()}
                disabled={loading}
                title="Refresh status"
                aria-label="Refresh Git status"
                className="rounded p-1 text-slate-500 transition hover:text-slate-200 disabled:opacity-40"
              >
                <RefreshCw className={cn("h-3 w-3", loading && "animate-spin")} />
              </button>
              <button
                type="button"
                onClick={onClose}
                aria-label="Close Git drawer"
                className="rounded p-1 text-slate-500 transition hover:text-slate-200"
              >
                <X className="h-3 w-3" />
              </button>
            </div>
          </div>

          {report?.is_repo ? (
            <div className="mt-2.5 flex items-center gap-1.5">
              <select
                value={report.branch ?? ""}
                disabled={Boolean(busy) || creating}
                onChange={(event) => {
                  const branch = event.target.value;
                  if (branch && branch !== report.branch) {
                    void switchBranch(branch, false);
                  }
                }}
                title="Switch branch"
                className="min-w-0 rounded-md border border-white/10 bg-ink-850 px-2 py-1 text-[10px] text-slate-300 outline-none focus:border-acid-400/40"
              >
                {report.branch ? null : (
                  <option value="">detached HEAD</option>
                )}
                {(branches?.branches ?? []).map((branch) => (
                  <option key={branch} value={branch}>
                    {branch}
                  </option>
                ))}
                {branches && !branches.branches.includes(report.branch ?? "")
                  ? report.branch && (
                      <option value={report.branch}>{report.branch}</option>
                    )
                  : null}
              </select>
              <button
                type="button"
                onClick={() => setCreating((value) => !value)}
                title="Create a branch"
                aria-label="Create a branch"
                className={cn(
                  "rounded-md border border-white/10 px-1.5 py-1 text-slate-500 transition hover:border-white/20 hover:text-slate-200",
                  creating && "border-acid-400/40 text-acid-200",
                )}
              >
                <Plus className="h-3 w-3" />
              </button>
              <span className="ml-auto flex items-center gap-2 font-mono text-[9px] text-slate-600">
                {report.ahead > 0 ? (
                  <span className="text-emerald-400/80">↑{report.ahead}</span>
                ) : null}
                {report.behind > 0 ? (
                  <span className="text-amber-400/80">↓{report.behind}</span>
                ) : null}
                <span>{changes} changed</span>
              </span>
            </div>
          ) : null}

          {creating && report?.is_repo ? (
            <form
              className="mt-2 flex items-center gap-1.5"
              onSubmit={(event) => {
                event.preventDefault();
                if (newBranch.trim()) void switchBranch(newBranch.trim(), true);
              }}
            >
              <input
                autoFocus
                value={newBranch}
                onChange={(event) => setNewBranch(event.target.value)}
                placeholder="new-branch-name"
                aria-label="New branch name"
                className="min-w-0 flex-1 rounded-md border border-white/10 bg-ink-950 px-2 py-1 font-mono text-[10px] text-slate-200 outline-none placeholder:text-slate-600 focus:border-acid-400/40"
              />
              <Button
                type="submit"
                size="sm"
                variant="primary"
                disabled={!newBranch.trim() || Boolean(busy)}
              >
                Create
              </Button>
            </form>
          ) : null}

          <div className="mt-2.5 flex items-center gap-1">
            {(
              [
                { id: "changes" as Tab, label: "Changes", icon: GitCompare },
                { id: "review" as Tab, label: "Review", icon: FileDiff },
                { id: "history" as Tab, label: "History", icon: History },
              ]
            ).map((entry) => (
              <button
                key={entry.id}
                type="button"
                onClick={() => setTab(entry.id)}
                className={cn(
                  "inline-flex items-center gap-1 rounded-md px-2 py-1 text-[9px] font-semibold uppercase tracking-[0.12em] transition",
                  tab === entry.id
                    ? "bg-acid-400/10 text-acid-200"
                    : "text-slate-500 hover:text-slate-300",
                )}
              >
                <entry.icon className="h-3 w-3" />
                {entry.label}
              </button>
            ))}
            {IS_LINUX ? (
              <label
                className="ml-auto flex items-center gap-1"
                title="Editor used by Open"
              >
                <span className="sr-only">Text editor</span>
                <select
                  value={editor}
                  onChange={(event) => setEditor(event.target.value)}
                  className="max-w-[7rem] rounded-md border border-white/10 bg-ink-950 px-1 py-0.5 font-mono text-[9px] text-slate-400 outline-none focus:border-acid-400/40"
                >
                  <option value="">Auto</option>
                  {GIT_EDITORS.map((name) => (
                    <option key={name} value={name}>
                      {name}
                    </option>
                  ))}
                </select>
              </label>
            ) : null}
          </div>
        </header>

        {visibleError ? (
          <div className="shrink-0 border-b border-rose-400/20 bg-rose-500/10 px-4 py-2 text-[10px] leading-4 text-rose-200">
            {visibleError}
          </div>
        ) : null}
        {notice ? (
          <div className="shrink-0 border-b border-emerald-400/20 bg-emerald-500/10 px-4 py-2 text-[10px] leading-4 text-emerald-200">
            {notice}
          </div>
        ) : null}

        {!report ? (
          loading ? (
            <div className="flex flex-1 items-center justify-center gap-2 text-[10px] text-slate-600">
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
              Reading the repository…
            </div>
          ) : (
            <EmptyState
              title="Git status is unavailable"
              body="Refresh to read this workspace again. The folder must exist and stay readable."
            />
          )
        ) : !report.git_available ? (
          <EmptyState
            title="Git is not installed"
            body="Install Git on this computer, then open this drawer again. MikroTitan uses the system Git; nothing is bundled."
          />
        ) : !report.is_repo ? (
          <EmptyState
            title="Not a Git repository"
            body={`${workspaceRoot} is not inside a Git work tree. Run "git init" there to track this workspace.`}
          />
        ) : tab === "changes" ? (
          <>
            {report.last_commit ? (
              <div className="flex shrink-0 items-center gap-1.5 border-b border-white/5 px-3 py-1.5">
                <GitCommitHorizontal className="h-3 w-3 shrink-0 text-acid-500/70" />
                <span className="shrink-0 font-mono text-[9px] text-acid-300/80">
                  {report.last_commit.hash}
                </span>
                <span
                  className="min-w-0 flex-1 truncate text-[9.5px] text-slate-400"
                  title={report.last_commit.subject}
                >
                  {report.last_commit.subject}
                </span>
                <span className="shrink-0 text-[9px] text-slate-600">
                  {report.last_commit.relative_date}
                </span>
                {confirmUndo === report.last_commit?.hash ? (
                  <span className="flex shrink-0 items-center gap-1">
                    <button
                      type="button"
                      onClick={() => void undoCommit()}
                      disabled={Boolean(busy)}
                      className="rounded border border-rose-400/40 bg-rose-500/15 px-1.5 py-0.5 text-[8px] font-semibold uppercase tracking-wider text-rose-200 transition hover:bg-rose-500/25"
                    >
                      Confirm
                    </button>
                    <button
                      type="button"
                      onClick={() => setConfirmUndo(null)}
                      aria-label="Cancel undo"
                      className="rounded p-0.5 text-slate-500 transition hover:text-slate-200"
                    >
                      <X className="h-3 w-3" />
                    </button>
                  </span>
                ) : (
                  <button
                    type="button"
                    onClick={() => setConfirmUndo(report.last_commit?.hash ?? null)}
                    disabled={Boolean(busy)}
                    title="Undo the last commit and keep its changes staged"
                    className="shrink-0 rounded border border-white/10 px-1.5 py-0.5 text-[8px] font-semibold uppercase tracking-wider text-slate-500 transition hover:border-white/20 hover:text-slate-300"
                  >
                    Undo
                  </button>
                )}
              </div>
            ) : null}
            <div className="min-h-0 flex-[3] overflow-y-auto px-2 py-2">
              <FileGroup
                label="Staged Changes"
                count={report.staged.length}
                onAll={
                  report.staged.length
                    ? () => void unstage(report.staged.map((file) => file.path))
                    : undefined
                }
                allLabel="Unstage all"
                allIcon={<ArrowDownToLine className="h-2.5 w-2.5" />}
              >
                {report.staged.map((file) => (
                  <FileRow
                    key={`staged:${file.path}`}
                    file={file}
                    active={
                      selection !== null &&
                      selection.staged &&
                      selection.path === file.path
                    }
                    onSelect={() => {
                      setHistoryHash(null);
                      setSelection({ path: file.path, staged: true });
                    }}
                    actions={
                      <RowAction
                        label={`Unstage ${file.path}`}
                        icon={<ArrowDownToLine className="h-3 w-3" />}
                        disabled={Boolean(busy)}
                        onClick={() => void unstage([file.path])}
                      />
                    }
                  />
                ))}
              </FileGroup>

              <FileGroup
                label="Unstaged Changes"
                count={report.unstaged.length}
                onAll={
                  report.unstaged.length
                    ? () => void stage(report.unstaged.map((file) => file.path))
                    : undefined
                }
                allLabel="Stage all"
                allIcon={<ArrowUpFromLine className="h-2.5 w-2.5" />}
              >
                {report.unstaged.map((file) => (
                  <FileRow
                    key={`unstaged:${file.path}`}
                    file={file}
                    active={
                      selection !== null &&
                      !selection.staged &&
                      selection.path === file.path
                    }
                    onSelect={() => {
                      setHistoryHash(null);
                      setSelection({ path: file.path, staged: false });
                    }}
                    actions={
                      <>
                        <RowAction
                          label={`Stage ${file.path}`}
                          icon={<Plus className="h-3 w-3" />}
                          disabled={Boolean(busy)}
                          onClick={() => void stage([file.path])}
                        />
                        {confirmDiscard === file.path ? (
                          <DiscardConfirm
                            label="Discard"
                            onConfirm={() => void discard(file.path)}
                            onCancel={() => setConfirmDiscard(null)}
                          />
                        ) : (
                          <RowAction
                            label={`Discard changes in ${file.path}`}
                            icon={<Undo2 className="h-3 w-3" />}
                            disabled={Boolean(busy)}
                            onClick={() => setConfirmDiscard(file.path)}
                          />
                        )}
                      </>
                    }
                  />
                ))}
              </FileGroup>

              <FileGroup
                label="Untracked Files"
                count={report.untracked.length}
                onAll={
                  report.untracked.length
                    ? () => void stage(report.untracked)
                    : undefined
                }
                allLabel="Stage all"
                allIcon={<ArrowUpFromLine className="h-2.5 w-2.5" />}
              >
                {report.untracked.map((path) => {
                  // Git collapses an untracked folder into `dir/`. It cannot be
                  // deleted from here, so the row only offers Stage.
                  const folder = path.endsWith("/");
                  return (
                    <FileRow
                      key={`untracked:${path}`}
                      file={{ path, status: "?", original_path: null }}
                      active={
                        selection !== null &&
                        !selection.staged &&
                        selection.path === path
                      }
                      onSelect={() => {
                        setHistoryHash(null);
                        setSelection({ path, staged: false });
                      }}
                      actions={
                        <>
                          <RowAction
                            label={`Stage ${path}`}
                            icon={<Plus className="h-3 w-3" />}
                            disabled={Boolean(busy)}
                            onClick={() => void stage([path])}
                          />
                          {folder ? null : confirmDiscard === path ? (
                            <DiscardConfirm
                              label="Delete"
                              onConfirm={() => void discardUntracked(path)}
                              onCancel={() => setConfirmDiscard(null)}
                            />
                          ) : (
                            <RowAction
                              label={`Discard untracked file ${path}`}
                              icon={<Undo2 className="h-3 w-3" />}
                              disabled={Boolean(busy)}
                              onClick={() => setConfirmDiscard(path)}
                            />
                          )}
                        </>
                      }
                    />
                  );
                })}
              </FileGroup>

              {report.staged.length === 0 &&
              report.unstaged.length === 0 &&
              report.untracked.length === 0 ? (
                <p className="px-2 py-6 text-center text-[10px] leading-5 text-slate-600">
                  The working tree is clean. Edits the agent makes appear here as
                  soon as it finishes.
                </p>
              ) : null}
            </div>

            <DiffPane
              diff={diff}
              loading={diffLoading}
              title={
                historyHash
                  ? `commit ${historyHash}`
                  : selection
                    ? `${selection.staged ? "staged" : "working tree"} · ${selection.path}`
                    : null
              }
              onCopyPath={
                selection
                  ? () => void copyText("Path", selection.path)
                  : undefined
              }
              onCopyDiff={() => void copyText("Diff", diff)}
              onOpenFile={
                selection ? () => void openFile(selection.path) : undefined
              }
              onClose={() => {
                setSelection(null);
                setHistoryHash(null);
                setDiff("");
              }}
            />

            <div className="shrink-0 border-t border-white/5 px-3 py-2.5">
              {report.is_subfolder ? (
                <p className="mb-1.5 rounded-md border border-amber-400/20 bg-amber-400/5 px-2 py-1 text-[9px] leading-4 text-amber-200/80">
                  This workspace is a subfolder of the repository. Commit covers
                  the whole repository index.
                </p>
              ) : null}
              <textarea
                value={message}
                onChange={(event) => setMessage(event.target.value)}
                rows={2}
                placeholder="Commit message (Conventional Commits)"
                aria-label="Commit message"
                className="w-full resize-none rounded-lg border border-white/10 bg-ink-950 px-2.5 py-2 font-mono text-[11px] leading-5 text-slate-200 outline-none placeholder:text-slate-600 focus:border-acid-400/40"
              />
              <div className="mt-2 flex items-center gap-1.5">
                <Button
                  size="sm"
                  variant="secondary"
                  busy={busy === "generate"}
                  disabled={
                    Boolean(busy) || !report.is_repo || !engineReady || !canDraft
                  }
                  onClick={() => void generateMessage()}
                  icon={<Sparkles className="h-3 w-3" />}
                  title={
                    !engineReady
                      ? "Start the engine to draft a message."
                      : !canDraft
                        ? "Stage a file first. Untracked files are not in a diff."
                        : "Draft a Conventional Commit subject from the diff"
                  }
                >
                  AI Generate
                </Button>
                <Button
                  size="sm"
                  variant="secondary"
                  busy={busy === "send"}
                  disabled={Boolean(busy) || !report.is_repo || !canSend}
                  onClick={() => void sendDiff()}
                  icon={<Send className="h-3 w-3" />}
                  title={
                    canSend
                      ? "Attach the current diff, including new files, to the composer draft"
                      : "Make a change first."
                  }
                >
                  Send Diff to Chat
                </Button>
                <Button
                  size="sm"
                  variant="primary"
                  busy={busy === "commit"}
                  disabled={Boolean(busy) || !commit.ready}
                  onClick={() => void createCommit()}
                  icon={<Check className="h-3 w-3" />}
                  title={commit.reason || "Commit the staged changes"}
                  className="ml-auto"
                >
                  Commit
                </Button>
              </div>
            </div>
          </>
        ) : tab === "review" ? (
          <ReviewPane
            loading={reviewLoading || (review === null && !reviewFailed)}
            failed={reviewFailed}
            review={review}
          />
        ) : (
          <>
            <div className="min-h-0 flex-1 overflow-y-auto px-2 py-2">
              {history.length ? (
                history.map((entry) => (
                  <button
                    key={entry.hash}
                    type="button"
                    onClick={() => {
                      setHistoryHash(entry.hash);
                      setSelection(null);
                    }}
                    className={cn(
                      "flex w-full items-center gap-2 rounded-lg px-2 py-1.5 text-left transition hover:bg-white/[0.03]",
                      historyHash === entry.hash && "bg-white/[0.04]",
                    )}
                  >
                    <GitCommitHorizontal className="h-3 w-3 shrink-0 text-acid-500/70" />
                    <span className="shrink-0 font-mono text-[9.5px] text-acid-300/80">
                      {entry.hash}
                    </span>
                    <span className="min-w-0 flex-1 truncate text-[10.5px] text-slate-300">
                      {entry.subject}
                    </span>
                    <span className="shrink-0 text-[9px] text-slate-600">
                      {entry.author}
                    </span>
                    <span className="shrink-0 text-[9px] text-slate-600">
                      {entry.relative_date}
                    </span>
                  </button>
                ))
              ) : (
                <p className="px-2 py-6 text-center text-[10px] leading-5 text-slate-600">
                  No commits yet. Stage a change and commit it to start the
                  history.
                </p>
              )}
            </div>
            <DiffPane
              diff={diff}
              loading={diffLoading}
              title={historyHash ? `commit ${historyHash}` : null}
              onCopyDiff={() => void copyText("Diff", diff)}
              onClose={() => {
                setHistoryHash(null);
                setDiff("");
              }}
            />
          </>
        )}
      </aside>
    </div>
  );
}

function EmptyState({ title, body }: { title: string; body: string }) {
  return (
    <div className="flex flex-1 flex-col items-center justify-center gap-2 px-8 text-center">
      <GitBranch className="h-5 w-5 text-slate-600" />
      <p className="text-[11px] font-medium text-slate-400">{title}</p>
      <p className="text-[10px] leading-5 text-slate-600">{body}</p>
    </div>
  );
}

function FileGroup({
  label,
  count,
  onAll,
  allLabel,
  allIcon,
  children,
}: {
  label: string;
  count: number;
  onAll?: () => void;
  allLabel: string;
  allIcon: ReactNode;
  children: ReactNode;
}) {
  return (
    <section className="mb-1.5">
      <div className="flex items-center gap-1.5 px-1.5 py-1">
        <span className="text-[9px] font-semibold uppercase tracking-[0.14em] text-slate-500">
          {label}
        </span>
        <span className="rounded bg-white/5 px-1 text-[8.5px] tabular-nums text-slate-500">
          {count}
        </span>
        {onAll ? (
          <button
            type="button"
            onClick={onAll}
            className="ml-auto inline-flex items-center gap-1 rounded border border-white/10 px-1.5 py-0.5 text-[8px] font-semibold uppercase tracking-wider text-slate-500 transition hover:border-white/20 hover:text-slate-300"
          >
            {allIcon}
            {allLabel}
          </button>
        ) : null}
      </div>
      {children}
    </section>
  );
}

function FileRow({
  file,
  active,
  onSelect,
  actions,
}: {
  file: GitFileChange;
  active: boolean;
  onSelect: () => void;
  actions: ReactNode;
}) {
  return (
    <div
      className={cn(
        "group flex items-center gap-1.5 rounded-md px-1.5 py-1 transition hover:bg-white/[0.03]",
        active && "bg-acid-400/[0.06]",
      )}
    >
      <button
        type="button"
        onClick={onSelect}
        title={`${file.path} · ${gitStatusLabel(file.status)}`}
        className="flex min-w-0 flex-1 items-center gap-1.5 text-left"
      >
        <span className="w-3 shrink-0 text-center font-mono text-[9.5px] uppercase text-acid-400/80">
          {file.status === "?" ? "?" : file.status}
        </span>
        <span className="min-w-0 flex-1 truncate font-mono text-[10px] text-slate-300">
          {file.path}
        </span>
        {file.original_path ? (
          <span className="shrink-0 truncate font-mono text-[9px] text-slate-600">
            ← {file.original_path}
          </span>
        ) : null}
      </button>
      <span className="flex shrink-0 items-center gap-0.5 opacity-60 transition group-hover:opacity-100">
        {actions}
      </span>
    </div>
  );
}

function RowAction({
  label,
  icon,
  onClick,
  disabled,
}: {
  label: string;
  icon: ReactNode;
  onClick: () => void;
  disabled?: boolean;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled}
      aria-label={label}
      title={label}
      className="rounded p-0.5 text-slate-500 transition hover:bg-white/5 hover:text-acid-200 disabled:opacity-30"
    >
      {icon}
    </button>
  );
}

function DiscardConfirm({
  label,
  onConfirm,
  onCancel,
}: {
  label: string;
  onConfirm: () => void;
  onCancel: () => void;
}) {
  return (
    <span className="flex items-center gap-1">
      <button
        type="button"
        onClick={onConfirm}
        className="rounded border border-rose-400/40 bg-rose-500/15 px-1 py-px text-[8px] uppercase tracking-wider text-rose-200"
      >
        {label}
      </button>
      <RowAction
        label="Cancel"
        icon={<X className="h-3 w-3" />}
        onClick={onCancel}
      />
    </span>
  );
}

function DiffPane({
  diff,
  loading,
  title,
  onClose,
  onCopyPath,
  onCopyDiff,
  onOpenFile,
}: {
  diff: string;
  loading: boolean;
  title: string | null;
  onClose: () => void;
  onCopyPath?: () => void;
  onCopyDiff: () => void;
  onOpenFile?: () => void;
}) {
  const stats = useMemo(() => gitDiffStats(diff), [diff]);

  if (!title) {
    return (
      <div className="flex shrink-0 items-center justify-center border-t border-white/5 px-4 py-3 text-[9.5px] text-slate-600">
        Select a file or a commit to see its diff.
      </div>
    );
  }

  return (
    <div className="flex min-h-0 flex-[2] flex-col border-t border-white/5">
      <div className="flex shrink-0 items-center gap-1.5 border-b border-white/5 px-2 py-1">
        <span className="min-w-0 flex-1 truncate font-mono text-[9px] text-slate-500">
          {title}
        </span>
        <span className="text-[9px] text-emerald-400/80">+{stats.added}</span>
        <span className="text-[9px] text-rose-400/80">−{stats.removed}</span>
        {onCopyPath ? (
          <button
            type="button"
            onClick={onCopyPath}
            aria-label="Copy the workspace path"
            title="Copy the workspace path"
            className="rounded p-0.5 text-slate-600 transition hover:text-slate-300"
          >
            <Copy className="h-3 w-3" />
          </button>
        ) : null}
        {onOpenFile ? (
          <button
            type="button"
            onClick={onOpenFile}
            aria-label="Open in the system editor"
            title="Open in the system editor"
            className="rounded p-0.5 text-slate-600 transition hover:text-slate-300"
          >
            <ExternalLink className="h-3 w-3" />
          </button>
        ) : null}
        <button
          type="button"
          onClick={onCopyDiff}
          disabled={!diff.trim()}
          aria-label="Copy the diff"
          title="Copy the diff"
          className="rounded p-0.5 text-slate-600 transition hover:text-slate-300 disabled:opacity-40"
        >
          <ClipboardCopy className="h-3 w-3" />
        </button>
        <button
          type="button"
          onClick={onClose}
          aria-label="Close diff"
          className="rounded p-0.5 text-slate-600 transition hover:text-slate-300"
        >
          <ChevronLeft className="h-3 w-3" />
        </button>
      </div>
      <div className="min-h-0 flex-1 overflow-auto">
        {loading ? (
          <div className="flex items-center justify-center py-6">
            <Loader2 className="h-3.5 w-3.5 animate-spin text-slate-600" />
          </div>
        ) : (
          <DiffLines text={diff} />
        )}
      </div>
    </div>
  );
}

/**
 * Render a unified diff one page at a time. A 512 KiB diff can hold thousands
 * of lines, and mounting them all at once stalls the webview.
 */
function DiffLines({
  text,
  pageSize = 600,
  initialLines = pageSize,
}: {
  text: string;
  pageSize?: number;
  initialLines?: number;
}) {
  const lines = useMemo(() => parseUnifiedDiff(text), [text]);
  const [limit, setLimit] = useState(initialLines);
  useEffect(() => {
    setLimit(initialLines);
  }, [text, initialLines]);

  if (lines.length === 0) {
    return (
      <p className="px-3 py-6 text-center text-[10px] text-slate-600">
        This file has no textual diff.
      </p>
    );
  }

  return (
    <>
      {lines.slice(0, limit).map((line, index) => (
        <div
          key={index}
          className={cn(
            "grid grid-cols-[2.2rem_2.2rem_minmax(0,1fr)] border-b border-white/[0.025] font-mono text-[9.5px] leading-4",
            line.kind === "add"
              ? "bg-emerald-400/[0.06]"
              : line.kind === "remove"
                ? "bg-rose-400/[0.06]"
                : line.kind === "hunk"
                  ? "bg-acid-400/[0.05]"
                  : line.kind === "meta"
                    ? "bg-white/[0.02]"
                    : "",
          )}
        >
          <span className="select-none border-r border-white/5 px-1 text-right text-slate-700">
            {line.oldLine ?? ""}
          </span>
          <span className="select-none border-r border-white/5 px-1 text-right text-slate-700">
            {line.newLine ?? ""}
          </span>
          <span
            className={cn(
              "whitespace-pre-wrap break-all px-1.5",
              line.kind === "add"
                ? "text-emerald-200/90"
                : line.kind === "remove"
                  ? "text-rose-200/80"
                  : line.kind === "hunk"
                    ? "text-acid-300/80"
                    : line.kind === "meta"
                      ? "text-slate-600"
                      : "text-slate-400",
            )}
          >
            {line.kind === "add"
              ? "+"
              : line.kind === "remove"
                ? "−"
                : line.kind === "context"
                  ? " "
                  : ""}
            {line.text || " "}
          </span>
        </div>
      ))}
      {lines.length > limit ? (
        <button
          type="button"
          onClick={() => setLimit((value) => value + pageSize)}
          className="w-full border-t border-white/5 bg-white/[0.02] px-3 py-2 text-center text-[9.5px] text-slate-500 transition hover:bg-white/[0.04] hover:text-slate-300"
        >
          Show {Math.min(pageSize, lines.length - limit).toLocaleString()} more
          lines · {(lines.length - limit).toLocaleString()} left
        </button>
      ) : null}
    </>
  );
}

const REVIEW_GROUPS = {
  staged: {
    tag: "S",
    tint: "text-acid-400/80",
    badge: "bg-white/5 text-slate-500",
  },
  unstaged: {
    tag: "U",
    tint: "text-slate-600",
    badge: "bg-white/5 text-slate-500",
  },
  untracked: {
    tag: "N",
    tint: "text-amber-400/80",
    badge: "bg-amber-400/10 text-amber-300/80",
  },
} as const;

/** One scrollable diff for every staged, unstaged and untracked file. */
function ReviewPane({
  loading,
  failed,
  review,
}: {
  loading: boolean;
  failed: boolean;
  review: GitReviewDiff | null;
}) {
  const sections = useMemo(
    () =>
      buildReviewSections(
        review ?? { staged: "", unstaged: "", untracked: "" },
      ),
    [review],
  );
  const totals = sections.reduce(
    (sum, section) => ({
      added: sum.added + section.stats.added,
      removed: sum.removed + section.stats.removed,
    }),
    { added: 0, removed: 0 },
  );
  // One shared budget keeps the first paint small even with 40 changed files.
  const initialLines = diffLineBudget(sections.length);

  if (failed) {
    return (
      <p className="px-2 py-6 text-center text-[10px] leading-5 text-slate-600">
        Could not read the workspace diff. Use Refresh to try again.
      </p>
    );
  }

  if (loading) {
    return (
      <div className="flex flex-1 items-center justify-center gap-2 text-[10px] text-slate-600">
        <Loader2 className="h-3.5 w-3.5 animate-spin" />
        Building the review…
      </div>
    );
  }

  if (sections.length === 0) {
    return (
      <p className="px-2 py-6 text-center text-[10px] leading-5 text-slate-600">
        No changes to review. Edits appear here as soon as they are made.
      </p>
    );
  }

  return (
    <div className="min-h-0 flex-1 overflow-y-auto px-2 py-2">
      <div className="mb-1.5 flex items-center gap-2 px-1 text-[9px] text-slate-600">
        <span>{sections.length} files</span>
        <span className="text-emerald-400/80">+{totals.added}</span>
        <span className="text-rose-400/80">−{totals.removed}</span>
      </div>
      {review && review.skipped > 0 ? (
        <p className="mb-1.5 px-1 text-[9px] leading-4 text-amber-300/80">
          {review.skipped} untracked {review.skipped === 1 ? "file" : "files"}{" "}
          could not be read.
        </p>
      ) : null}
      <div className="mb-2 flex flex-wrap gap-1 px-1">
        {sections.map((section, index) => (
          <button
            key={`${section.group}:${section.path}:${index}`}
            type="button"
            onClick={() =>
              document
                .getElementById(`git-review-${index}`)
                ?.scrollIntoView({ block: "start" })
            }
            title={`Jump to ${section.path}`}
            className="max-w-full truncate rounded border border-white/5 bg-white/[0.02] px-1.5 py-0.5 font-mono text-[8.5px] text-slate-500 transition hover:border-white/15 hover:text-slate-300"
          >
            <span className={REVIEW_GROUPS[section.group].tint}>
              {REVIEW_GROUPS[section.group].tag}
            </span>{" "}
            {section.path}
          </button>
        ))}
      </div>
      {sections.map((section, index) => (
        <section
          key={`${section.group}:${section.path}:${index}`}
          id={`git-review-${index}`}
          className="mb-2 overflow-hidden rounded-lg border border-white/5"
        >
          <div className="flex items-center gap-1.5 border-b border-white/5 bg-white/[0.02] px-2 py-1">
            <span className="min-w-0 flex-1 truncate font-mono text-[9.5px] text-slate-300">
              {section.path}
            </span>
            <span
              className={cn(
                "shrink-0 rounded px-1 text-[8px] uppercase tracking-wider",
                REVIEW_GROUPS[section.group].badge,
              )}
            >
              {section.group}
            </span>
            <span className="shrink-0 text-[9px] text-emerald-400/80">
              +{section.stats.added}
            </span>
            <span className="shrink-0 text-[9px] text-rose-400/80">
              −{section.stats.removed}
            </span>
          </div>
          <DiffLines
            text={section.text}
            pageSize={300}
            initialLines={initialLines}
          />
        </section>
      ))}
    </div>
  );
}

