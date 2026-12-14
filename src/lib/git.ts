import type { GitBranchList, GitStatusReport } from "../types";

/** One rendered line of a unified diff. */
export type GitDiffLineKind = "meta" | "hunk" | "add" | "remove" | "context";

export interface GitDiffLine {
  kind: GitDiffLineKind;
  text: string;
  /** Line number in the old file, when the line exists there. */
  oldLine: number | null;
  /** Line number in the new file, when the line exists there. */
  newLine: number | null;
}

export interface GitDiffStats {
  added: number;
  removed: number;
}

/** Cap for the diff that the drawer attaches to the composer draft. */
export const MAX_DIFF_ATTACHMENT_CHARS = 40_000;

/** Editors the Open button offers on Linux. Auto tries this list in order. */
export const GIT_EDITORS = [
  "xed",
  "gedit",
  "kate",
  "kwrite",
  "mousepad",
  "pluma",
  "leafpad",
  "geany",
] as const;

const STATUS_LABELS: Record<string, string> = {
  M: "modified",
  A: "added",
  D: "deleted",
  R: "renamed",
  C: "copied",
  T: "type changed",
  U: "conflict",
};

export function gitStatusLabel(code: string): string {
  return STATUS_LABELS[code] ?? "changed";
}

/**
 * The changed-file count for the badge. A file that is both staged and edited
 * again counts once, so the number matches the files the user sees.
 */
export function gitChangeCount(report: GitStatusReport | null): number {
  if (!report?.is_repo) return 0;
  const paths = new Set<string>();
  for (const file of report.staged) paths.add(file.path);
  for (const file of report.unstaged) paths.add(file.path);
  for (const path of report.untracked) paths.add(path);
  return paths.size;
}

/** The branch to show in the pill, or `detached` when HEAD is on a commit. */
export function gitBranchLabel(
  report: GitStatusReport | null,
  branches: GitBranchList | null,
): string {
  if (report?.branch) return report.branch;
  if (branches?.detached) return "detached";
  return "";
}

/**
 * Parse the unified diff that `git diff` prints. Header lines become `meta`,
 * hunks reset the counters, and added or removed lines carry their file line
 * number so the viewer can show a gutter.
 */
export function parseUnifiedDiff(text: string): GitDiffLine[] {
  const lines: GitDiffLine[] = [];
  let oldLine: number | null = null;
  let newLine: number | null = null;
  let inHunk = false;

  for (const raw of text.replace(/\r\n/g, "\n").split("\n")) {
    const hunk = /^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@/.exec(raw);
    if (hunk) {
      inHunk = true;
      oldLine = Number(hunk[1]);
      newLine = Number(hunk[2]);
      lines.push({ kind: "hunk", text: raw, oldLine: null, newLine: null });
      continue;
    }
    if (raw.startsWith("diff --git")) {
      inHunk = false;
    }
    // Inside a hunk, `--- text` is a removed line whose text starts with
    // `-- `, not a file header.
    if (
      !inHunk &&
      (raw.startsWith("diff --git") ||
      raw.startsWith("diff ") ||
      raw.startsWith("index ") ||
      raw.startsWith("--- ") ||
      raw.startsWith("+++ ") ||
      raw.startsWith("new file") ||
      raw.startsWith("deleted file") ||
      raw.startsWith("old mode") ||
      raw.startsWith("new mode") ||
      raw.startsWith("similarity") ||
      raw.startsWith("rename ") ||
      raw.startsWith("copy ") ||
      raw.startsWith("Binary files") ||
        raw.startsWith("commit ") ||
        raw.startsWith("Author:") ||
        raw.startsWith("Date:"))
    ) {
      lines.push({ kind: "meta", text: raw, oldLine: null, newLine: null });
      continue;
    }
    if (raw.startsWith("\\")) {
      lines.push({ kind: "meta", text: raw, oldLine: null, newLine: null });
      continue;
    }
    if (raw.startsWith("+")) {
      lines.push({ kind: "add", text: raw.slice(1), oldLine: null, newLine });
      newLine = newLine === null ? null : newLine + 1;
      continue;
    }
    if (raw.startsWith("-")) {
      lines.push({ kind: "remove", text: raw.slice(1), oldLine, newLine: null });
      oldLine = oldLine === null ? null : oldLine + 1;
      continue;
    }
    lines.push({
      kind: "context",
      text: raw.startsWith(" ") ? raw.slice(1) : raw,
      oldLine,
      newLine,
    });
    oldLine = oldLine === null ? null : oldLine + 1;
    newLine = newLine === null ? null : newLine + 1;
  }

  // The final newline of a diff leaves one empty context line at the end.
  while (
    lines.length > 0 &&
    lines[lines.length - 1].kind === "context" &&
    lines[lines.length - 1].text === ""
  ) {
    lines.pop();
  }
  return lines;
}

export interface GitDiffFileSection {
  path: string;
  text: string;
}

/**
 * Split one workspace diff into one section per file, so the review view can
 * give every file its own header and index entry.
 */
export function splitDiffByFile(text: string): GitDiffFileSection[] {
  const sections: GitDiffFileSection[] = [];
  let current: string[] = [];
  let path = "";
  const flush = () => {
    if (path && current.length > 0) {
      sections.push({ path, text: current.join("\n") });
    }
  };
  for (const line of text.replace(/\r\n/g, "\n").split("\n")) {
    if (line.startsWith("diff --git ")) {
      flush();
      current = [line];
      path = diffHeaderPath(line);
    } else if (current.length > 0) {
      current.push(line);
    }
  }
  flush();
  return sections;
}

/**
 * First-paint line budget for the review view. Every file gets an equal share,
 * capped per file, so a workspace with many changes cannot mount thousands of
 * rows at once. Each file keeps its Show more button, so nothing is lost.
 */
export function diffLineBudget(
  files: number,
  budget = 800,
  perFile = 300,
): number {
  if (files <= 0) return 0;
  return Math.min(perFile, Math.floor(budget / files));
}

export type GitReviewGroup = "staged" | "unstaged" | "untracked";

export interface GitReviewSection extends GitDiffFileSection {
  group: GitReviewGroup;
  stats: GitDiffStats;
}

/** Build the review's per-file sections from one workspace read. */
export function buildReviewSections(diff: {
  staged: string;
  unstaged: string;
  untracked: string;
}): GitReviewSection[] {
  const groups: Array<[GitReviewGroup, string]> = [
    ["staged", diff.staged],
    ["unstaged", diff.unstaged],
    ["untracked", diff.untracked],
  ];
  return groups.flatMap(([group, text]) =>
    splitDiffByFile(text).map((section) => ({
      ...section,
      group,
      stats: gitDiffStats(section.text),
    })),
  );
}

function diffHeaderPath(line: string): string {
  const rest = line.replace("diff --git ", "");
  // A path with a space is quoted, e.g. `diff --git "a/x y" "b/x y"`.
  const quoted = /^"(.*)" "(.*)"$/.exec(rest);
  if (quoted) return quoted[2].replace(/^b\//, "");
  const match = / b\/(.+)$/.exec(rest);
  return match ? match[1] : rest;
}

export function gitDiffStats(text: string): GitDiffStats {
  let added = 0;
  let removed = 0;
  let inHunk = false;
  for (const line of text.split("\n")) {
    if (line.startsWith("@@")) {
      inHunk = true;
      continue;
    }
    if (line.startsWith("diff --git")) {
      inHunk = false;
      continue;
    }
    if (!inHunk) continue;
    if (line.startsWith("+")) added += 1;
    else if (line.startsWith("-")) removed += 1;
  }
  return { added, removed };
}

/**
 * Build the text the "Send Diff to Chat" button appends to the composer. The
 * message names the branch and caps the payload so a huge diff cannot consume
 * the whole context window.
 */
export function buildDiffAttachment(options: {
  branch: string | null;
  staged: string;
  unstaged: string;
  /** All-added diffs for new files that are not in the index yet. */
  untracked?: string;
}): string {
  const sections: string[] = [];
  if (options.staged.trim()) {
    sections.push(`### Staged\n\n\`\`\`diff\n${options.staged.trim()}\n\`\`\``);
  }
  if (options.unstaged.trim()) {
    sections.push(`### Unstaged\n\n\`\`\`diff\n${options.unstaged.trim()}\n\`\`\``);
  }
  if (options.untracked?.trim()) {
    sections.push(
      `### Untracked (new files)\n\n\`\`\`diff\n${options.untracked.trim()}\n\`\`\``,
    );
  }
  if (sections.length === 0) return "";
  const branch = options.branch ? ` on ${options.branch}` : "";
  const header = `Git diff${branch} for this workspace:`;
  const body = `${header}\n\n${sections.join("\n\n")}`;
  if (body.length <= MAX_DIFF_ATTACHMENT_CHARS) return body;
  return `${body.slice(0, MAX_DIFF_ATTACHMENT_CHARS)}\n\n… diff truncated. Ask for one file to see the rest.\n`;
}

/** Whether the Commit button may run, and why not when it may not. */
export function gitCommitState(
  report: GitStatusReport | null,
  message: string,
): { ready: boolean; reason: string } {
  if (!report?.is_repo) {
    return { ready: false, reason: "This folder is not a Git repository." };
  }
  if (!message.trim()) {
    return { ready: false, reason: "Write a commit message first." };
  }
  if (report.staged.length === 0) {
    return { ready: false, reason: "Stage at least one change first." };
  }
  return { ready: true, reason: "" };
}

// ---------------------------------------------------------------------------
// Refresh signal
// ---------------------------------------------------------------------------

type GitChangeListener = () => void;

const listeners = new Set<GitChangeListener>();

/**
 * Ask every mounted Git view to re-read the working tree. Chat undo and the
 * `agent:done` event both call this so the pill never shows a stale count.
 */
export function notifyGitChanged(): void {
  for (const listener of listeners) listener();
}

export function subscribeGitChanged(listener: GitChangeListener): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}
