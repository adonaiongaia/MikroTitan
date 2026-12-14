import { describe, expect, it } from "vitest";

import type { GitStatusReport } from "../types";
import {
  buildDiffAttachment,
  buildReviewSections,
  diffLineBudget,
  gitBranchLabel,
  gitChangeCount,
  gitCommitState,
  gitDiffStats,
  gitStatusLabel,
  MAX_DIFF_ATTACHMENT_CHARS,
  parseUnifiedDiff,
  splitDiffByFile,
} from "./git";

function report(overrides: Partial<GitStatusReport> = {}): GitStatusReport {
  return {
    git_available: true,
    is_repo: true,
    branch: "main",
    ahead: 0,
    behind: 0,
    staged: [],
    unstaged: [],
    untracked: [],
    last_commit: null,
    is_subfolder: false,
    ...overrides,
  };
}

const DIFF = [
  "diff --git a/src/app.ts b/src/app.ts",
  "index 1111111..2222222 100644",
  "--- a/src/app.ts",
  "+++ b/src/app.ts",
  "@@ -1,3 +1,4 @@",
  " const a = 1;",
  "-const b = 2;",
  "+const b = 3;",
  "+const c = 4;",
  " ",
  "",
].join("\n");

describe("parseUnifiedDiff", () => {
  it("classifies headers, hunks and changes", () => {
    const lines = parseUnifiedDiff(DIFF);
    expect(lines.map((line) => line.kind)).toEqual([
      "meta",
      "meta",
      "meta",
      "meta",
      "hunk",
      "context",
      "remove",
      "add",
      "add",
    ]);
    expect(lines[5]).toMatchObject({ text: "const a = 1;", oldLine: 1, newLine: 1 });
    expect(lines[6]).toMatchObject({ text: "const b = 2;", oldLine: 2, newLine: null });
    expect(lines[7]).toMatchObject({ text: "const b = 3;", oldLine: null, newLine: 2 });
  });

  it("returns no lines for an empty diff", () => {
    expect(parseUnifiedDiff("")).toEqual([]);
  });
});

describe("gitDiffStats", () => {
  it("counts changes and ignores file headers", () => {
    expect(gitDiffStats(DIFF)).toEqual({ added: 2, removed: 1 });
    expect(gitDiffStats("")).toEqual({ added: 0, removed: 0 });
  });
});

describe("gitChangeCount", () => {
  it("adds every group", () => {
    expect(gitChangeCount(null)).toBe(0);
    expect(gitChangeCount(report({ is_repo: false, untracked: ["a"] }))).toBe(0);
    expect(
      gitChangeCount(
        report({
          staged: [{ path: "a", status: "M", original_path: null }],
          unstaged: [{ path: "b", status: "M", original_path: null }],
          untracked: ["c"],
        }),
      ),
    ).toBe(3);
  });

  it("counts a file that is staged and edited again once", () => {
    expect(
      gitChangeCount(
        report({
          staged: [{ path: "src/app.ts", status: "M", original_path: null }],
          unstaged: [{ path: "src/app.ts", status: "M", original_path: null }],
        }),
      ),
    ).toBe(1);
  });
});

describe("gitBranchLabel", () => {
  it("falls back to detached and then to empty", () => {
    expect(gitBranchLabel(report(), null)).toBe("main");
    expect(
      gitBranchLabel(report({ branch: null }), {
        detached: true,
        branches: [],
      }),
    ).toBe("detached");
    expect(gitBranchLabel(null, null)).toBe("");
  });
});

describe("gitStatusLabel", () => {
  it("maps porcelain codes", () => {
    expect(gitStatusLabel("M")).toBe("modified");
    expect(gitStatusLabel("R")).toBe("renamed");
    expect(gitStatusLabel("Z")).toBe("changed");
  });
});

describe("gitCommitState", () => {
  it("requires a repository, a message and a staged change", () => {
    expect(gitCommitState(null, "feat: x").ready).toBe(false);
    expect(gitCommitState(report(), "").reason).toContain("message");
    expect(gitCommitState(report(), "feat: x").reason).toContain("Stage");

    const staged = report({
      staged: [{ path: "src/app.ts", status: "M", original_path: null }],
    });
    expect(gitCommitState(staged, "feat: add git")).toEqual({
      ready: true,
      reason: "",
    });
  });
});

describe("buildDiffAttachment", () => {
  it("labels the branch and each group", () => {
    const text = buildDiffAttachment({
      branch: "main",
      staged: DIFF,
      unstaged: "",
    });
    expect(text).toContain("Git diff on main for this workspace:");
    expect(text).toContain("### Staged");
    expect(text).not.toContain("### Unstaged");
    expect(text).toContain("```diff");
  });

  it("adds a section for untracked files", () => {
    const text = buildDiffAttachment({
      branch: "main",
      staged: "",
      unstaged: "",
      untracked: DIFF,
    });
    expect(text).toContain("### Untracked (new files)");
    expect(text).toContain("diff --git a/src/app.ts b/src/app.ts");
  });

  it("returns nothing when every group is empty", () => {
    expect(
      buildDiffAttachment({ branch: "main", staged: "", unstaged: "  " }),
    ).toBe("");
    expect(
      buildDiffAttachment({
        branch: "main",
        staged: "",
        unstaged: "",
        untracked: " \n ",
      }),
    ).toBe("");
  });

  it("caps a very large diff", () => {
    const text = buildDiffAttachment({
      branch: null,
      staged: `+${"x".repeat(MAX_DIFF_ATTACHMENT_CHARS + 500)}`,
      unstaged: "",
    });
    expect(text.length).toBeLessThan(MAX_DIFF_ATTACHMENT_CHARS + 200);
    expect(text).toContain("diff truncated");
  });
});

describe("splitDiffByFile", () => {
  it("gives every file its own section", () => {
    const sections = splitDiffByFile(
      [
        "diff --git a/src/a.ts b/src/a.ts",
        "--- a/src/a.ts",
        "+++ b/src/a.ts",
        "@@ -1 +1 @@",
        "-one",
        "+two",
        "diff --git a/src/b.ts b/src/b.ts",
        "--- a/src/b.ts",
        "+++ b/src/b.ts",
        "@@ -1 +1 @@",
        "-three",
        "+four",
      ].join("\n"),
    );
    expect(sections.map((section) => section.path)).toEqual([
      "src/a.ts",
      "src/b.ts",
    ]);
    expect(sections[0].text).toContain("+two");
    expect(sections[0].text).not.toContain("+four");
    expect(sections[1].text).toContain("+four");
  });

  it("returns no sections for an empty diff", () => {
    expect(splitDiffByFile("")).toEqual([]);
  });

  it("reads a quoted path with a space", () => {
    const sections = splitDiffByFile(
      [
        'diff --git "a/x y" "b/x y"',
        "--- a/x y",
        "+++ b/x y",
        "@@ -1 +1 @@",
        "-a",
        "+b",
      ].join("\n"),
    );
    expect(sections).toHaveLength(1);
    expect(sections[0].path).toBe("x y");
  });
});

describe("diff lines that start with dashes or pluses", () => {
  const diff = [
    "diff --git a/x b/x",
    "--- a/x",
    "+++ b/x",
    "@@ -1,2 +1,2 @@",
    " keep",
    "--- removed starts with dashes",
    "+++ added starts with pluses",
  ].join("\n");

  it("treats a leading --- inside a hunk as a removal", () => {
    const removed = parseUnifiedDiff(diff).find(
      (line) => line.kind === "remove",
    );
    expect(removed?.text).toBe("-- removed starts with dashes");
  });

  it("counts those lines in the stats", () => {
    expect(gitDiffStats(diff)).toEqual({ added: 1, removed: 1 });
  });
});

describe("buildReviewSections", () => {
  it("labels every group and counts its lines", () => {
    const untracked = [
      "diff --git a/new.txt b/new.txt",
      "new file mode 100644",
      "--- /dev/null",
      "+++ b/new.txt",
      "@@ -0,0 +1,1 @@",
      "+new",
    ].join("\n");
    const sections = buildReviewSections({
      staged: DIFF,
      unstaged: "",
      untracked,
    });
    expect(sections.map((section) => [section.path, section.group])).toEqual([
      ["src/app.ts", "staged"],
      ["new.txt", "untracked"],
    ]);
    expect(sections[1].stats).toEqual({ added: 1, removed: 0 });
  });
});

describe("diffLineBudget", () => {
  it("gives every file a fair share", () => {
    expect(diffLineBudget(4)).toBe(200);
    expect(diffLineBudget(40)).toBe(20);
  });

  it("never exceeds the per-file page", () => {
    expect(diffLineBudget(1)).toBe(300);
  });

  it("keeps the first-paint total under the shared budget", () => {
    for (const files of [1, 2, 3, 7, 16, 40, 100]) {
      expect(diffLineBudget(files) * files).toBeLessThanOrEqual(800);
    }
  });

  it("returns zero when there is nothing to show", () => {
    expect(diffLineBudget(0)).toBe(0);
  });
});
