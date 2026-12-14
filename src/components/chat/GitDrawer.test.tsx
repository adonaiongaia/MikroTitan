import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import type { GitStatusReport } from "../../types";
import { GitBadge, GitDrawer } from "./GitDrawer";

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

function renderDrawer(
  reportValue: GitStatusReport | null,
  engineReady = true,
): string {
  return renderToStaticMarkup(
    <GitDrawer
      open
      onClose={() => undefined}
      workspaceRoot="/tmp/workspace"
      report={reportValue}
      branches={null}
      loading={false}
      error={null}
      onRefresh={() => Promise.resolve()}
      onSendDiff={() => undefined}
      engineReady={engineReady}
    />,
  );
}

describe("GitBadge", () => {
  it("shows the branch and the changed-file count", () => {
    const html = renderToStaticMarkup(
      <GitBadge branch="main" changes={3} onClick={() => undefined} />,
    );
    expect(html).toContain("main");
    expect(html).toContain("•");
    expect(html).toContain(">3<");
    expect(html).toContain("Open Git changes");
  });
});

describe("GitDrawer", () => {
  it("explains when Git is not installed", () => {
    const html = renderDrawer(report({ git_available: false, is_repo: false }));
    expect(html).toContain("Git is not installed");
    expect(html).not.toContain("Staged Changes");
  });

  it("explains when the workspace is not a repository", () => {
    const html = renderDrawer(report({ is_repo: false }));
    expect(html).toContain("Not a Git repository");
    expect(html).toContain("/tmp/workspace");
  });

  it("shows the clean state for a repository without changes", () => {
    const html = renderDrawer(report());
    expect(html).toContain("Staged Changes");
    expect(html).toContain("Untracked Files");
    expect(html).toContain("The working tree is clean");
  });

  it("groups staged and unstaged rows with their actions", () => {
    const html = renderDrawer(
      report({
        staged: [{ path: "src/app.ts", status: "M", original_path: null }],
        unstaged: [
          { path: "src/lib.rs", status: "M", original_path: null },
          {
            path: "src/new.ts",
            status: "R",
            original_path: "src/old.ts",
          },
        ],
        untracked: ["notes.txt"],
      }),
    );
    expect(html).toContain("src/app.ts");
    expect(html).toContain("src/lib.rs");
    expect(html).toContain("notes.txt");
    expect(html).toContain("← src/old.ts");
    expect(html).toContain("Unstage all");
    expect(html).toContain("Stage all");
    expect(html).toContain("Unstage src/app.ts");
    expect(html).toContain("Discard changes in src/lib.rs");
    expect(html).toContain("Stage notes.txt");
    expect(html).toContain("Discard untracked file notes.txt");
    // A clean tree offers no commit; a staged change still needs a message.
    expect(html).toContain("Write a commit message first.");
    expect(html).not.toContain("Commit covers the whole repository index");
  });

  it("says when a subfolder commit covers the whole index", () => {
    const html = renderDrawer(report({ is_subfolder: true }));
    expect(html).toContain("This workspace is a subfolder of the repository.");
    expect(html).toContain("Commit covers the whole repository index.");
  });

  it("hides the discard action for an untracked folder", () => {
    const html = renderDrawer(
      report({ untracked: ["drafts/", "notes.txt"] }),
    );
    expect(html).toContain("drafts/");
    expect(html).toContain("Stage drafts/");
    expect(html).not.toContain("Discard untracked file drafts/");
    expect(html).toContain("Discard untracked file notes.txt");
  });

  it("hides the branch selector outside a repository", () => {
    const html = renderDrawer(report({ is_repo: false }));
    expect(html).not.toContain("Switch branch");
  });

  it("shows the last commit and its undo action", () => {
    const html = renderDrawer(
      report({
        last_commit: {
          hash: "abc1234",
          subject: "feat: add the drawer",
          author: "Chris",
          relative_date: "2 hours ago",
        },
      }),
    );
    expect(html).toContain("abc1234");
    expect(html).toContain("feat: add the drawer");
    expect(html).toContain("Undo the last commit and keep its changes staged");
  });

  it("explains why AI Generate is disabled without an engine", () => {
    const html = renderDrawer(report(), false);
    expect(html).toContain("Start the engine to draft a message.");
  });
});
