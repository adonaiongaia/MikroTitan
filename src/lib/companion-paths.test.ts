import { describe, expect, it } from "vitest";

import { isPathInRepoFolder } from "./companion-paths";

const root = "/home/chris/.local/share/dev.mikrotitan.studio/models";
const repo = "Chungulus/Qwen4-35B-A3B-Uncensored-MTP-GGUF";
const head = "mtp-Qwen4-35B-A3B-Uncensored-Q8_0.gguf";

describe("isPathInRepoFolder", () => {
  it("accepts a companion inside its repository folder", () => {
    expect(isPathInRepoFolder(`${root}/${repo}/${head}`, repo, head)).toBe(true);
  });

  it("rejects a same-named file in another repository", () => {
    // Same publisher, different repository.
    expect(
      isPathInRepoFolder(`${root}/Chungulus/Other-GGUF/${head}`, repo, head),
    ).toBe(false);
    // Different publisher, same repository name.
    expect(
      isPathInRepoFolder(`${root}/Someone/Qwen4-35B-A3B-Uncensored-MTP-GGUF/${head}`, repo, head),
    ).toBe(false);
  });

  it("accepts the same repository mirrored into another folder", () => {
    expect(isPathInRepoFolder(`${root}/mirror/${repo}/${head}`, repo, head)).toBe(
      true,
    );
  });

  it("rejects a same-named file at the models root", () => {
    expect(isPathInRepoFolder(`${root}/${head}`, repo, head)).toBe(false);
  });

  it("matches a repo-relative path that includes subfolders", () => {
    expect(
      isPathInRepoFolder(`${root}/${repo}/heads/${head}`, repo, `heads/${head}`),
    ).toBe(true);
  });

  it("normalizes Windows separators", () => {
    const windows = `C:\\models\\Chungulus\\Qwen4-35B-A3B-Uncensored-MTP-GGUF\\${head}`;
    expect(isPathInRepoFolder(windows, repo, head)).toBe(true);
  });

  it("does not match a folder whose name merely ends with the repo path", () => {
    expect(
      isPathInRepoFolder(`${root}/Not-${repo}/${head}`, repo, head),
    ).toBe(false);
  });

  it("rejects empty repository or file input", () => {
    expect(isPathInRepoFolder(`${root}/${repo}/${head}`, "", head)).toBe(false);
    expect(isPathInRepoFolder(`${root}/${repo}/${head}`, repo, "")).toBe(false);
  });
});
