// @vitest-environment jsdom
import type { ReactNode } from "react";
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { resolveShortcut, shortcutLabel } from "../../lib/shortcuts";
import type { SymbolEntry } from "../../types";
import { SymbolsBadge, SymbolsDrawer } from "./SymbolsDrawer";

const apiMocks = vi.hoisted(() => ({
  symbolsSearch: vi.fn(),
  symbolsFileOutline: vi.fn(),
  symbolsIndexWorkspace: vi.fn(),
}));

vi.mock("../../lib/api", () => ({
  api: {
    symbolsSearch: (...args: unknown[]) => apiMocks.symbolsSearch(...args),
    symbolsFileOutline: (...args: unknown[]) =>
      apiMocks.symbolsFileOutline(...args),
    symbolsIndexWorkspace: (...args: unknown[]) =>
      apiMocks.symbolsIndexWorkspace(...args),
  },
}));

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT =
  true;

function entry(overrides: Partial<SymbolEntry> = {}): SymbolEntry {
  return {
    name: "run",
    qualified_name: "run",
    kind: "function",
    file_path: "src/lib.rs",
    start_line: 1,
    end_line: 3,
    signature: "pub fn run()",
    doc_comment: null,
    ...overrides,
  };
}

const serveEntry = entry({
  name: "serve",
  qualified_name: "serve",
  start_line: 10,
  end_line: 20,
  signature: "pub fn serve()",
  doc_comment: "Start the local server.",
});

let root: Root | null = null;
let container: HTMLDivElement;

async function flush(): Promise<void> {
  await act(async () => {
    await Promise.resolve();
    await Promise.resolve();
  });
}

async function advance(ms: number): Promise<void> {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms);
  });
  await flush();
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

function text(): string {
  return container.textContent ?? "";
}

function button(label: string): HTMLButtonElement {
  const match = Array.from(container.querySelectorAll("button")).find((node) =>
    (node.textContent ?? "").includes(label),
  );
  if (!match) throw new Error(`No button with label "${label}"`);
  return match as HTMLButtonElement;
}

function buttonByLabel(label: string): HTMLButtonElement {
  const match = container.querySelector(`button[aria-label="${label}"]`);
  if (!match) throw new Error(`No button with aria-label "${label}"`);
  return match as HTMLButtonElement;
}

async function click(target: HTMLElement): Promise<void> {
  await act(async () => {
    target.dispatchEvent(new MouseEvent("click", { bubbles: true }));
  });
  await flush();
}

async function setInput(
  input: HTMLInputElement,
  value: string,
): Promise<void> {
  const setter = Object.getOwnPropertyDescriptor(
    HTMLInputElement.prototype,
    "value",
  )?.set;
  await act(async () => {
    setter?.call(input, value);
    input.dispatchEvent(new Event("input", { bubbles: true }));
  });
  await flush();
}

async function setSelect(
  select: HTMLSelectElement,
  value: string,
): Promise<void> {
  await act(async () => {
    select.value = value;
    select.dispatchEvent(new Event("change", { bubbles: true }));
  });
  await flush();
}

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
  apiMocks.symbolsSearch.mockReset();
  apiMocks.symbolsFileOutline.mockReset();
  apiMocks.symbolsIndexWorkspace.mockReset();
});

afterEach(async () => {
  if (root) {
    await act(async () => {
      root?.unmount();
    });
    root = null;
  }
  container?.remove();
  vi.useRealTimers();
});

describe("SymbolsBadge", () => {
  it("shows the index count, shortcut tooltip and handles clicks", async () => {
    const onClick = vi.fn();
    await mount(
      <SymbolsBadge count={12} indexing={false} onClick={onClick} />,
    );
    expect(text()).toContain("Symbols");
    expect(text()).toContain("12");
    const pill = buttonByLabel("Symbols · 12 indexed");
    expect(pill.title).toBe(
      `Open symbol search (${shortcutLabel("symbol-search")})`,
    );
    await click(pill);
    expect(onClick).toHaveBeenCalledTimes(1);
  });

  it("shows indexing progress instead of the last count", async () => {
    await mount(<SymbolsBadge count={12} indexing onClick={() => undefined} />);
    expect(text()).toContain("Symbols");
    expect(text()).toContain("…");
    expect(text()).not.toContain("12");
    expect(buttonByLabel("Indexing workspace symbols")).toBeTruthy();
  });
});

describe("SymbolsDrawer search", () => {
  it("renders nothing while closed and does not search", async () => {
    await mount(
      <SymbolsDrawer
        open={false}
        onClose={() => undefined}
        workspaceRoot="/tmp/workspace"
        onInsert={() => undefined}
      />,
    );
    expect(container.innerHTML).toBe("");
    await advance(200);
    expect(apiMocks.symbolsSearch).not.toHaveBeenCalled();
  });

  it("loads results, previews a symbol and inserts its reference", async () => {
    apiMocks.symbolsSearch.mockResolvedValue([entry(), serveEntry]);
    const onInsert = vi.fn();
    await mount(
      <SymbolsDrawer
        open
        onClose={() => undefined}
        workspaceRoot="/tmp/workspace"
        onInsert={onInsert}
      />,
    );
    expect(text()).toContain("Searching symbols…");
    await advance(120);
    expect(apiMocks.symbolsSearch).toHaveBeenCalledWith(
      "/tmp/workspace",
      "",
      undefined,
      80,
    );
    expect(text()).toContain("serve");
    expect(text()).toContain("src/lib.rs:10-20");
    expect(text()).not.toContain("Insert @");

    await click(button("serve"));
    expect(text()).toContain("Start the local server.");
    const insert = button("Insert @src/lib.rs:10-20");
    expect(insert.title).toBe("@src/lib.rs:10-20");
    await click(insert);
    expect(onInsert).toHaveBeenCalledWith(serveEntry);
  });

  it("clears the preview on query or kind changes and sends the filter", async () => {
    apiMocks.symbolsSearch
      .mockResolvedValueOnce([entry(), serveEntry])
      .mockResolvedValueOnce([])
      .mockResolvedValueOnce([
        entry({
          name: "only_fn",
          qualified_name: "only_fn",
          signature: "pub fn only_fn()",
        }),
      ]);
    await mount(
      <SymbolsDrawer
        open
        onClose={() => undefined}
        workspaceRoot="/tmp/workspace"
        onInsert={() => undefined}
      />,
    );
    await advance(120);
    await click(button("serve"));
    expect(text()).toContain("Insert @src/lib.rs:10-20");

    const search = container.querySelector(
      'input[aria-label="Search workspace symbols"]',
    ) as HTMLInputElement;
    await setInput(search, "serve");
    expect(text()).not.toContain("Insert @src/lib.rs:10-20");
    await advance(120);
    expect(apiMocks.symbolsSearch).toHaveBeenLastCalledWith(
      "/tmp/workspace",
      "serve",
      undefined,
      80,
    );
    expect(text()).toContain("No symbols match “serve”.");

    const kind = container.querySelector(
      'select[aria-label="Symbol kind filter"]',
    ) as HTMLSelectElement;
    await setSelect(kind, "function");
    await advance(120);
    expect(apiMocks.symbolsSearch).toHaveBeenLastCalledWith(
      "/tmp/workspace",
      "serve",
      "function",
      80,
    );
    expect(text()).toContain("only_fn");
  });

  it("reloads search results when the index refreshes", async () => {
    apiMocks.symbolsSearch
      .mockResolvedValueOnce([entry()])
      .mockResolvedValueOnce([
        entry({
          name: "fresh",
          qualified_name: "fresh",
          signature: "pub fn fresh()",
        }),
      ]);
    const props = {
      open: true,
      onClose: () => undefined,
      workspaceRoot: "/tmp/workspace",
      onInsert: () => undefined,
    };
    await mount(<SymbolsDrawer {...props} indexVersion={0} />);
    await advance(120);
    expect(text()).toContain("run");
    expect(text()).not.toContain("fresh");

    await act(async () => {
      root?.render(<SymbolsDrawer {...props} indexVersion={1} />);
    });
    await flush();
    await advance(120);
    expect(apiMocks.symbolsSearch).toHaveBeenCalledTimes(2);
    expect(text()).toContain("fresh");
    expect(text()).not.toContain("run");
  });

  it("shows search errors", async () => {
    apiMocks.symbolsSearch.mockRejectedValue(new Error("workspace is gone"));
    await mount(
      <SymbolsDrawer
        open
        onClose={() => undefined}
        workspaceRoot="/tmp/workspace"
        onInsert={() => undefined}
      />,
    );
    await advance(120);
    expect(text()).toContain("workspace is gone");
  });
});

describe("SymbolsDrawer outline", () => {
  it("loads an outline and clears it when the file path is cleared", async () => {
    const helper = entry({
      name: "helper",
      qualified_name: "helper",
      start_line: 8,
      end_line: 9,
      signature: "fn helper()",
    });
    apiMocks.symbolsSearch.mockResolvedValue([entry()]);
    apiMocks.symbolsFileOutline.mockResolvedValue([entry(), helper]);
    await mount(
      <SymbolsDrawer
        open
        onClose={() => undefined}
        workspaceRoot="/tmp/workspace"
        onInsert={() => undefined}
      />,
    );
    await advance(120);
    await click(button("Outline"));
    expect(apiMocks.symbolsFileOutline).toHaveBeenCalledWith(
      "/tmp/workspace",
      "src/lib.rs",
    );
    expect(text()).toContain("helper");

    const pathInput = container.querySelector(
      'input[aria-label="File path for outline"]',
    ) as HTMLInputElement;
    await setInput(pathInput, "");
    expect(text()).not.toContain("helper");
    expect(text()).toContain("Choose a workspace file to show its outline.");
  });

  it("reloads the outline when the index refreshes", async () => {
    const helper = entry({
      name: "helper",
      qualified_name: "helper",
      start_line: 8,
      end_line: 9,
      signature: "fn helper()",
    });
    apiMocks.symbolsSearch.mockResolvedValue([entry()]);
    apiMocks.symbolsFileOutline
      .mockResolvedValueOnce([entry()])
      .mockResolvedValueOnce([entry(), helper]);
    const props = {
      open: true,
      onClose: () => undefined,
      workspaceRoot: "/tmp/workspace",
      onInsert: () => undefined,
    };
    await mount(<SymbolsDrawer {...props} indexVersion={0} />);
    await advance(120);
    await click(button("Outline"));
    expect(text()).not.toContain("helper");

    await act(async () => {
      root?.render(<SymbolsDrawer {...props} indexVersion={1} />);
    });
    await flush();
    expect(apiMocks.symbolsFileOutline).toHaveBeenCalledTimes(2);
    expect(text()).toContain("helper");
  });

  it("shows a refresh failure on the outline tab", async () => {
    apiMocks.symbolsSearch.mockResolvedValue([entry()]);
    apiMocks.symbolsFileOutline.mockResolvedValue([entry()]);
    apiMocks.symbolsIndexWorkspace.mockRejectedValue(new Error("disk full"));
    await mount(
      <SymbolsDrawer
        open
        onClose={() => undefined}
        workspaceRoot="/tmp/workspace"
        onInsert={() => undefined}
      />,
    );
    await advance(120);
    await click(button("Outline"));
    await click(buttonByLabel("Refresh symbol index"));
    expect(apiMocks.symbolsIndexWorkspace).toHaveBeenCalledWith(
      "/tmp/workspace",
      false,
    );
    expect(text()).toContain("disk full");
  });

  it("reindexes on refresh and reloads the search", async () => {
    apiMocks.symbolsSearch.mockResolvedValue([entry()]);
    apiMocks.symbolsIndexWorkspace.mockResolvedValue({
      workspace_root: "/tmp/workspace",
      files_total: 1,
      files_indexed: 1,
      files_unchanged: 0,
      files_removed: 0,
      symbol_count: 1,
      elapsed_ms: 1,
      from_cache: false,
    });
    await mount(
      <SymbolsDrawer
        open
        onClose={() => undefined}
        workspaceRoot="/tmp/workspace"
        onInsert={() => undefined}
      />,
    );
    await advance(120);
    expect(apiMocks.symbolsSearch).toHaveBeenCalledTimes(1);
    await click(buttonByLabel("Refresh symbol index"));
    await advance(120);
    expect(apiMocks.symbolsSearch).toHaveBeenCalledTimes(2);
  });
});

describe("symbol search shortcut", () => {
  it("binds Mod+Shift+O and works inside text fields", () => {
    const event = new KeyboardEvent("keydown", {
      key: "o",
      ctrlKey: true,
      shiftKey: true,
    });
    expect(resolveShortcut(event, false, true)?.id).toBe("symbol-search");
  });
});
