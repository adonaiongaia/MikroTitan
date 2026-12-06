import { beforeEach, describe, expect, it, vi } from "vitest";

import type { Persona } from "../types";

// The hook only needs a store and stable callbacks; mocking both lets the test
// drive it directly instead of mounting a component in a DOM environment.
const store = vi.hoisted(() => {
  const state = { value: [] as unknown[] };
  return {
    state,
    set(next: unknown[] | ((previous: unknown[]) => unknown[])) {
      state.value =
        typeof next === "function" ? next(state.value) : next;
    },
  };
});

vi.mock("react", () => ({
  useCallback: (callback: unknown) => callback,
}));

vi.mock("./usePersistentState", () => ({
  usePersistentState: () => [store.state.value, store.set],
}));

const { usePersonas } = await import("./usePersonas");

function persona(overrides: Partial<Persona> = {}): Persona {
  return {
    id: "persona-1",
    name: "Reviewer",
    prompt: "Review the diff.",
    ...overrides,
  };
}

beforeEach(() => {
  store.state.value = [];
});

describe("usePersonas", () => {
  it("drops malformed entries read from storage", () => {
    store.state.value = [
      persona(),
      { id: 7, name: "bad id", prompt: "x" },
      { id: "persona-2", name: "blank prompt", prompt: "   " },
      { id: "persona-3", prompt: "missing a name" },
      null,
      "not a persona",
    ];

    expect(usePersonas().personas).toEqual([persona()]);
  });

  it("adds a trimmed persona and rejects an empty prompt", () => {
    const { add } = usePersonas();

    const created = add("  Reviewer  ", "  Review the diff.  ");

    expect(created).toMatchObject({
      name: "Reviewer",
      prompt: "Review the diff.",
    });
    expect(created?.id).toMatch(/^persona-/);
    expect(store.state.value).toEqual([created]);

    expect(add("Ignored", "   ")).toBeNull();
    expect(store.state.value).toEqual([created]);
  });

  it("names a persona with no name", () => {
    const created = usePersonas().add("   ", "Review the diff.");

    expect(created?.name).toBe("Untitled persona");
  });

  it("edits one persona in place and leaves the others alone", () => {
    const first = persona({ id: "persona-1", name: "First" });
    const second = persona({ id: "persona-2", name: "Second" });
    store.state.value = [first, second];

    const updated = usePersonas().update(
      "persona-2",
      "  Second pass  ",
      "  Check the tests.  ",
    );

    expect(updated).toEqual({
      id: "persona-2",
      name: "Second pass",
      prompt: "Check the tests.",
    });
    expect(store.state.value).toEqual([first, updated]);
  });

  it("refuses to edit an unknown persona or blank the prompt", () => {
    const existing = persona();
    store.state.value = [existing];

    expect(usePersonas().update("missing", "Name", "Prompt")).toBeNull();
    expect(usePersonas().update("persona-1", "Name", "   ")).toBeNull();
    expect(store.state.value).toEqual([existing]);
  });

  it("deletes only the requested persona", () => {
    const kept = persona({ id: "persona-1" });
    store.state.value = [kept, persona({ id: "persona-2" })];

    usePersonas().remove("persona-2");

    expect(store.state.value).toEqual([kept]);
  });

  it("sanitizes the stored list again when deleting", () => {
    store.state.value = [persona(), { id: "broken" }, null];

    usePersonas().remove("persona-1");

    expect(store.state.value).toEqual([]);
  });
});
