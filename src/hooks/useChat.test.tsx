// @vitest-environment jsdom
import { act, type ReactNode } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { ChatSession } from "../types";
import type { SendOptions } from "./useChat";
import { useChat } from "./useChat";

const apiMocks = vi.hoisted(() => ({
  chatSessionsList: vi.fn(),
  chatSessionSave: vi.fn(),
  streamChat: vi.fn(),
  cancelChat: vi.fn(),
}));

const eventState = vi.hoisted(() => ({
  handlers: new Map<string, Array<(event: { payload: unknown }) => void>>(),
  unlisteners: [] as Array<ReturnType<typeof vi.fn>>,
}));

const eventNames = vi.hoisted(
  () =>
    ({
      chatDelta: "chat://delta",
      chatDone: "chat://done",
      chatError: "chat://error",
      chatNotice: "chat://notice",
      chatRagSources: "chat://rag-sources",
      mcpActivity: "mcp://activity",
      chatToolApproval: "chat://tool-approval",
      agentPlan: "agent:plan",
      agentThought: "agent:thought",
      agentToolStart: "agent:tool_start",
      agentApprovalNeeded: "agent:approval_needed",
      agentToolResult: "agent:tool_result",
      agentContextCompacted: "agent:context_compacted",
      agentNotice: "agent:notice",
      agentError: "agent:error",
      agentDone: "agent:done",
    }) as const,
);

vi.mock("../lib/api", () => ({
  api: {
    chatSessionsList: (...args: unknown[]) =>
      apiMocks.chatSessionsList(...args),
    chatSessionSave: (...args: unknown[]) =>
      apiMocks.chatSessionSave(...args),
    streamChat: (...args: unknown[]) => apiMocks.streamChat(...args),
    cancelChat: (...args: unknown[]) => apiMocks.cancelChat(...args),
  },
  Events: eventNames,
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

type HookState = ReturnType<typeof useChat>;

const memoryStorage = new Map<string, string>();
Object.defineProperty(window, "localStorage", {
  configurable: true,
  value: {
    getItem: (key: string) => memoryStorage.get(key) ?? null,
    setItem: (key: string, value: string) => {
      memoryStorage.set(key, String(value));
    },
    removeItem: (key: string) => {
      memoryStorage.delete(key);
    },
    clear: () => {
      memoryStorage.clear();
    },
  },
});

let root: Root | null = null;
let container: HTMLDivElement;
let latest: HookState | null = null;

function Probe() {
  const state = useChat();
  latest = state;
  return (
    <div>{`${state.activeId}|${state.streamingSessionIds.join(",")}`}</div>
  );
}

function makeSession(id: string, title: string): ChatSession {
  return {
    id,
    title,
    created_at: 1,
    updated_at: 2,
    messages: [],
  };
}

const sendOptions: SendOptions = {
  systemPrompt: "You are a test assistant.",
  temperature: 0.7,
  topP: 0.95,
  topK: 40,
  minP: 0.05,
  repeatPenalty: 1.1,
  thinking: false,
  structuredOutput: false,
  contextPrefetch: 0,
  maxTokens: 256,
  contextWindow: 8192,
};

async function flush(): Promise<void> {
  for (let index = 0; index < 40; index += 1) {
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

async function startTurn(text: string): Promise<void> {
  await act(async () => {
    await latest?.send(text, sendOptions);
  });
  await flush();
}

beforeEach(() => {
  memoryStorage.clear();
  apiMocks.chatSessionsList.mockReset();
  apiMocks.chatSessionSave.mockReset();
  apiMocks.streamChat.mockReset();
  apiMocks.cancelChat.mockReset();
  apiMocks.chatSessionsList.mockResolvedValue([
    makeSession("chat-a", "Chat A"),
    makeSession("chat-b", "Chat B"),
  ]);
  apiMocks.chatSessionSave.mockResolvedValue(undefined);
  apiMocks.streamChat.mockResolvedValue(undefined);
  apiMocks.cancelChat.mockResolvedValue(undefined);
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

describe("useChat per-chat streams", () => {
  it("routes interleaved and out-of-order deltas to each chat without cross-talk", async () => {
    await mount(<Probe />);
    expect(latest?.activeId).toBe("chat-a");

    await startTurn("hello A");
    const requestA = apiMocks.streamChat.mock.calls.at(-1)?.[0] as {
      chat_id: string;
      request_id: string;
    };
    expect(requestA.chat_id).toBe("chat-a");

    // Switch away from Chat A while it is still generating, then send in B.
    await act(async () => {
      latest?.setActiveId("chat-b");
    });
    await flush();
    expect(latest?.streamStates["chat-a"]?.isStreaming).toBe(true);
    expect(latest?.streamingSessionIds).toEqual(["chat-a"]);
    expect(latest?.busy).toBe(false);

    await startTurn("hello B");
    const requestB = apiMocks.streamChat.mock.calls.at(-1)?.[0] as {
      chat_id: string;
      request_id: string;
    };
    expect(requestB.chat_id).toBe("chat-b");
    expect(latest?.streamingSessionIds).toEqual(["chat-a", "chat-b"]);
    expect(latest?.anyStreaming).toBe(true);
    expect(latest?.busy).toBe(true);

    // Deltas for the background chat and the viewed chat arrive interleaved.
    await emitEvent(eventNames.chatDelta, {
      chat_id: "chat-a",
      request_id: requestA.request_id,
      delta: "A1",
      reasoning: "",
    });
    await emitEvent(eventNames.chatDelta, {
      chat_id: "chat-b",
      request_id: requestB.request_id,
      delta: "B1",
      reasoning: "",
    });
    await emitEvent(eventNames.chatDelta, {
      chat_id: "chat-a",
      request_id: requestA.request_id,
      delta: "A2",
      reasoning: "",
    });
    await emitEvent(eventNames.chatDelta, {
      chat_id: "chat-b",
      request_id: requestB.request_id,
      delta: "B2",
      reasoning: "thought",
    });

    const sessionA = latest?.sessions.find((s) => s.id === "chat-a");
    const sessionB = latest?.sessions.find((s) => s.id === "chat-b");
    expect(sessionA?.messages.map((m) => m.content)).toEqual([
      "hello A",
      "A1A2",
    ]);
    expect(sessionB?.messages.map((m) => m.content)).toEqual([
      "hello B",
      "B1B2",
    ]);
    expect(sessionA?.messages.at(-1)?.reasoning).toBe("");
    expect(sessionB?.messages.at(-1)?.reasoning).toBe("thought");
    expect(latest?.streamStates["chat-a"]?.buffer).toBe("A1A2");
    expect(latest?.streamStates["chat-b"]?.buffer).toBe("B1B2");
    expect(latest?.streamStates["chat-a"]?.liveBytes).toBe(4);
    expect(latest?.streamStates["chat-b"]?.liveBytes).toBe(4);

    // Finishing the background chat flushes its own transcript to disk and
    // leaves the viewed chat's stream untouched.
    apiMocks.chatSessionSave.mockClear();
    await emitEvent(eventNames.chatDone, {
      chat_id: "chat-a",
      request_id: requestA.request_id,
      finish_reason: "stop",
      usage: { prompt_tokens: 3, completion_tokens: 4, total_tokens: 7 },
      elapsed_ms: 120,
      first_token_ms: 40,
      cancelled: false,
    });
    expect(apiMocks.chatSessionSave).toHaveBeenCalled();
    const saved = apiMocks.chatSessionSave.mock.calls.find(
      (call) => (call[0] as ChatSession).id === "chat-a",
    )?.[0] as ChatSession | undefined;
    expect(saved?.messages.at(-1)?.content).toBe("A1A2");
    expect(latest?.streamStates["chat-a"]?.isStreaming).toBe(false);
    expect(latest?.streamStates["chat-a"]?.usage?.total_tokens).toBe(7);
    expect(latest?.streamStates["chat-a"]?.elapsedMs).toBe(120);
    expect(latest?.streamStates["chat-b"]?.isStreaming).toBe(true);
    expect(latest?.streamingSessionIds).toEqual(["chat-b"]);
    expect(latest?.anyStreaming).toBe(true);
    expect(latest?.busy).toBe(true);

    await emitEvent(eventNames.chatDone, {
      chat_id: "chat-b",
      request_id: requestB.request_id,
      finish_reason: "stop",
      usage: null,
      elapsed_ms: 80,
      first_token_ms: null,
      cancelled: false,
    });
    expect(latest?.streamStates["chat-b"]?.isStreaming).toBe(false);
    expect(latest?.anyStreaming).toBe(false);
    expect(latest?.busy).toBe(false);
  });

  it("cancels only the viewed chat's request", async () => {
    await mount(<Probe />);
    await startTurn("hello A");
    const requestA = apiMocks.streamChat.mock.calls.at(-1)?.[0] as {
      chat_id: string;
      request_id: string;
    };

    await act(async () => {
      latest?.setActiveId("chat-b");
    });
    await flush();
    await startTurn("hello B");
    const requestB = apiMocks.streamChat.mock.calls.at(-1)?.[0] as {
      chat_id: string;
      request_id: string;
    };

    await act(async () => {
      await latest?.stop();
    });
    expect(apiMocks.cancelChat).toHaveBeenCalledTimes(1);
    expect(apiMocks.cancelChat).toHaveBeenCalledWith(
      requestB.request_id,
      "chat-b",
    );
    expect(latest?.streamStates["chat-a"]?.isStreaming).toBe(true);

    await emitEvent(eventNames.chatDone, {
      chat_id: "chat-b",
      request_id: requestB.request_id,
      finish_reason: "cancelled",
      usage: null,
      elapsed_ms: 10,
      first_token_ms: null,
      cancelled: true,
    });
    expect(latest?.streamStates["chat-b"]?.isStreaming).toBe(false);
    expect(latest?.streamStates["chat-a"]?.isStreaming).toBe(true);

    // Viewing A makes Stop cancel A, and A's request id is still its own.
    await act(async () => {
      latest?.setActiveId("chat-a");
    });
    await flush();
    await act(async () => {
      await latest?.stop();
    });
    expect(apiMocks.cancelChat).toHaveBeenCalledTimes(2);
    expect(apiMocks.cancelChat).toHaveBeenLastCalledWith(
      requestA.request_id,
      "chat-a",
    );
  });
});

describe("useChat storage migration", () => {
  it("moves a legacy active chat to the new key and selects it", async () => {
    memoryStorage.set("janas.activeSession.v1", JSON.stringify("chat-b"));

    await mount(<Probe />);

    expect(latest?.activeId).toBe("chat-b");
    expect(memoryStorage.get("mikrotitan.activeSession.v1")).toBe(
      JSON.stringify("chat-b"),
    );
    expect(memoryStorage.has("janas.activeSession.v1")).toBe(false);
  });

  it("drops a legacy active chat that no longer exists", async () => {
    memoryStorage.set("janas.activeSession.v1", JSON.stringify("chat-gone"));

    await mount(<Probe />);

    expect(latest?.activeId).toBe("chat-a");
    expect(memoryStorage.has("janas.activeSession.v1")).toBe(false);
    expect(memoryStorage.get("mikrotitan.activeSession.v1")).toBe(
      JSON.stringify("chat-a"),
    );
  });

  it("migrates the legacy sessions blob and removes the old keys", async () => {
    memoryStorage.set(
      "janas.sessions.v1",
      JSON.stringify([makeSession("legacy-chat", "Legacy chat")]),
    );

    await mount(<Probe />);

    expect(apiMocks.chatSessionSave).toHaveBeenCalledWith(
      expect.objectContaining({ id: "legacy-chat", title: "Legacy chat" }),
    );
    expect(latest?.sessions.map((session) => session.id)).toContain(
      "legacy-chat",
    );
    expect(memoryStorage.has("janas.sessions.v1")).toBe(false);
    expect(memoryStorage.has("mikrotitan.sessions.v1")).toBe(false);
  });

  it("reads a sessions blob from the new key", async () => {
    memoryStorage.set(
      "mikrotitan.sessions.v1",
      JSON.stringify([makeSession("new-chat", "New chat")]),
    );

    await mount(<Probe />);

    expect(apiMocks.chatSessionSave).toHaveBeenCalledWith(
      expect.objectContaining({ id: "new-chat", title: "New chat" }),
    );
    expect(latest?.sessions.map((session) => session.id)).toContain(
      "new-chat",
    );
    expect(memoryStorage.has("mikrotitan.sessions.v1")).toBe(false);
  });
});
