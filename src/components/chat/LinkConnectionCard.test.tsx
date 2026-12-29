// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { DEFAULT_APP_SETTINGS } from "../../lib/settingsDefaults";
import {
  REMOTE_SECURITY_WARNING,
  remoteModelsFor,
} from "../../lib/remoteLink";
import type {
  ActiveEngineInfo,
  AppSettings,
  RemoteProfile,
  RemoteTestResult,
} from "../../types";
import { LinkConnectionCard } from "./LinkConnectionCard";

const apiMocks = vi.hoisted(() => ({
  remoteSaveProfile: vi.fn(),
  remoteDeleteProfile: vi.fn(),
  remoteTestConnection: vi.fn(),
  remoteListModels: vi.fn(),
}));

const { askMock } = vi.hoisted(() => ({ askMock: vi.fn() }));

vi.mock("../../lib/api", () => ({
  api: {
    remoteSaveProfile: (...args: unknown[]) =>
      apiMocks.remoteSaveProfile(...args),
    remoteDeleteProfile: (...args: unknown[]) =>
      apiMocks.remoteDeleteProfile(...args),
    remoteTestConnection: (...args: unknown[]) =>
      apiMocks.remoteTestConnection(...args),
    remoteListModels: (...args: unknown[]) =>
      apiMocks.remoteListModels(...args),
  },
}));

vi.mock("@tauri-apps/plugin-dialog", () => ({
  ask: (...args: unknown[]) => askMock(...args),
}));

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT =
  true;

let root: Root | null = null;
let container: HTMLDivElement;
let counter = 0;

function makeProfile(overrides: Partial<RemoteProfile> = {}): RemoteProfile {
  counter += 1;
  return {
    id: `profile-${counter}`,
    name: "Home LAN",
    base_url: "http://192.168.1.50:8080",
    api_key: null,
    default_model: null,
    context_window_override: null,
    tls_insecure_skip_verify: false,
    custom_headers: null,
    ...overrides,
  };
}

function makeSettings(profile: RemoteProfile | null): AppSettings {
  return {
    ...DEFAULT_APP_SETTINGS,
    remote_profiles: profile ? [profile] : [],
    active_remote_profile_id: profile?.id ?? null,
  };
}

function makeActiveInfo(profile: RemoteProfile): ActiveEngineInfo {
  return {
    kind: "remote",
    pid: 0,
    host: "192.168.1.50",
    port: 8080,
    model: "llama-3",
    context_window: 8192,
    version: null,
    adapter: "remote",
    warning: null,
    started_at_ms: 1,
    base_url: profile.base_url,
  };
}

interface RenderProps {
  settings: AppSettings | null;
  activeInfo?: ActiveEngineInfo | null;
  activeEngine?: "janas" | "llama" | "remote" | null;
  engineRunning?: boolean;
  engineStatus?: "disconnected" | "indexing" | "loading_model" | "ready";
  engineBusy?: boolean;
  onSwitchEngine?: (kind: "janas" | "llama" | "remote") => Promise<void>;
  onStopEngine?: () => Promise<void>;
  onRefreshSettings?: () => Promise<void>;
  onApplyEngineSettings?: (patch: Partial<AppSettings>) => Promise<void>;
}

async function renderCard(overrides: Partial<RenderProps> = {}) {
  const props: RenderProps = {
    settings: makeSettings(makeProfile()),
    activeInfo: null,
    activeEngine: "remote",
    engineRunning: false,
    engineStatus: "disconnected",
    engineBusy: false,
    onSwitchEngine: vi.fn(async () => undefined),
    onStopEngine: vi.fn(async () => undefined),
    onRefreshSettings: vi.fn(async () => undefined),
    onApplyEngineSettings: vi.fn(async () => undefined),
    ...overrides,
  };
  const element = (
    <LinkConnectionCard
      settings={props.settings}
      activeInfo={props.activeInfo ?? null}
      activeEngine={props.activeEngine ?? null}
      engineRunning={props.engineRunning ?? false}
      engineStatus={props.engineStatus ?? "disconnected"}
      engineBusy={props.engineBusy ?? false}
      onSwitchEngine={props.onSwitchEngine!}
      onStopEngine={props.onStopEngine!}
      onRefreshSettings={props.onRefreshSettings!}
      onApplyEngineSettings={props.onApplyEngineSettings!}
    />
  );
  if (!root) {
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
  }
  await act(async () => {
    root?.render(element);
  });
  return props;
}

async function flush() {
  await act(async () => {
    await Promise.resolve();
    await Promise.resolve();
  });
}

async function setInputValue(
  input: HTMLInputElement | HTMLSelectElement,
  value: string,
) {
  await act(async () => {
    const prototype =
      input instanceof HTMLSelectElement
        ? HTMLSelectElement.prototype
        : HTMLInputElement.prototype;
    const setter = Object.getOwnPropertyDescriptor(prototype, "value")?.set;
    setter?.call(input, value);
    input.dispatchEvent(new Event("change", { bubbles: true }));
    input.dispatchEvent(new Event("input", { bubbles: true }));
  });
}

function inputByLabel(label: string): HTMLInputElement {
  const input = container.querySelector<HTMLInputElement>(
    `input[aria-label="${label}"]`,
  );
  if (!input) throw new Error(`missing input ${label}`);
  return input;
}

function selectByLabel(label: string): HTMLSelectElement {
  const select = container.querySelector<HTMLSelectElement>(
    `select[aria-label="${label}"]`,
  );
  if (!select) throw new Error(`missing select ${label}`);
  return select;
}

function buttonByText(text: string): HTMLButtonElement {
  const button = Array.from(container.querySelectorAll("button")).find(
    (candidate) =>
      candidate.textContent?.includes(text) ||
      candidate.getAttribute("aria-label")?.includes(text),
  );
  if (!button) throw new Error(`missing button ${text}`);
  return button;
}

beforeEach(() => {
  apiMocks.remoteSaveProfile.mockReset();
  apiMocks.remoteDeleteProfile.mockReset();
  apiMocks.remoteTestConnection.mockReset();
  apiMocks.remoteListModels.mockReset();
  askMock.mockReset();
  apiMocks.remoteSaveProfile.mockImplementation(async (profile: RemoteProfile) => profile);
  apiMocks.remoteDeleteProfile.mockResolvedValue([]);
  apiMocks.remoteListModels.mockResolvedValue([]);
  askMock.mockResolvedValue(true);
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

describe("LinkConnectionCard provider presets and form", () => {
  it("auto-fills name and base URL and marks API key required vs optional", async () => {
    const profile = makeProfile();
    const props = await renderCard({ settings: makeSettings(profile) });

    await act(async () => {
      buttonByText("Add Remote Link profile").click();
    });

    await setInputValue(selectByLabel("Provider preset"), "ollama");
    expect(inputByLabel("Profile name").value).toBe("Ollama");
    expect(inputByLabel("Base URL").value).toBe("http://localhost:11434/v1");
    expect(container.textContent).toContain("Optional");

    await setInputValue(selectByLabel("Provider preset"), "openai");
    expect(inputByLabel("Profile name").value).toBe("OpenAI");
    expect(inputByLabel("Base URL").value).toBe("https://api.openai.com/v1");
    expect(container.textContent).toContain("Required");
    expect(inputByLabel("API Key").type).toBe("password");

    await setInputValue(inputByLabel("API Key"), "sk-test");
    await setInputValue(inputByLabel("Context Override"), "8192");

    await act(async () => {
      buttonByText("Save profile").click();
      await Promise.resolve();
      await Promise.resolve();
    });
    await flush();

    expect(apiMocks.remoteSaveProfile).toHaveBeenCalledTimes(1);
    expect(apiMocks.remoteSaveProfile).toHaveBeenCalledWith(
      expect.objectContaining({
        name: "OpenAI",
        // The canonical form drops the trailing /v1; the backend re-adds it.
        base_url: "https://api.openai.com",
        api_key: "sk-test",
        context_window_override: 8192,
      }),
    );
    expect(props.onRefreshSettings).toHaveBeenCalled();
    expect(container.querySelector('[role="dialog"]')).toBeNull();
  });

  it("shows the unencrypted public HTTP warning only when a key is set", async () => {
    const profile = makeProfile();
    await renderCard({ settings: makeSettings(profile) });

    await act(async () => {
      buttonByText("Add Remote Link profile").click();
    });
    await setInputValue(inputByLabel("Base URL"), "http://example.com:8080/v1");
    expect(container.textContent).not.toContain(REMOTE_SECURITY_WARNING);
    await setInputValue(inputByLabel("API Key"), "sk-test");
    expect(container.textContent).toContain(REMOTE_SECURITY_WARNING);

    await setInputValue(
      inputByLabel("Base URL"),
      "http://192.168.1.50:8080/v1",
    );
    expect(container.textContent).not.toContain(REMOTE_SECURITY_WARNING);

    await setInputValue(inputByLabel("Base URL"), "https://example.com/v1");
    expect(container.textContent).not.toContain(REMOTE_SECURITY_WARNING);
  });

  it("deletes a profile after confirmation", async () => {
    const profile = makeProfile();
    const props = await renderCard({ settings: makeSettings(profile) });

    await act(async () => {
      const button = container.querySelector<HTMLButtonElement>(
        'button[aria-label="Delete Remote Link profile"]',
      );
      button?.click();
      await Promise.resolve();
    });
    await flush();

    expect(askMock).toHaveBeenCalled();
    expect(apiMocks.remoteDeleteProfile).toHaveBeenCalledWith(profile.id);
    expect(props.onRefreshSettings).toHaveBeenCalled();
  });
});

describe("LinkConnectionCard connection and models", () => {
  it("tests the profile, shows latency and fills the shared model cache", async () => {
    const profile = makeProfile({ name: "Ollama box" });
    const result: RemoteTestResult = {
      base_url: profile.base_url,
      models: [{ id: "llama-3.2", context_length: 8192 }],
      selected_model: "llama-3.2",
      context_window: 8192,
      health_status: 200,
      props_status: null,
      message: "Connected",
      latency_ms: 17,
    };
    apiMocks.remoteTestConnection.mockResolvedValue(result);
    apiMocks.remoteListModels.mockResolvedValue(result.models);
    const props = await renderCard({ settings: makeSettings(profile) });

    await act(async () => {
      buttonByText("Test & Fetch Models").click();
      await Promise.resolve();
      await Promise.resolve();
    });
    await flush();

    expect(apiMocks.remoteTestConnection).toHaveBeenCalledWith(profile);
    expect(container.textContent).toContain("17 ms");
    expect(container.textContent).toContain("1 model");
    expect(container.textContent).toContain("Connected");
    expect(container.textContent).toContain("8,192 tokens");
    expect(container.textContent).not.toContain("Auto (16,384 fallback)");
    expect(inputByLabel("Model ID override").value).toBe("llama-3.2");
    expect(apiMocks.remoteSaveProfile).toHaveBeenCalledWith(
      expect.objectContaining({
        id: profile.id,
        default_model: "llama-3.2",
      }),
    );
    expect(props.onRefreshSettings).toHaveBeenCalled();
    const datalist = container.querySelector("datalist");
    expect(
      datalist?.querySelector('option[value="llama-3.2"]'),
    ).not.toBeNull();
    expect(remoteModelsFor(profile.id).map((model) => model.id)).toEqual([
      "llama-3.2",
    ]);
  });

  it("repairs a saved TTS model and hides non-chat models from the fetched list", async () => {
    const profile = makeProfile({
      name: "Gemini",
      base_url: "https://generativelanguage.googleapis.com/v1beta/openai",
      api_key: "gemini-key",
      default_model: "models/gemini-2.5-flash-preview-tts",
    });
    apiMocks.remoteTestConnection.mockResolvedValue({
      base_url: profile.base_url,
      models: [
        { id: "models/gemini-2.5-flash-preview-tts", context_length: null },
        { id: "models/gemini-embedding-001", context_length: null },
        { id: "models/gemini-3.8-flash", context_length: null },
      ],
      selected_model: "models/gemini-3.8-flash",
      context_window: 8192,
      health_status: 404,
      props_status: 404,
      message: "Connected",
      latency_ms: 20,
    });
    await renderCard({ settings: makeSettings(profile) });
    expect(container.textContent).toContain("cannot answer chat");

    await act(async () => {
      buttonByText("Test & Fetch Models").click();
      await Promise.resolve();
      await Promise.resolve();
    });
    await flush();

    expect(inputByLabel("Model ID override").value).toBe(
      "models/gemini-3.8-flash",
    );
    expect(apiMocks.remoteSaveProfile).toHaveBeenCalledWith(
      expect.objectContaining({
        id: profile.id,
        default_model: "models/gemini-3.8-flash",
      }),
    );
    expect(container.textContent).not.toContain("cannot answer chat");
    const datalist = container.querySelector("datalist");
    expect(
      datalist?.querySelector('option[value="models/gemini-3.8-flash"]'),
    ).not.toBeNull();
    expect(
      datalist?.querySelector(
        'option[value="models/gemini-2.5-flash-preview-tts"]',
      ),
    ).toBeNull();
  });

  it("prefers a saved context override over the tested context", async () => {
    const profile = makeProfile({ context_window_override: 4096 });
    apiMocks.remoteTestConnection.mockResolvedValue({
      base_url: profile.base_url,
      models: [{ id: "llama-3.2", context_length: 8192 }],
      selected_model: "llama-3.2",
      context_window: 8192,
      health_status: 200,
      props_status: null,
      message: "Connected",
      latency_ms: 17,
    });
    await renderCard({ settings: makeSettings(profile) });

    await act(async () => {
      buttonByText("Test & Fetch Models").click();
      await Promise.resolve();
      await Promise.resolve();
    });
    await flush();

    expect(container.textContent).toContain("4,096 tokens");
    expect(container.textContent).toContain("context 8,192");
    expect(container.textContent).not.toContain("8,192 tokens");
  });

  it("clears a tested context when the profile endpoint changes", async () => {
    const profile = makeProfile();
    apiMocks.remoteTestConnection.mockResolvedValue({
      base_url: profile.base_url,
      models: [{ id: "llama-3.2", context_length: 8192 }],
      selected_model: "llama-3.2",
      context_window: 8192,
      health_status: 200,
      props_status: null,
      message: "Connected",
      latency_ms: 17,
    });
    await renderCard({ settings: makeSettings(profile) });

    await act(async () => {
      buttonByText("Test & Fetch Models").click();
      await Promise.resolve();
      await Promise.resolve();
    });
    await flush();
    expect(container.textContent).toContain("8,192 tokens");

    const edited = { ...profile, base_url: "http://192.168.1.51:8080" };
    await renderCard({ settings: makeSettings(edited) });
    await flush();

    expect(container.textContent).toContain("Auto (16,384 fallback)");
    expect(container.textContent).not.toContain("8,192 tokens");
    expect(container.textContent).not.toContain("17 ms");
  });

  it("ignores an in-flight test after the selected profile changes", async () => {
    let resolveTest = (_result: RemoteTestResult) => {};
    apiMocks.remoteTestConnection.mockImplementation(
      () =>
        new Promise<RemoteTestResult>((resolve) => {
          resolveTest = resolve;
        }),
    );
    const profileA = makeProfile();
    const profileB = makeProfile({ name: "Other box", default_model: "qwen3" });
    await renderCard({ settings: makeSettings(profileA) });

    await act(async () => {
      buttonByText("Test & Fetch Models").click();
      await Promise.resolve();
    });
    expect(selectByLabel("Remote Link profile").disabled).toBe(true);

    await renderCard({ settings: makeSettings(profileB) });
    await act(async () => {
      resolveTest({
        base_url: profileA.base_url,
        models: [{ id: "llama-3.2", context_length: 8192 }],
        selected_model: "llama-3.2",
        context_window: 8192,
        health_status: 200,
        props_status: null,
        message: "Connected A",
        latency_ms: 12,
      });
      await Promise.resolve();
      await Promise.resolve();
    });
    await flush();

    expect(selectByLabel("Remote Link profile").disabled).toBe(false);
    expect(inputByLabel("Model ID override").value).toBe("qwen3");
    expect(container.textContent).not.toContain("Connected A");
    expect(container.textContent).toContain("Auto (16,384 fallback)");
    expect(apiMocks.remoteSaveProfile).not.toHaveBeenCalled();
  });

  it("falls back to remote_list_models when the test returns no models", async () => {
    const profile = makeProfile();
    apiMocks.remoteTestConnection.mockResolvedValue({
      base_url: profile.base_url,
      models: [],
      selected_model: null,
      context_window: null,
      health_status: 200,
      props_status: null,
      message: "Health OK",
      latency_ms: 4,
    });
    apiMocks.remoteListModels.mockResolvedValue([
      { id: "qwen3", context_length: 32768 },
    ]);
    await renderCard({ settings: makeSettings(profile) });

    await act(async () => {
      buttonByText("Test & Fetch Models").click();
      await Promise.resolve();
      await Promise.resolve();
    });
    await flush();

    expect(apiMocks.remoteListModels).toHaveBeenCalledWith(profile.id);
    expect(remoteModelsFor(profile.id).map((model) => model.id)).toEqual([
      "qwen3",
    ]);
  });

  it("connects, shows the linked profile and disconnects", async () => {
    const profile = makeProfile();
    const props = await renderCard({ settings: makeSettings(profile) });
    await act(async () => {
      buttonByText("Connect").click();
      await Promise.resolve();
    });
    await flush();
    expect(props.onSwitchEngine).toHaveBeenCalledWith("remote");

    await renderCard({
      settings: makeSettings(profile),
      activeInfo: makeActiveInfo(profile),
      activeEngine: "remote",
      engineRunning: true,
      engineStatus: "ready",
      onStopEngine: props.onStopEngine,
    });
    expect(container.textContent).toContain(
      "Linked: Home LAN • 192.168.1.50:8080",
    );
    expect(container.textContent).toContain("8,192 tokens");
    await act(async () => {
      buttonByText("Disconnect").click();
      await Promise.resolve();
    });
    await flush();
    expect(props.onStopEngine).toHaveBeenCalled();
  });

  it("saves the connected chat model when the saved default cannot answer chat", async () => {
    const profile = makeProfile({
      name: "Gemini",
      base_url: "https://generativelanguage.googleapis.com/v1beta/openai",
      api_key: "gemini-key",
      default_model: "models/gemini-2.5-flash-preview-tts",
    });
    const activeInfo = {
      ...makeActiveInfo(profile),
      model: "models/gemini-3.8-flash",
    };
    await renderCard({
      settings: makeSettings(profile),
      activeInfo,
      activeEngine: "remote",
      engineRunning: true,
      engineStatus: "ready",
    });
    await flush();

    expect(inputByLabel("Model ID override").value).toBe(
      "models/gemini-3.8-flash",
    );
    expect(container.textContent).toContain(
      "Connected with \"models/gemini-3.8-flash\"",
    );
    expect(apiMocks.remoteSaveProfile).toHaveBeenCalledWith(
      expect.objectContaining({
        id: profile.id,
        default_model: "models/gemini-3.8-flash",
      }),
    );
  });
});
