import { describe, expect, it } from "vitest";

import {
  isChatCapableModelId,
  isPrivateOrLocalHost,
  isUnencryptedPublicHttp,
  linkedStatusText,
  needsRemoteSecurityWarning,
  normalizeRemoteBaseUrl,
  normalizeRemoteProfile,
  presetForBaseUrl,
  remoteHostLabel,
  remoteModelsFor,
  remotePreset,
  remoteTelemetryMetrics,
  REMOTE_PROVIDER_PRESETS,
  saveRemoteModels,
} from "./remoteLink";
import type { RemoteProfile } from "../types";

function profile(overrides: Partial<RemoteProfile> = {}): RemoteProfile {
  return {
    id: "p1",
    name: "Home LAN",
    base_url: "http://192.168.1.50:8080/v1",
    api_key: null,
    default_model: null,
    context_window_override: null,
    tls_insecure_skip_verify: false,
    custom_headers: null,
    ...overrides,
  };
}

describe("Remote provider presets", () => {
  it("lists every provider with the expected URL and API key requirement", () => {
    const byId = Object.fromEntries(
      REMOTE_PROVIDER_PRESETS.map((preset) => [preset.id, preset]),
    );
    expect(byId["mikrotitan-lan"].baseUrl).toBe("http://192.168.1.50:8080/v1");
    expect(byId["mikrotitan-lan"].requiresApiKey).toBe(false);
    expect(byId.tailscale.baseUrl).toBe("http://100.64.0.1:8080/v1");
    expect(byId.tailscale.requiresApiKey).toBe(false);
    expect(byId.ollama.baseUrl).toBe("http://localhost:11434/v1");
    expect(byId.ollama.requiresApiKey).toBe(false);
    expect(byId["vllm-lmstudio"].baseUrl).toBe("http://localhost:8000/v1");
    expect(byId["vllm-lmstudio"].requiresApiKey).toBe(false);
    expect(byId.openrouter.baseUrl).toBe("https://openrouter.ai/api/v1");
    expect(byId.openrouter.requiresApiKey).toBe(true);
    expect(byId.openai.baseUrl).toBe("https://api.openai.com/v1");
    expect(byId.openai.requiresApiKey).toBe(true);
    expect(byId.gemini.baseUrl).toBe(
      "https://generativelanguage.googleapis.com/v1beta/openai",
    );
    expect(byId.gemini.requiresApiKey).toBe(true);
    expect(byId.custom.baseUrl).toBe("");
    expect(byId.custom.requiresApiKey).toBe(false);
  });

  it("auto-fills preset fields and matches a saved base URL", () => {
    expect(remotePreset("ollama")).toMatchObject({
      label: "Ollama",
      baseUrl: "http://localhost:11434/v1",
      requiresApiKey: false,
    });
    expect(remotePreset("openai")).toMatchObject({
      label: "OpenAI",
      baseUrl: "https://api.openai.com/v1",
      requiresApiKey: true,
    });
    // A saved profile stores the canonical base without the trailing /v1.
    expect(presetForBaseUrl("http://localhost:11434/v1").id).toBe("ollama");
    expect(presetForBaseUrl("https://api.openai.com").id).toBe("openai");
    expect(presetForBaseUrl("https://openrouter.ai/api/v1").id).toBe(
      "openrouter",
    );
    expect(
      presetForBaseUrl("https://generativelanguage.googleapis.com/v1beta/openai")
        .id,
    ).toBe("gemini");
    expect(presetForBaseUrl("https://example.test/v1").id).toBe("custom");
    expect(presetForBaseUrl("").id).toBe("custom");
    expect(remotePreset("unknown").id).toBe("custom");
  });
});

describe("normalizeRemoteBaseUrl", () => {
  it("mirrors the Rust canonicalization", () => {
    expect(normalizeRemoteBaseUrl("  http://192.168.1.50:8080/v1/  ")).toBe(
      "http://192.168.1.50:8080",
    );
    expect(normalizeRemoteBaseUrl("https://openai.com/v1")).toBe(
      "https://openai.com",
    );
    expect(normalizeRemoteBaseUrl("https://openrouter.ai/api/v1")).toBe(
      "https://openrouter.ai/api",
    );
    expect(
      normalizeRemoteBaseUrl(
        "http://host:8080//api///v1/?token=1#fragment",
      ),
    ).toBe("http://host:8080/api");
    expect(normalizeRemoteBaseUrl("http://host:8080/")).toBe(
      "http://host:8080",
    );
  });

  it("rejects empty, invalid and non-http URLs", () => {
    expect(() => normalizeRemoteBaseUrl("")).toThrow(/Enter the remote endpoint/);
    expect(() => normalizeRemoteBaseUrl("not a url")).toThrow(/not valid/);
    expect(() => normalizeRemoteBaseUrl("ftp://example.com/v1")).toThrow(
      /unsupported scheme/,
    );
  });
});

describe("normalizeRemoteProfile", () => {
  it("trims fields, canonicalizes the URL and clears blank values", () => {
    const normalized = normalizeRemoteProfile(
      profile({
        name: "  Home LAN  ",
        base_url: " http://192.168.1.50:8080/v1/ ",
        api_key: "  secret  ",
        default_model: "  llama-3  ",
        context_window_override: 100,
        tls_insecure_skip_verify: true,
        custom_headers: {
          " X-Title ": " MikroTitan ",
          "": "ignored",
          "X-Empty": "   ",
        },
      }),
    );
    expect(normalized).toMatchObject({
      name: "Home LAN",
      base_url: "http://192.168.1.50:8080",
      api_key: "secret",
      default_model: "llama-3",
      context_window_override: 512,
      tls_insecure_skip_verify: true,
      custom_headers: { "X-Title": "MikroTitan" },
    });

    const cleared = normalizeRemoteProfile(
      profile({
        api_key: "   ",
        default_model: "",
        context_window_override: 9_999_999,
        custom_headers: { "X-Empty": "" },
      }),
    );
    expect(cleared.api_key).toBeNull();
    expect(cleared.default_model).toBeNull();
    expect(cleared.context_window_override).toBe(1_048_576);
    expect(cleared.custom_headers).toBeNull();
  });
});

describe("unencrypted public HTTP warning", () => {
  it("warns only for a keyed http:// URL on a public host", () => {
    expect(
      needsRemoteSecurityWarning({
        api_key: "sk-test",
        base_url: "http://example.com/v1",
      }),
    ).toBe(true);
    expect(
      needsRemoteSecurityWarning({
        api_key: "sk-test",
        base_url: "http://172.32.0.1:8080/v1",
      }),
    ).toBe(true);
    expect(
      needsRemoteSecurityWarning({
        api_key: "sk-test",
        base_url: "http://100.128.0.1:8080/v1",
      }),
    ).toBe(true);
  });

  it("exempts localhost, RFC 1918, Tailscale, HTTPS and keyless profiles", () => {
    for (const url of [
      "http://localhost:11434/v1",
      "http://127.0.0.1:8080/v1",
      "http://10.1.2.3:8080/v1",
      "http://172.16.0.1:8080/v1",
      "http://172.31.255.254:8080/v1",
      "http://192.168.1.50:8080/v1",
      "http://100.64.0.1:8080/v1",
      "http://100.127.255.254:8080/v1",
      "http://[::1]:8080/v1",
    ]) {
      expect(isUnencryptedPublicHttp(url)).toBe(false);
      expect(
        needsRemoteSecurityWarning({ api_key: "sk-test", base_url: url }),
      ).toBe(false);
    }
    expect(isUnencryptedPublicHttp("https://example.com/v1")).toBe(false);
    expect(
      needsRemoteSecurityWarning({
        api_key: "sk-test",
        base_url: "https://example.com/v1",
      }),
    ).toBe(false);
    expect(
      needsRemoteSecurityWarning({
        api_key: "",
        base_url: "http://example.com/v1",
      }),
    ).toBe(false);
    expect(
      needsRemoteSecurityWarning({
        api_key: null,
        base_url: "http://example.com/v1",
      }),
    ).toBe(false);
  });

  it("classifies hosts directly", () => {
    expect(isPrivateOrLocalHost("localhost")).toBe(true);
    expect(isPrivateOrLocalHost("192.168.0.10")).toBe(true);
    expect(isPrivateOrLocalHost("8.8.8.8")).toBe(false);
    expect(isPrivateOrLocalHost("openrouter.ai")).toBe(false);
  });
});

describe("chat-capable model filtering", () => {
  it("classifies Gemini TTS, embedding, image and live models as non-chat", () => {
    for (const id of [
      "models/gemini-2.5-flash-preview-tts",
      "models/gemini-2.5-pro-preview-tts",
      "gemini-3.8-flash-tts",
      "models/gemini-embedding-001",
      "text-embedding-3-small",
      "models/gemini-2.5-flash-image",
      "nano-banana-pro-preview",
      "gemini-2.5-flash-live-001",
    ]) {
      expect(isChatCapableModelId(id)).toBe(false);
    }
    for (const id of [
      "models/gemini-3.8-flash",
      "gemma-4-26b-a4b-it",
      "qwen3",
      "llama-3.2",
    ]) {
      expect(isChatCapableModelId(id)).toBe(true);
    }
  });

  it("hides cached non-chat models from the fetched model list", () => {
    saveRemoteModels("filter-profile", [
      { id: "models/gemini-2.5-flash-preview-tts", context_length: null },
      { id: "models/gemini-embedding-001", context_length: null },
      { id: "models/gemini-3.8-flash", context_length: 1_048_576 },
    ]);
    expect(remoteModelsFor("filter-profile").map((model) => model.id)).toEqual(
      ["models/gemini-3.8-flash"],
    );
    // Stable identity keeps useSyncExternalStore snapshots from looping.
    expect(remoteModelsFor("filter-profile")).toBe(
      remoteModelsFor("filter-profile"),
    );
  });
});

describe("display and telemetry helpers", () => {
  it("formats the linked status text and host", () => {
    expect(remoteHostLabel("http://192.168.1.50:8080/v1")).toBe(
      "192.168.1.50:8080",
    );
    expect(remoteHostLabel("https://openrouter.ai/api/v1")).toBe(
      "openrouter.ai",
    );
    expect(linkedStatusText("Home LAN", "http://192.168.1.50:8080/v1")).toBe(
      "Linked: Home LAN • 192.168.1.50:8080",
    );
    expect(linkedStatusText("Home LAN")).toBe("Linked: Home LAN");
    expect(linkedStatusText("  ", "http://localhost:11434")).toBe(
      "Linked: Remote Link • localhost:11434",
    );
  });

  it("derives latency and prompt/reply throughput from the last stream", () => {
    expect(
      remoteTelemetryMetrics({
        firstTokenMs: 500,
        elapsedMs: 2500,
        promptTokens: 100,
        completionTokens: 200,
      }),
    ).toEqual({ latencyMs: 500, promptTps: 200, replyTps: 100 });
    expect(
      remoteTelemetryMetrics({
        firstTokenMs: null,
        elapsedMs: null,
        promptTokens: null,
        completionTokens: null,
      }),
    ).toEqual({ latencyMs: null, promptTps: null, replyTps: null });
  });
});
