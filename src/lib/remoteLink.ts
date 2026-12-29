import { persistentStore } from "./persistentStore";
import type {
  AppSettings,
  RemoteModelInfo,
  RemoteProfile,
  RemoteTestResult,
} from "../types";

export const REMOTE_CONTEXT_MIN = 512;
export const REMOTE_CONTEXT_MAX = 1_048_576;
export const REMOTE_CONTEXT_DEFAULT = 16_384;

export interface RemoteProviderPreset {
  id: string;
  label: string;
  description: string;
  /** Base URL filled into the form. Empty for a custom endpoint. */
  baseUrl: string;
  /** True when the provider rejects unauthenticated requests. */
  requiresApiKey: boolean;
}

export const REMOTE_PROVIDER_PRESETS: RemoteProviderPreset[] = [
  {
    id: "mikrotitan-lan",
    label: "MikroTitan / Janas / Llama LAN",
    description: "Another MikroTitan, janas-server or llama-server on your LAN.",
    baseUrl: "http://192.168.1.50:8080/v1",
    requiresApiKey: false,
  },
  {
    id: "tailscale",
    label: "Tailscale Node",
    description: "A Tailscale machine at its 100.64.0.0/10 address.",
    baseUrl: "http://100.64.0.1:8080/v1",
    requiresApiKey: false,
  },
  {
    id: "ollama",
    label: "Ollama",
    description: "Local Ollama OpenAI-compatible endpoint.",
    baseUrl: "http://localhost:11434/v1",
    requiresApiKey: false,
  },
  {
    id: "vllm-lmstudio",
    label: "vLLM / LM Studio",
    description: "Local vLLM or LM Studio server on port 8000.",
    baseUrl: "http://localhost:8000/v1",
    requiresApiKey: false,
  },
  {
    id: "openrouter",
    label: "OpenRouter",
    description: "Hosted OpenRouter API. Requires an API key.",
    baseUrl: "https://openrouter.ai/api/v1",
    requiresApiKey: true,
  },
  {
    id: "openai",
    label: "OpenAI",
    description: "Official OpenAI API. Requires an API key.",
    baseUrl: "https://api.openai.com/v1",
    requiresApiKey: true,
  },
  {
    id: "gemini",
    label: "Google Gemini",
    description:
      "Google Gemini API through its OpenAI-compatible endpoint. Requires a Gemini API key.",
    baseUrl: "https://generativelanguage.googleapis.com/v1beta/openai",
    requiresApiKey: true,
  },
  {
    id: "custom",
    label: "Custom OpenAI-Compatible",
    description: "Any other OpenAI-compatible endpoint.",
    baseUrl: "",
    requiresApiKey: false,
  },
];

export const CUSTOM_REMOTE_PRESET = REMOTE_PROVIDER_PRESETS.find(
  (preset) => preset.id === "custom",
)!;

export function remotePreset(id: string): RemoteProviderPreset {
  return (
    REMOTE_PROVIDER_PRESETS.find((preset) => preset.id === id) ??
    CUSTOM_REMOTE_PRESET
  );
}

/** Pick the preset whose base URL matches after normalization. */
export function presetForBaseUrl(baseUrl: string): RemoteProviderPreset {
  let normalized = baseUrl.trim();
  if (normalized) {
    try {
      normalized = normalizeRemoteBaseUrl(normalized);
    } catch {
      // An incomplete edit matches no preset.
    }
  }
  if (!normalized) return CUSTOM_REMOTE_PRESET;
  const found = REMOTE_PROVIDER_PRESETS.find((preset) => {
    if (!preset.baseUrl) return false;
    try {
      return normalizeRemoteBaseUrl(preset.baseUrl) === normalized;
    } catch {
      return false;
    }
  });
  return found ?? CUSTOM_REMOTE_PRESET;
}

/**
 * Validate and canonicalize a remote base URL. Mirrors `normalize_base_url`
 * in `src-tauri/src/engines/remote.rs`: http(s) only, a host is required,
 * query and fragment are dropped, duplicate path slashes collapse, and a
 * trailing `/v1` and trailing slashes are removed.
 */
export function normalizeRemoteBaseUrl(raw: string): string {
  const trimmed = raw.trim();
  if (!trimmed) {
    throw new Error(
      "Enter the remote endpoint URL, for example http://192.168.1.50:8080 or https://api.openai.com.",
    );
  }
  let url: URL;
  try {
    url = new URL(trimmed);
  } catch {
    throw new Error(
      "The remote endpoint URL is not valid. Include http:// or https://.",
    );
  }
  if (url.protocol !== "http:" && url.protocol !== "https:") {
    throw new Error(
      `The remote endpoint URL uses the unsupported scheme "${url.protocol.replace(
        ":",
        "",
      )}". Use http:// or https://.`,
    );
  }
  if (!url.hostname.trim()) {
    throw new Error(
      "The remote endpoint URL has no host name. For example: http://192.168.1.50:8080.",
    );
  }
  url.search = "";
  url.hash = "";
  let path = url.pathname.replace(/\/+$/, "");
  while (path.includes("//")) path = path.replace("//", "/");
  if (path.endsWith("/v1")) path = path.slice(0, -3).replace(/\/+$/, "");
  url.pathname = path || "/";
  let normalized = url.toString();
  while (normalized.endsWith("/")) normalized = normalized.slice(0, -1);
  return normalized;
}

/** Frontend copy of `RemoteProfile::normalize` for settings and form drafts. */
export function normalizeRemoteProfile(profile: RemoteProfile): RemoteProfile {
  let baseUrl = profile.base_url.trim();
  if (baseUrl) {
    try {
      baseUrl = normalizeRemoteBaseUrl(baseUrl);
    } catch {
      // Keep the raw text so the editor can show and fix it.
    }
  }
  const rawContext = profile.context_window_override;
  const context =
    typeof rawContext === "number" && Number.isFinite(rawContext)
      ? Math.min(
          REMOTE_CONTEXT_MAX,
          Math.max(REMOTE_CONTEXT_MIN, Math.round(rawContext)),
        )
      : null;
  const apiKey = profile.api_key?.trim() ?? "";
  const defaultModel = profile.default_model?.trim() ?? "";
  let headers: Record<string, string> | null = null;
  if (profile.custom_headers) {
    const clean: Record<string, string> = {};
    for (const [key, value] of Object.entries(profile.custom_headers)) {
      const name = key.trim();
      const headerValue = String(value ?? "").trim();
      if (name && headerValue) clean[name] = headerValue;
    }
    if (Object.keys(clean).length > 0) headers = clean;
  }
  return {
    ...profile,
    id: profile.id.trim(),
    name: profile.name.trim(),
    base_url: baseUrl,
    api_key: apiKey || null,
    default_model: defaultModel || null,
    context_window_override: context,
    tls_insecure_skip_verify: Boolean(profile.tls_insecure_skip_verify),
    custom_headers: headers,
  };
}

export function remoteProfilesOf(
  settings: AppSettings | null | undefined,
): RemoteProfile[] {
  return settings?.remote_profiles ?? [];
}

export function activeRemoteProfile(
  settings: AppSettings | null | undefined,
): RemoteProfile | null {
  if (!settings) return null;
  const id = settings.active_remote_profile_id;
  if (!id) return null;
  return (
    (settings.remote_profiles ?? []).find((profile) => profile.id === id) ?? null
  );
}

/** Host (with a non-default port) shown in pills and telemetry. */
export function remoteHostLabel(baseUrl: string): string {
  const trimmed = baseUrl.trim();
  if (!trimmed) return "";
  try {
    const url = new URL(trimmed);
    return url.host || url.hostname || trimmed;
  } catch {
    return trimmed;
  }
}

function ipv4Parts(host: string): number[] | null {
  const match = /^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/.exec(host);
  if (!match) return null;
  const parts = match.slice(1).map(Number);
  if (parts.some((part) => part < 0 || part > 255)) return null;
  return parts;
}

/**
 * Localhost, RFC 1918 LANs and Tailscale's 100.64.0.0/10 are treated as
 * private hops. Anything else is a public host.
 */
export function isPrivateOrLocalHost(rawHost: string): boolean {
  let host = rawHost.trim().toLowerCase();
  if (host.startsWith("[") && host.endsWith("]")) host = host.slice(1, -1);
  if (!host) return false;
  if (host === "localhost" || host.endsWith(".localhost")) return true;
  if (
    host === "::1" ||
    host === "0:0:0:0:0:0:0:1" ||
    host === "::ffff:127.0.0.1"
  ) {
    return true;
  }
  const mapped = /^::ffff:(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})$/.exec(host);
  const parts = ipv4Parts(mapped ? mapped[1] : host);
  if (!parts) return false;
  const [a, b] = parts;
  if (a === 127) return true; // loopback
  if (a === 10) return true; // 10.0.0.0/8
  if (a === 172 && b >= 16 && b <= 31) return true; // 172.16.0.0/12
  if (a === 192 && b === 168) return true; // 192.168.0.0/16
  if (a === 100 && b >= 64 && b <= 127) return true; // 100.64.0.0/10 Tailscale
  return false;
}

/** True for plain `http://` URLs that point outside local, LAN or Tailscale. */
export function isUnencryptedPublicHttp(baseUrl: string): boolean {
  const trimmed = baseUrl.trim();
  if (!trimmed) return false;
  let url: URL;
  try {
    url = new URL(trimmed);
  } catch {
    return false;
  }
  if (url.protocol !== "http:") return false;
  if (!url.hostname) return false;
  return !isPrivateOrLocalHost(url.hostname);
}

export const REMOTE_SECURITY_WARNING =
  "Unencrypted HTTP to a public address. The API key and prompts can be read in transit. Use HTTPS or a private LAN/Tailscale address.";

export function needsRemoteSecurityWarning(
  profile: Pick<RemoteProfile, "api_key" | "base_url">,
): boolean {
  return (
    Boolean(profile.api_key?.trim()) &&
    isUnencryptedPublicHttp(profile.base_url)
  );
}

export function linkedStatusText(name: string, baseUrl?: string | null): string {
  const label = name.trim() || "Remote Link";
  const host = baseUrl ? remoteHostLabel(baseUrl) : "";
  return host ? `Linked: ${label} • ${host}` : `Linked: ${label}`;
}

// ---------------------------------------------------------------------------
// Shared fetched-model cache
// ---------------------------------------------------------------------------

const remoteModelsStore = persistentStore<Record<string, RemoteModelInfo[]>>(
  "remote.models.v1",
  {},
);

export function saveRemoteModels(
  profileId: string,
  models: RemoteModelInfo[],
): void {
  if (!profileId) return;
  remoteModelsStore.set((previous) => ({
    ...previous,
    [profileId]: models,
  }));
}

/**
 * True when a model id looks like a text chat model rather than a TTS,
 * embedding, image, video or live-audio model. Mirrors
 * `is_chat_capable_model` in `src-tauri/src/engines/remote.rs`.
 */
export function isChatCapableModelId(id: string): boolean {
  const lower = id.trim().toLowerCase();
  if (!lower) return false;
  const tokens = lower.split(/[^a-z0-9]+/).filter(Boolean);
  const has = (needle: string) => tokens.includes(needle);
  if (
    has("tts") ||
    has("embedding") ||
    has("embed") ||
    has("image") ||
    has("images") ||
    has("imagen") ||
    has("veo") ||
    has("lyria") ||
    has("aqa") ||
    has("sora") ||
    lower.includes("nano-banana") ||
    lower.includes("native-audio") ||
    lower.includes("audio-dialog") ||
    lower.includes("live-api")
  ) {
    return false;
  }
  if (lower.includes("-live") || lower.startsWith("live-")) return false;
  return true;
}

const EMPTY_REMOTE_MODELS: RemoteModelInfo[] = [];
const chatModelCache = new WeakMap<RemoteModelInfo[], RemoteModelInfo[]>();

function chatModelsOnly(models: RemoteModelInfo[]): RemoteModelInfo[] {
  if (models.length === 0) return EMPTY_REMOTE_MODELS;
  const cached = chatModelCache.get(models);
  if (cached) return cached;
  const chat = models.filter((model) => isChatCapableModelId(model.id));
  // Keep the original list when an endpoint offers no chat model at all.
  const result = chat.length > 0 ? chat : models;
  chatModelCache.set(models, result);
  return result;
}

export function remoteModelsFor(profileId: string | null | undefined): RemoteModelInfo[] {
  if (!profileId) return EMPTY_REMOTE_MODELS;
  const models = remoteModelsStore.get()[profileId];
  return models ? chatModelsOnly(models) : EMPTY_REMOTE_MODELS;
}

export function subscribeRemoteModels(listener: () => void): () => void {
  return remoteModelsStore.subscribe(listener);
}

export function remoteModelsFromTest(result: RemoteTestResult): RemoteModelInfo[] {
  return result.models ?? [];
}

// ---------------------------------------------------------------------------
// Remote telemetry derivation
// ---------------------------------------------------------------------------

export interface RemoteTelemetryMetrics {
  latencyMs: number | null;
  promptTps: number | null;
  replyTps: number | null;
}

export function remoteTelemetryMetrics(input: {
  firstTokenMs?: number | null;
  elapsedMs?: number | null;
  promptTokens?: number | null;
  completionTokens?: number | null;
}): RemoteTelemetryMetrics {
  const first = input.firstTokenMs ?? null;
  const elapsed = input.elapsedMs ?? null;
  const prompt = input.promptTokens ?? 0;
  const completion = input.completionTokens ?? 0;
  const latencyMs = first !== null && first >= 0 ? Math.round(first) : null;
  const promptTps =
    first !== null && first > 0 && prompt > 0
      ? prompt / (first / 1000)
      : null;
  const replyWindow =
    elapsed !== null && first !== null ? elapsed - first : elapsed;
  const replyTps =
    replyWindow !== null && replyWindow > 0 && completion > 0
      ? completion / (replyWindow / 1000)
      : null;
  return { latencyMs, promptTps, replyTps };
}
