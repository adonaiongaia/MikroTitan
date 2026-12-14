import type {
  EnginePreferences,
  ModelProfile,
  SamplingOverrides,
} from "../types";

/**
 * The chat sampling knobs a model profile may override. Everything else in
 * `EnginePreferences` (thinking, structured output, context) stays global.
 */
export const SAMPLING_KEYS = [
  "temperature",
  "topP",
  "topK",
  "minP",
  "repeatPenalty",
  "maxTokens",
] as const;

export type SamplingKey = (typeof SAMPLING_KEYS)[number];

export function isSamplingKey(key: keyof EnginePreferences): key is SamplingKey {
  return (SAMPLING_KEYS as readonly string[]).includes(key);
}

/**
 * Read the overrides a profile carries. A null profile field means "no
 * opinion", so the global value keeps showing and is never overwritten.
 */
export function samplingOverridesFromProfile(
  profile: ModelProfile,
): SamplingOverrides {
  const overrides: SamplingOverrides = {};
  if (typeof profile.temperature === "number") {
    overrides.temperature = profile.temperature;
  }
  if (typeof profile.top_p === "number") {
    overrides.topP = profile.top_p;
  }
  if (typeof profile.top_k === "number") {
    overrides.topK = profile.top_k;
  }
  if (typeof profile.min_p === "number") {
    overrides.minP = profile.min_p;
  }
  if (typeof profile.repeat_penalty === "number") {
    overrides.repeatPenalty = profile.repeat_penalty;
  }
  if (typeof profile.max_tokens === "number") {
    // 0 is the stored form of an explicit Unlimited reply.
    overrides.maxTokens = profile.max_tokens > 0 ? profile.max_tokens : null;
  }
  return overrides;
}

/**
 * The sampling overrides for a model. `null` means it has no profile at all,
 * so the global sampling values apply unchanged.
 */
export function profileSampling(
  profile: ModelProfile | null,
): SamplingOverrides | null {
  return profile ? samplingOverridesFromProfile(profile) : null;
}

/**
 * The `max_tokens` value to store for these overrides. `null` means the
 * profile has no opinion; 0 is the stored form of an explicit Unlimited reply.
 */
export function profileMaxTokens(
  overrides: SamplingOverrides | null,
): number | null {
  if (!overrides || overrides.maxTokens === undefined) return null;
  return overrides.maxTokens ?? 0;
}

/**
 * Layer a model's sampling overrides on top of the global sampling values.
 * With no overrides (`null`, the untuned model) the global values are returned
 * untouched, so switching models or resetting a profile restores them.
 */
export function mergeEnginePreferences(
  base: EnginePreferences,
  overrides: SamplingOverrides | null,
): EnginePreferences {
  if (!overrides) return base;
  return {
    ...base,
    temperature: overrides.temperature ?? base.temperature,
    topP: overrides.topP ?? base.topP,
    topK: overrides.topK ?? base.topK,
    minP: overrides.minP ?? base.minP,
    repeatPenalty: overrides.repeatPenalty ?? base.repeatPenalty,
    // An explicit null means Unlimited and must win over a global limit.
    maxTokens:
      overrides.maxTokens === undefined ? base.maxTokens : overrides.maxTokens,
  };
}

/**
 * Return a copy of the overrides with one knob set. A profile that already has
 * other overrides keeps them.
 */
export function withSamplingOverride(
  overrides: SamplingOverrides | null,
  key: SamplingKey,
  value: number | null,
): SamplingOverrides {
  const next: SamplingOverrides = { ...(overrides ?? {}) };
  if (key === "maxTokens") {
    next.maxTokens = value;
    return next;
  }
  if (value === null) return next;
  switch (key) {
    case "temperature":
      next.temperature = value;
      break;
    case "topP":
      next.topP = value;
      break;
    case "topK":
      next.topK = value;
      break;
    case "minP":
      next.minP = value;
      break;
    case "repeatPenalty":
      next.repeatPenalty = value;
      break;
  }
  return next;
}
