import { describe, expect, it } from "vitest";

import type { EnginePreferences, ModelProfile } from "../types";
import {
  isSamplingKey,
  mergeEnginePreferences,
  profileMaxTokens,
  profileSampling,
  samplingOverridesFromProfile,
  withSamplingOverride,
} from "./modelSampling";

function globalPreferences(): EnginePreferences {
  return {
    temperature: 0.7,
    topP: 0.9,
    topK: 40,
    minP: 0.02,
    repeatPenalty: 1.08,
    maxTokens: 4096,
    thinking: true,
    structuredOutput: false,
    contextPrefetch: 12,
    eviction: "lru",
    internet: false,
    imageCompression: "balanced",
  };
}

function profile(patch: Partial<ModelProfile>): ModelProfile {
  return {
    model_path: "/models/a.gguf",
    updated_at: 1,
    preferred_engine: "llama",
    n_gpu_layers: null,
    ctx_size: null,
    parallel_slots: null,
    flash_attn: null,
    cache_type_k: null,
    cache_type_v: null,
    direct_cpu_moe: null,
    max_cpu_moe_threads: null,
    extra_llama_args: null,
    janas_ctx: null,
    janas_attn: null,
    janas_kv: null,
    janas_ssd_streaming: null,
    janas_cache_gib: null,
    janas_extra_args: null,
    temperature: null,
    top_p: null,
    top_k: null,
    repeat_penalty: null,
    min_p: null,
    max_tokens: null,
    mmproj_path: null,
    draft_model_path: null,
    lora_adapters: null,
    ...patch,
  };
}

describe("model sampling layering", () => {
  it("keeps the global values when the model has no overrides", () => {
    const base = globalPreferences();
    const merged = mergeEnginePreferences(base, null);
    expect(merged).toBe(base);
    expect(merged.temperature).toBe(0.7);
    expect(merged.maxTokens).toBe(4096);
  });

  it("overlays only the knobs the profile names", () => {
    const base = globalPreferences();
    const merged = mergeEnginePreferences(base, {
      temperature: 0.2,
      topK: 12,
    });
    expect(merged.temperature).toBe(0.2);
    expect(merged.topK).toBe(12);
    // Untouched knobs still come from the global values.
    expect(merged.topP).toBe(0.9);
    expect(merged.minP).toBe(0.02);
    expect(merged.repeatPenalty).toBe(1.08);
    expect(merged.maxTokens).toBe(4096);
    // Non-sampling preferences never change.
    expect(merged.thinking).toBe(true);
    // The global value itself is not overwritten.
    expect(base.temperature).toBe(0.7);
  });

  it("lets an explicit Unlimited reply win over a global limit", () => {
    const merged = mergeEnginePreferences(globalPreferences(), {
      maxTokens: null,
    });
    expect(merged.maxTokens).toBeNull();
  });

  it("restores the global sampling for an untuned model or a reset profile", () => {
    const base = globalPreferences();
    // No profile: no overrides, so the global values come back untouched.
    expect(profileSampling(null)).toBeNull();
    expect(mergeEnginePreferences(base, profileSampling(null))).toBe(base);
    // A profile with no sampling values still counts as a profile, but every
    // knob keeps its global value.
    expect(profileSampling(profile({}))).toEqual({});
    const merged = mergeEnginePreferences(base, profileSampling(profile({})));
    expect(merged.temperature).toBe(base.temperature);
    expect(merged.topP).toBe(base.topP);
    expect(merged.topK).toBe(base.topK);
    expect(merged.minP).toBe(base.minP);
    expect(merged.repeatPenalty).toBe(base.repeatPenalty);
    expect(merged.maxTokens).toBe(base.maxTokens);
  });

  it("keeps an explicit Unlimited max reply as a real override", () => {
    const overrides = samplingOverridesFromProfile(profile({ max_tokens: 0 }));
    expect(overrides).toEqual({ maxTokens: null });
    expect(
      mergeEnginePreferences(globalPreferences(), overrides).maxTokens,
    ).toBeNull();
    // The stored form is 0; null would mean "no opinion".
    expect(profileMaxTokens(overrides)).toBe(0);
    expect(profileMaxTokens({})).toBeNull();
    expect(profileMaxTokens(null)).toBeNull();
    expect(profileMaxTokens({ maxTokens: 256 })).toBe(256);
  });

  it("maps profile fields to sampling keys and skips absent values", () => {
    const overrides = samplingOverridesFromProfile(
      profile({
        temperature: 0.1,
        top_p: 0.5,
        top_k: 20,
        min_p: 0.05,
        repeat_penalty: 1.2,
        max_tokens: 256,
      }),
    );
    expect(overrides).toEqual({
      temperature: 0.1,
      topP: 0.5,
      topK: 20,
      minP: 0.05,
      repeatPenalty: 1.2,
      maxTokens: 256,
    });
    expect(samplingOverridesFromProfile(profile({}))).toEqual({});
  });

  it("adds one override without dropping the others", () => {
    const next = withSamplingOverride(
      { temperature: 0.2, minP: 0.1 },
      "repeatPenalty",
      1.3,
    );
    expect(next).toEqual({
      temperature: 0.2,
      minP: 0.1,
      repeatPenalty: 1.3,
    });
  });

  it("recognises the sampling keys only", () => {
    expect(isSamplingKey("temperature")).toBe(true);
    expect(isSamplingKey("maxTokens")).toBe(true);
    expect(isSamplingKey("thinking")).toBe(false);
    expect(isSamplingKey("contextPrefetch")).toBe(false);
  });
});
