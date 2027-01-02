import { describe, expect, it } from "vitest";

import {
  chooseOutputMime,
  compressionPreset,
  estimatePatchTokens,
  fitDimensions,
  formatImageSavings,
  hasAlphaChannel,
  IMAGE_COMPRESSION_PRESETS,
} from "./imagePrep";
import {
  estimatePdfBatchTokens,
  estimatePdfPageTokens,
  parsePdfPageRange,
} from "./pdfVision";

describe("image compression presets", () => {
  it("resizes a 4K screenshot on the longest edge for every preset", () => {
    expect(fitDimensions(3840, 2160, compressionPreset("balanced").maxEdge)).toEqual({
      width: 1280,
      height: 720,
    });
    expect(fitDimensions(3840, 2160, compressionPreset("token-saver").maxEdge)).toEqual({
      width: 768,
      height: 432,
    });
    expect(fitDimensions(3840, 2160, compressionPreset("high-detail").maxEdge)).toEqual({
      width: 1568,
      height: 882,
    });
    expect(fitDimensions(3840, 2160, compressionPreset("original").maxEdge)).toEqual({
      width: 3840,
      height: 2160,
    });
  });

  it("handles portrait images and never upscales small images", () => {
    expect(fitDimensions(2160, 3840, 1280)).toEqual({ width: 720, height: 1280 });
    expect(fitDimensions(640, 480, 1280)).toEqual({ width: 640, height: 480 });
    expect(fitDimensions(640, 480, null)).toEqual({ width: 640, height: 480 });
  });

  it("exposes the requested preset dimensions and quality", () => {
    const byId = Object.fromEntries(
      IMAGE_COMPRESSION_PRESETS.map((preset) => [preset.id, preset]),
    );
    expect(byId["token-saver"]).toMatchObject({ maxEdge: 768, quality: 0.75 });
    expect(byId.balanced).toMatchObject({ maxEdge: 1280, quality: 0.85 });
    expect(byId["high-detail"]).toMatchObject({ maxEdge: 1568, quality: 0.9 });
    expect(byId.original.maxEdge).toBeNull();
  });
});

describe("alpha channel and output format", () => {
  it("detects a transparent pixel and keeps PNG for alpha images", () => {
    const opaque = new Uint8ClampedArray([10, 20, 30, 255, 40, 50, 60, 255]);
    const transparent = new Uint8ClampedArray([10, 20, 30, 255, 40, 50, 60, 128]);
    expect(hasAlphaChannel(opaque)).toBe(false);
    expect(hasAlphaChannel(transparent)).toBe(true);
    expect(chooseOutputMime(true, true)).toBe("image/png");
    expect(chooseOutputMime(true, false)).toBe("image/png");
  });

  it("uses WebP or JPEG for opaque images", () => {
    expect(chooseOutputMime(false, true)).toBe("image/webp");
    expect(chooseOutputMime(false, false)).toBe("image/jpeg");
  });
});

describe("patch-token estimates", () => {
  it("computes tokens from the downscaled dimensions", () => {
    const original = estimatePatchTokens(3840, 2160);
    const balanced = estimatePatchTokens(1280, 720);
    const tokenSaver = estimatePatchTokens(768, 432);
    expect(original).toBe(10765);
    expect(balanced).toBe(1197);
    expect(tokenSaver).toBe(449);
    expect(tokenSaver).toBeLessThan(balanced);
    expect(balanced).toBeLessThan(original);
  });

  it("handles invalid dimensions and formats savings text", () => {
    expect(estimatePatchTokens(0, 720)).toBe(0);
    expect(
      formatImageSavings({
        width: 1280,
        height: 720,
        original_width: 3840,
        original_height: 2160,
        tokens: 1197,
      }),
    ).toBe("3840×2160 → 1280×720 · ~1197 tokens");
    expect(formatImageSavings({ width: 640, height: 480, tokens: 400 })).toBe(
      "640×480 · ~400 tokens",
    );
  });
});

describe("PDF page selection estimates", () => {
  it("parses ranges and caps pages at the limit", () => {
    expect(parsePdfPageRange("1-3, 5", 10, 10)).toEqual([1, 2, 3, 5]);
    expect(parsePdfPageRange("all", 30, 10)).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
    expect(parsePdfPageRange("1-20", 30, 4)).toEqual([1, 2, 3, 4]);
    expect(() => parsePdfPageRange("0", 10, 10)).toThrow();
    expect(() => parsePdfPageRange("4-2", 10, 10)).toThrow();
  });

  it("estimates total page tokens under a preset", () => {
    const balanced = estimatePdfPageTokens("balanced");
    const tokenSaver = estimatePdfPageTokens("token-saver");
    const highDetail = estimatePdfPageTokens("high-detail");
    expect(tokenSaver).toBeLessThan(balanced);
    expect(highDetail).toBeGreaterThan(balanced);
    expect(estimatePdfBatchTokens(3, "balanced")).toBe(balanced * 3);
  });
});
