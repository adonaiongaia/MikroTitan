/**
 * Client-side image preparation for vision models.
 *
 * Raw screenshots and camera photos waste context window with extra vision
 * patch tokens and disk space. Attachments run through an offscreen canvas at
 * a chosen preset before they enter the draft, so the composer token estimate,
 * the chat request and the saved asset all use the same dimensions.
 */

export type ImageCompressionPreset =
  | "balanced"
  | "token-saver"
  | "high-detail"
  | "original";

export interface ImageCompressionPresetInfo {
  id: ImageCompressionPreset;
  name: string;
  /** Longest edge in pixels; null keeps the input dimensions. */
  maxEdge: number | null;
  quality: number;
  description: string;
}

export const IMAGE_COMPRESSION_PRESETS: ImageCompressionPresetInfo[] = [
  {
    id: "balanced",
    name: "Auto / Balanced",
    maxEdge: 1280,
    quality: 0.85,
    description:
      "Max 1280 px on the longest edge at 0.85 quality. Keeps PNG transparency when present.",
  },
  {
    id: "token-saver",
    name: "Token Saver (High Compression)",
    maxEdge: 768,
    quality: 0.75,
    description: "Max 768 px at 0.75 quality. Best for large batches and small context windows.",
  },
  {
    id: "high-detail",
    name: "High Detail (OCR / Dense Text)",
    maxEdge: 1568,
    quality: 0.9,
    description:
      "Max 1568 px at 0.90 quality. Fits Qwen2.5-VL, Gemma 3 and LLaVA patch grids for dense text.",
  },
  {
    id: "original",
    name: "Original (Uncompressed)",
    maxEdge: null,
    quality: 1,
    description: "Bypass downscaling and keep the original image bytes.",
  },
];

export const DEFAULT_IMAGE_COMPRESSION: ImageCompressionPreset = "balanced";

export interface ImageSourceMeta {
  kind: "pdf";
  file_name: string;
  page: number;
}

export interface PreparedImage {
  name: string;
  data_url: string;
  tokens: number;
  width: number;
  height: number;
  original_width: number;
  original_height: number;
  bytes: number;
  original_bytes: number;
  mime: string;
  source?: ImageSourceMeta | null;
}

export interface ImageSavingsLike {
  width?: number;
  height?: number;
  original_width?: number;
  original_height?: number;
  tokens: number;
  bytes?: number;
  original_bytes?: number;
}

export function isImageCompressionPreset(
  value: unknown,
): value is ImageCompressionPreset {
  return IMAGE_COMPRESSION_PRESETS.some((preset) => preset.id === value);
}

export function compressionPreset(
  value: ImageCompressionPreset | undefined | null,
): ImageCompressionPresetInfo {
  return (
    IMAGE_COMPRESSION_PRESETS.find((preset) => preset.id === value) ??
    IMAGE_COMPRESSION_PRESETS[0]
  );
}

/** Scale to fit the longest edge without upscaling. */
export function fitDimensions(
  width: number,
  height: number,
  maxEdge: number | null,
): { width: number; height: number } {
  const sourceWidth = Math.max(1, Math.round(width));
  const sourceHeight = Math.max(1, Math.round(height));
  if (!maxEdge || maxEdge <= 0) {
    return { width: sourceWidth, height: sourceHeight };
  }
  const longest = Math.max(sourceWidth, sourceHeight);
  if (longest <= maxEdge) {
    return { width: sourceWidth, height: sourceHeight };
  }
  const scale = maxEdge / longest;
  return {
    width: Math.max(1, Math.round(sourceWidth * scale)),
    height: Math.max(1, Math.round(sourceHeight * scale)),
  };
}

/** Patch-token estimate shared with the composer badge and context budget. */
export function estimatePatchTokens(width: number, height: number): number {
  if (!Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) {
    return 0;
  }
  return Math.ceil(width / 28) * Math.ceil(height / 28) + 1;
}

/** True when any pixel is not fully opaque. */
export function hasAlphaChannel(pixels: ArrayLike<number>): boolean {
  for (let index = 3; index < pixels.length; index += 4) {
    if (pixels[index] < 255) return true;
  }
  return false;
}

/** Choose the encoded format. Alpha keeps PNG; otherwise WebP when available. */
export function chooseOutputMime(
  hasAlpha: boolean,
  supportsWebp: boolean,
): "image/png" | "image/webp" | "image/jpeg" {
  if (hasAlpha) return "image/png";
  return supportsWebp ? "image/webp" : "image/jpeg";
}

export function dataUrlBytes(dataUrl: string): number {
  const comma = dataUrl.indexOf(",");
  if (comma < 0) return 0;
  const payload = dataUrl.slice(comma + 1);
  const padding = payload.endsWith("==") ? 2 : payload.endsWith("=") ? 1 : 0;
  return Math.max(0, Math.floor((payload.length * 3) / 4) - padding);
}

export function mimeFromDataUrl(dataUrl: string): string {
  const match = /^data:([^;,]+)/i.exec(dataUrl);
  return match?.[1] ?? "image/png";
}

/** Compact tooltip/label such as `3840×2160 → 1280×720 · ~1197 tokens`. */
export function formatImageSavings(image: ImageSavingsLike): string {
  const width = image.width ?? image.original_width ?? 0;
  const height = image.height ?? image.original_height ?? 0;
  const originalWidth = image.original_width ?? width;
  const originalHeight = image.original_height ?? height;
  const resized = width !== originalWidth || height !== originalHeight;
  const dimensions = resized
    ? `${originalWidth}×${originalHeight} → ${width}×${height}`
    : `${width}×${height}`;
  return `${dimensions} · ~${image.tokens} tokens`;
}

function loadImageElement(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error("That image could not be decoded."));
    image.src = src;
  });
}

function readBlobDataUrl(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(new Error("Could not read that image."));
    reader.onload = () => resolve(String(reader.result));
    reader.readAsDataURL(blob);
  });
}

interface DecodedImage {
  width: number;
  height: number;
  source: CanvasImageSource;
  close?: () => void;
}

async function decodeBlob(blob: Blob): Promise<DecodedImage> {
  if (typeof createImageBitmap === "function") {
    try {
      const bitmap = await createImageBitmap(blob);
      return {
        width: bitmap.width,
        height: bitmap.height,
        source: bitmap,
        close: () => bitmap.close?.(),
      };
    } catch {
      // Fall through to the HTMLImageElement path.
    }
  }
  const url = URL.createObjectURL(blob);
  try {
    const image = await loadImageElement(url);
    return {
      width: image.naturalWidth || image.width,
      height: image.naturalHeight || image.height,
      source: image,
      close: () => URL.revokeObjectURL(url),
    };
  } catch (error) {
    URL.revokeObjectURL(url);
    throw error;
  }
}

async function decodeDataUrl(dataUrl: string): Promise<DecodedImage> {
  const image = await loadImageElement(dataUrl);
  return {
    width: image.naturalWidth || image.width,
    height: image.naturalHeight || image.height,
    source: image,
  };
}

let webpSupport: boolean | undefined;

function supportsWebp(): boolean {
  if (webpSupport !== undefined) return webpSupport;
  try {
    const probe = document.createElement("canvas");
    probe.width = 1;
    probe.height = 1;
    webpSupport = probe.toDataURL("image/webp", 0.8).startsWith("data:image/webp");
  } catch {
    webpSupport = false;
  }
  return webpSupport;
}

async function processDecoded(
  decoded: DecodedImage,
  originalDataUrl: string,
  originalBytes: number,
  originalMime: string,
  name: string,
  preset: ImageCompressionPreset,
  source?: ImageSourceMeta | null,
): Promise<PreparedImage> {
  try {
    const info = compressionPreset(preset);
    if (info.id === "original" || info.maxEdge === null) {
      return {
        name,
        data_url: originalDataUrl,
        tokens: estimatePatchTokens(decoded.width, decoded.height),
        width: decoded.width,
        height: decoded.height,
        original_width: decoded.width,
        original_height: decoded.height,
        bytes: originalBytes,
        original_bytes: originalBytes,
        mime: originalMime,
        source: source ?? null,
      };
    }
    const target = fitDimensions(decoded.width, decoded.height, info.maxEdge);
    const canvas = document.createElement("canvas");
    canvas.width = target.width;
    canvas.height = target.height;
    const context = canvas.getContext("2d", { willReadFrequently: true });
    if (!context) throw new Error("Could not prepare that image for the model.");
    context.drawImage(decoded.source, 0, 0, target.width, target.height);
    let hasAlpha = false;
    try {
      const pixels = context.getImageData(0, 0, target.width, target.height).data;
      hasAlpha = hasAlphaChannel(pixels);
    } catch {
      hasAlpha = false;
    }
    const mime = chooseOutputMime(hasAlpha, supportsWebp());
    const dataUrl = canvas.toDataURL(mime, info.quality);
    const bytes = dataUrlBytes(dataUrl);
    return {
      name,
      data_url: dataUrl,
      tokens: estimatePatchTokens(target.width, target.height),
      width: target.width,
      height: target.height,
      original_width: decoded.width,
      original_height: decoded.height,
      bytes,
      original_bytes: originalBytes,
      mime,
      source: source ?? null,
    };
  } finally {
    decoded.close?.();
  }
}

/** Prepare a picked/dropped image file for the draft. */
export async function prepareImage(
  file: File,
  preset: ImageCompressionPreset,
): Promise<PreparedImage> {
  const originalDataUrl = await readBlobDataUrl(file);
  const decoded = await decodeBlob(file);
  const originalMime = file.type || mimeFromDataUrl(originalDataUrl);
  return processDecoded(
    decoded,
    originalDataUrl,
    file.size,
    originalMime,
    file.name || "image",
    preset,
  );
}

/** Prepare a rendered PDF page (or any data URL) through the same pipeline. */
export async function prepareDataUrl(
  dataUrl: string,
  name: string,
  preset: ImageCompressionPreset,
  source?: ImageSourceMeta | null,
): Promise<PreparedImage> {
  const decoded = await decodeDataUrl(dataUrl);
  return processDecoded(
    decoded,
    dataUrl,
    dataUrlBytes(dataUrl),
    mimeFromDataUrl(dataUrl),
    name,
    preset,
    source,
  );
}
