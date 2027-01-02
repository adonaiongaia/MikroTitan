import {
  compressionPreset,
  estimatePatchTokens,
  fitDimensions,
  type ImageCompressionPreset,
} from "./imagePrep";

export const PDF_DEFAULT_DPI = 150;
export const PDF_MAX_PAGES = 10;
export const ATTACHMENT_LIMIT = 12;

/**
 * Mirror of the backend page-range parser for the selector's token estimate.
 * Throws a user-facing error when the range is malformed or out of bounds.
 */
export function parsePdfPageRange(
  spec: string,
  pageCount: number,
  maxPages: number,
): number[] {
  if (pageCount <= 0) throw new Error("That PDF has no pages to render.");
  const cap = Math.min(PDF_MAX_PAGES, Math.max(1, maxPages));
  const trimmed = spec.trim();
  if (!trimmed || trimmed.toLowerCase() === "all") {
    return Array.from({ length: Math.min(pageCount, cap) }, (_, index) => index + 1);
  }
  const pages: number[] = [];
  const seen = new Set<number>();
  const parseNumber = (raw: string): number => {
    const value = Number(raw.trim());
    if (!Number.isInteger(value)) {
      throw new Error("Use page numbers or ranges like 1-3, 5.");
    }
    if (value < 1 || value > pageCount) {
      throw new Error(`Page ${value} is outside this ${pageCount}-page PDF.`);
    }
    return value;
  };
  for (const part of trimmed.split(",")) {
    const value = part.trim();
    if (!value) continue;
    if (value.includes("-")) {
      const [startRaw, endRaw, ...rest] = value.split("-");
      if (rest.length || startRaw === undefined || endRaw === undefined) {
        throw new Error("Use page numbers or ranges like 1-3, 5.");
      }
      const start = parseNumber(startRaw);
      const end = parseNumber(endRaw);
      if (end < start) {
        throw new Error(`The range "${value}" ends before it starts.`);
      }
      for (let page = start; page <= end; page += 1) {
        if (pages.length >= cap) return pages;
        if (!seen.has(page)) {
          seen.add(page);
          pages.push(page);
        }
      }
    } else {
      if (pages.length >= cap) break;
      const page = parseNumber(value);
      if (!seen.has(page)) {
        seen.add(page);
        pages.push(page);
      }
    }
  }
  if (!pages.length) throw new Error("Choose at least one page.");
  return pages.slice(0, cap);
}

/** Estimate tokens for one A4 page rendered at `dpi` under the active preset. */
export function estimatePdfPageTokens(
  preset: ImageCompressionPreset,
  dpi = PDF_DEFAULT_DPI,
): number {
  const width = Math.round((8.27 * dpi));
  const height = Math.round((11.69 * dpi));
  const info = compressionPreset(preset);
  const target = fitDimensions(width, height, info.maxEdge);
  return estimatePatchTokens(target.width, target.height);
}

export function estimatePdfBatchTokens(
  pages: number,
  preset: ImageCompressionPreset,
  dpi = PDF_DEFAULT_DPI,
): number {
  return Math.max(0, pages) * estimatePdfPageTokens(preset, dpi);
}
