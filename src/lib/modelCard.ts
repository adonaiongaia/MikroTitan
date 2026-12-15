/**
 * Hugging Face model cards often write pictures as raw HTML, for example
 * `<p align="center"><img src="..."></p>`. The details drawer keeps raw HTML
 * disabled for safety, so react-markdown would show those tags as text.
 * Rewrite the common picture markup as Markdown before rendering and leave
 * code blocks, inline code and HTML comments alone.
 */
export function normalizeModelCardMarkdown(readme: string): string {
  return mapOutsideFences(readme, (chunk) =>
    mapOutsideInlineCode(chunk, convertHtmlPictures),
  );
}

const IMG_TAG_SOURCE = String.raw`<img\b(?:[^>"']|"[^"]*"|'[^']*')*>`;
const ANCHOR_TAG_SOURCE = String.raw`<\/?a\b(?:[^>"']|"[^"]*"|'[^']*')*>`;
const LINKED_IMAGE_SOURCE = String.raw`<a\b((?:[^>"']|"[^"]*"|'[^']*')*)>\s*(<img\b(?:[^>"']|"[^"]*"|'[^']*')*>)\s*<\/a>`;
const ANCHOR_TEXT_SOURCE = String.raw`<a\b((?:[^>"']|"[^"]*"|'[^']*')*)>([^<>]*)<\/a>`;
const ANCHOR_IMAGE_CONTENT_SOURCE = String.raw`<a\b((?:[^>"']|"[^"]*"|'[^']*')*)>\s*((?:(?!<\/a>)[\s\S])*?!\[(?:(?!<\/a>)[\s\S])*?)\s*<\/a>`;
const WRAPPER_TAG_SOURCE = String.raw`<\/?(?:div|p|center|span|picture|source|figure|figcaption|details|summary|section|article|header|footer|main|ul|ol|li|blockquote|h[1-6]|dl|dt|dd|address|aside|nav)\b(?:[^>"']|"[^"]*"|'[^']*')*>`;
const TABLE_TAG_SOURCE = String.raw`<\/?(?:table|thead|tbody|tfoot|tr|td|th|caption|colgroup|col)\b(?:[^>"']|"[^"]*"|'[^']*')*>`;
const BLOCK_WRAPPER = /^<\/?(?:div|p|center|details|section|article|figure|blockquote|h[1-6]|dl|dt|dd|address|aside|nav)\b/i;
const NAMED_ENTITIES: Record<string, string> = {
  amp: "&",
  lt: "<",
  gt: ">",
  quot: '"',
  apos: "'",
  nbsp: " ",
};

function mapOutsideFences(
  text: string,
  transform: (chunk: string) => string,
): string {
  const lines = text.split("\n");
  const out: string[] = [];
  let buffer: string[] = [];
  let fence: { char: string; length: number } | null = null;

  const flush = () => {
    if (!buffer.length) return;
    out.push(transform(buffer.join("\n")));
    buffer = [];
  };

  for (const line of lines) {
    const marker = line.match(/^[ \t]{0,3}(`{3,}|~{3,})/);
    if (!fence) {
      if (marker) {
        flush();
        fence = { char: marker[1][0], length: marker[1].length };
        out.push(line);
      } else {
        buffer.push(line);
      }
      continue;
    }
    out.push(line);
    if (
      marker &&
      marker[1][0] === fence.char &&
      marker[1].length >= fence.length &&
      line.trim() === marker[1]
    ) {
      fence = null;
    }
  }
  flush();
  return out.join("\n");
}

function mapOutsideInlineCode(
  chunk: string,
  transform: (part: string) => string,
): string {
  const parts = chunk.split(/(``[\s\S]*?``|`[^`\n]*`|<!--[\s\S]*?-->)/g);
  return parts
    .map((part, index) => (index % 2 === 1 ? part : transform(part)))
    .join("");
}

function convertHtmlPictures(chunk: string): string {
  if (!/<[a-z!/]/i.test(chunk)) return chunk;

  let out = chunk.replace(
    new RegExp(LINKED_IMAGE_SOURCE, "gi"),
    (_match, attrs: string, imgTag: string) => {
      const image = imageToMarkdown(imgTag);
      if (!image) return "";
      const href = attribute(attrs, "href");
      const target = href ? anchorDestination(href) : null;
      return target ? `[${image}](${target})` : image;
    },
  );

  out = out.replace(
    new RegExp(ANCHOR_TEXT_SOURCE, "gi"),
    (_match, attrs: string, label: string) => {
      const text = decodeEntities(label).trim();
      if (!text) return "";
      const href = attribute(attrs, "href");
      const target = href ? anchorDestination(href) : null;
      return target ? `[${text}](${target})` : text;
    },
  );

  out = out.replace(new RegExp(IMG_TAG_SOURCE, "gi"), (tag) =>
    imageToMarkdown(tag),
  );
  out = out.replace(/<br\s*\/?>/gi, "\n");
  out = out.replace(/<hr\s*\/?>/gi, "\n\n---\n\n");

  // A remaining HTML block makes CommonMark keep its contents as text, so the
  // Markdown images inside it would not be parsed. Remove the layout tags
  // that usually wrap a model card header or badge. Anchor tags stay for the
  // next step so a nested image keeps its link.
  out = out.replace(new RegExp(WRAPPER_TAG_SOURCE, "gi"), (tag) => {
    if (/^<li\b/i.test(tag)) return "\n- ";
    if (/^<\/li>/i.test(tag)) return "\n";
    if (/^<\/?(?:ul|ol)\b/i.test(tag)) return "\n";
    return BLOCK_WRAPPER.test(tag) ? "\n" : "";
  });

  out = out.replace(
    new RegExp(ANCHOR_IMAGE_CONTENT_SOURCE, "gi"),
    (_match, attrs: string, inner: string) => {
      const content = inner.trim();
      if (!content) return "";
      const href = attribute(attrs, "href");
      const target = href ? anchorDestination(href) : null;
      return target ? `[${content}](${target})` : content;
    },
  );
  out = out.replace(new RegExp(ANCHOR_TAG_SOURCE, "gi"), "");

  // A table block would also hide any Markdown image inside it. Flatten only
  // HTML tables that actually carry a picture, so data tables stay as they are.
  out = out.replace(/<table\b[\s\S]*?<\/table>/gi, (table) => {
    if (!table.includes("![")) return table;
    return table
      .replace(/<\/t[dh]>\s*/gi, " · ")
      .replace(/<\/tr>\s*/gi, "\n")
      .replace(new RegExp(TABLE_TAG_SOURCE, "gi"), "")
      .trim();
  });

  // Indented HTML formatting would turn a converted picture into a Markdown
  // code block (four spaces). Clear that layout indent on picture lines only.
  out = out
    .split("\n")
    .map((line) =>
      /^(?:\t|[ \t]{4,})(?:!\[|\[!\[)/.test(line) ? line.trimStart() : line,
    )
    .join("\n");

  return out;
}

function imageToMarkdown(tag: string): string {
  const attrs = tag.replace(/^<img\b/i, "").replace(/\s*\/?>$/, "");
  const src = imageSource(attrs);
  if (!src) return "";
  const alt = escapeLabel(attribute(attrs, "alt") ?? "");
  return `![${alt}](${formatDestination(src)})`;
}

/** Prefer a safe src, then lazy-load and responsive fallbacks. */
function imageSource(attrs: string): string | null {
  for (const name of ["src", "data-src", "data-original"]) {
    const value = normalizedUrl(attribute(attrs, name));
    if (value && isSafeImageSrc(value)) return value;
  }
  const srcset = attribute(attrs, "srcset");
  if (srcset) {
    for (const entry of srcset.split(",")) {
      const value = normalizedUrl(entry.trim().split(/\s+/)[0]);
      if (value && isSafeImageSrc(value)) return value;
    }
  }
  return null;
}

function normalizedUrl(value: string | null): string | null {
  const trimmed = value?.trim();
  if (!trimmed) return null;
  return trimmed.startsWith("//") ? `https:${trimmed}` : trimmed;
}

function isSafeImageSrc(src: string): boolean {
  if (/[\u0000-\u001f\u007f]/.test(src)) return false;
  if (/^https?:\/\//i.test(src)) return true;
  return !/^[a-z][a-z0-9+.-]*:/i.test(src);
}

function anchorDestination(href: string): string | null {
  const trimmed = normalizedUrl(decodeEntities(href));
  if (!trimmed || /[\u0000-\u001f\u007f]/.test(trimmed)) return null;
  if (/^https?:\/\//i.test(trimmed) || trimmed.startsWith("#")) {
    return formatDestination(trimmed);
  }
  if (/^[a-z][a-z0-9+.-]*:/i.test(trimmed)) return null;
  return formatDestination(trimmed);
}

function formatDestination(url: string): string {
  const escaped = url
    .replace(/</g, "%3C")
    .replace(/>/g, "%3E")
    .replace(/\s/g, "%20");
  return /[()]/.test(escaped) ? `<${escaped}>` : escaped;
}

function escapeLabel(text: string): string {
  return text
    .replace(/\s+/g, " ")
    .trim()
    .replace(/([\\[\]])/g, "\\$1");
}

function attribute(attrs: string, name: string): string | null {
  const pattern = new RegExp(
    String.raw`(?:^|\s)${name}\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>` +
      "`" +
      String.raw`]+))`,
    "i",
  );
  const match = pattern.exec(attrs);
  if (!match) return null;
  return decodeEntities(match[1] ?? match[2] ?? match[3] ?? "").trim();
}

function decodeEntities(value: string): string {
  return value.replace(
    /&(#x?[0-9a-f]+|[a-z]+);/gi,
    (match, body: string) => {
      if (body[0] === "#") {
        const hex = body[1]?.toLowerCase() === "x";
        const code = Number.parseInt(
          hex ? body.slice(2) : body.slice(1),
          hex ? 16 : 10,
        );
        if (!Number.isFinite(code) || code <= 0 || code > 0x10ffff) {
          return match;
        }
        try {
          return String.fromCodePoint(code);
        } catch {
          return match;
        }
      }
      return NAMED_ENTITIES[body.toLowerCase()] ?? match;
    },
  );
}
