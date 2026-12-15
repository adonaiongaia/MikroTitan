import { describe, expect, it } from "vitest";

import { normalizeModelCardMarkdown } from "./modelCard";

describe("normalizeModelCardMarkdown", () => {
  it("turns a raw HTML image into Markdown", () => {
    const result = normalizeModelCardMarkdown(
      '<img width="400px" src="https://example.com/logo.png" alt="Model logo">',
    );
    expect(result).toBe("![Model logo](https://example.com/logo.png)");
  });

  it("turns a linked HTML image inside layout tags into a Markdown link", () => {
    const readme = `<div style="display: flex; gap: 5px">
    <a href="https://github.com/unslothai/unsloth/">
      <img
src="https://github.com/unslothai/unsloth/raw/main/images/unsloth%20new%20logo.png" width="133">
    </a>
  </div>`;
    const result = normalizeModelCardMarkdown(readme);
    expect(result).toContain(
      "\n[![](https://github.com/unslothai/unsloth/raw/main/images/unsloth%20new%20logo.png)](https://github.com/unslothai/unsloth/)\n",
    );
    expect(result).not.toMatch(/^[ \t]{4,}\[!\[/m);
    expect(result).not.toContain("<");
    expect(result).not.toContain(">");
  });

  it("unwraps Markdown images that sit inside raw HTML layout tags", () => {
    const result = normalizeModelCardMarkdown(
      '<p align="center">\n![Logo](https://example.com/logo.png)\n</p>',
    );
    expect(result).toContain("![Logo](https://example.com/logo.png)");
    expect(result).not.toContain("<p");
    expect(result).not.toContain("</p");
  });

  it("uses the fallback image inside a picture element", () => {
    const result = normalizeModelCardMarkdown(
      '<picture><source srcset="https://example.com/a.webp" type="image/webp"><img src="https://example.com/a.png" alt="A"></picture>',
    );
    expect(result).toBe("![A](https://example.com/a.png)");
  });

  it("keeps fenced code, inline code and comments unchanged", () => {
    const readme = [
      "```html",
      '<img src="https://example.com/fenced.png">',
      "```",
      "",
      'Inline `<img src="https://example.com/inline.png">` and <!-- <img src="https://example.com/comment.png"> -->',
      "",
      '<img src="https://example.com/real.png" alt="Real">',
    ].join("\n");
    const result = normalizeModelCardMarkdown(readme);
    expect(result).toContain('<img src="https://example.com/fenced.png">');
    expect(result).toContain('`<img src="https://example.com/inline.png">`');
    expect(result).toContain(
      '<!-- <img src="https://example.com/comment.png"> -->',
    );
    expect(result).toContain("![Real](https://example.com/real.png)");
  });

  it("drops images with unsafe schemes", () => {
    expect(
      normalizeModelCardMarkdown(
        '<img src="javascript:alert(1)" alt="bad"><img src="data:image/png;base64,abc">',
      ),
    ).toBe("");
  });

  it("decodes entities and escapes labels and risky destinations", () => {
    const result = normalizeModelCardMarkdown(
      '<img src="https://example.com/a_(b).png?x=1&amp;y=2" alt="A [bad]">',
    );
    expect(result).toBe(
      "![A \\[bad\\]](<https://example.com/a_(b).png?x=1&y=2>)",
    );
  });

  it("converts simple HTML anchors and drops unsafe ones", () => {
    const result = normalizeModelCardMarkdown(
      'Read the <a href="https://example.com/docs">docs</a> here. <a href="javascript:alert(1)">Bad</a>',
    );
    expect(result).toBe(
      "Read the [docs](https://example.com/docs) here. Bad",
    );
  });

  it("flattens an HTML table that carries pictures", () => {
    const result = normalizeModelCardMarkdown(
      '<table><tr><td><img src="https://example.com/a.png" alt="A"></td><td>Text</td></tr></table>',
    );
    expect(result).toContain("![A](https://example.com/a.png)");
    expect(result).toContain("Text");
    expect(result).not.toContain("<table");
    expect(result).not.toContain("<td");
  });

  it("keeps HTML list text as Markdown list items", () => {
    const result = normalizeModelCardMarkdown(
      '<ul><li><img src="https://example.com/a.png" alt="A"></li><li>Second</li></ul>',
    );
    expect(result).toContain("- ![A](https://example.com/a.png)");
    expect(result).toContain("- Second");
  });

  it("handles the picture header and linked badges from the Kimi K2.5 card", () => {
    // Real excerpt from huggingface.co/moonshotai/Kimi-K2.5 README.
    const readme = `<div align="center">
  <picture>
      <img src="figures/kimi-logo.png" width="30%" alt="Kimi K2.5">
  </picture>
</div>
<hr>
<div align="center" style="line-height:1">
  <a href="https://www.kimi.com" target="_blank"><img alt="Chat" src="https://img.shields.io/badge/%F0%9F%A4%96%20Chat-Kimi%20K2.5-ff6b6b?color=1783ff&logoColor=white"/></a>
</div>`;
    const result = normalizeModelCardMarkdown(readme);
    expect(result).toContain("![Kimi K2.5](figures/kimi-logo.png)");
    expect(result).toContain(
      "[![Chat](https://img.shields.io/badge/%F0%9F%A4%96%20Chat-Kimi%20K2.5-ff6b6b?color=1783ff&logoColor=white)](https://www.kimi.com)",
    );
    expect(result).toContain("---");
    expect(result).not.toContain("<picture");
    expect(result).not.toContain("<img");
    expect(result).not.toContain("<a ");
    expect(result).not.toContain("<div");
    expect(result).not.toContain("<hr");
  });

  it("flattens the linked image table from the Comfy-Org Krea-2 card", () => {
    // Real excerpt from huggingface.co/Comfy-Org/Krea-2 README.
    const readme = `<table>
<thead>
<tr><th align="center" valign="middle" style="text-align:center;vertical-align:middle">Workflow</th><th colspan="2" align="center" valign="middle" style="text-align:center;vertical-align:middle">Thumb</th></tr>
</thead>
<tbody>
<tr><td align="center" valign="middle" style="text-align:center;vertical-align:middle"><a href="https://github.com/Comfy-Org/workflow_templates/blob/main/templates/image_krea2_turbo_t2i.json">Krea-2: Text to Image</a></td><td colspan="2" align="center" valign="middle" style="text-align:center;vertical-align:middle"><a href="https://github.com/Comfy-Org/workflow_templates/blob/main/templates/image_krea2_turbo_t2i.json"><img src="https://raw.githubusercontent.com/Comfy-Org/workflow_templates/main/templates/image_krea2_turbo_t2i-1.webp" width="200" height="200" alt="Krea-2: Text to Image"></a></td></tr>
</tbody>
</table>`;
    const result = normalizeModelCardMarkdown(readme);
    expect(result).toContain(
      "[Krea-2: Text to Image](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/image_krea2_turbo_t2i.json)",
    );
    expect(result).toContain(
      "[![Krea-2: Text to Image](https://raw.githubusercontent.com/Comfy-Org/workflow_templates/main/templates/image_krea2_turbo_t2i-1.webp)](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/image_krea2_turbo_t2i.json)",
    );
    expect(result).not.toContain("<table");
    expect(result).not.toContain("<td");
    expect(result).not.toContain("<img");
  });

  it("handles the unquoted src from the Gemma 4 card", () => {
    // Real line from huggingface.co/google/gemma-4-E4B-it README.
    expect(
      normalizeModelCardMarkdown(
        "<img src=https://ai.google.dev/gemma/images/gemma4_banner.png>",
      ),
    ).toBe("![](https://ai.google.dev/gemma/images/gemma4_banner.png)");
  });

  it("unwraps raw HTML blockquotes around pictures", () => {
    const rawImage = normalizeModelCardMarkdown(
      '<blockquote>\n<img src="https://example.com/a.png" alt="A">\n</blockquote>',
    );
    expect(rawImage).toContain("![A](https://example.com/a.png)");
    expect(rawImage).not.toContain("<blockquote");

    const markdownImage = normalizeModelCardMarkdown(
      '<blockquote>\n![A](https://example.com/a.png)\n</blockquote>',
    );
    expect(markdownImage).toContain("![A](https://example.com/a.png)");
    expect(markdownImage).not.toContain("<blockquote");
  });

  it("unwraps raw HTML headings and definition lists around pictures", () => {
    const heading = normalizeModelCardMarkdown(
      '<h1 align="center"><img src="https://example.com/logo.png" alt="Logo"></h1>',
    );
    expect(heading).toContain("![Logo](https://example.com/logo.png)");
    expect(heading).not.toContain("<h1");

    const definition = normalizeModelCardMarkdown(
      '<dl><dt>Title</dt><dd><img src="https://example.com/a.png" alt="A"></dd></dl>',
    );
    expect(definition).toContain("Title");
    expect(definition).toContain("![A](https://example.com/a.png)");
    expect(definition).not.toContain("<dl");
    expect(definition).not.toContain("<dd");
  });

  it("removes a table caption when flattening a picture table", () => {
    const result = normalizeModelCardMarkdown(
      '<table><caption>Cap</caption><tr><td><img src="https://example.com/a.png" alt="A"></td></tr></table>',
    );
    expect(result).toContain("Cap");
    expect(result).toContain("![A](https://example.com/a.png)");
    expect(result).not.toContain("<caption");
    expect(result).not.toContain("<table");
  });

  it("keeps the link on a picture nested inside an anchor", () => {
    const result = normalizeModelCardMarkdown(
      '<a href="https://example.com/page"><picture><source srcset="https://example.com/a.webp" type="image/webp"><img src="https://example.com/a.png" alt="A"></picture></a>',
    );
    expect(result).toBe(
      "[![A](https://example.com/a.png)](https://example.com/page)",
    );
  });

  it("uses lazy and responsive image fallbacks", () => {
    expect(
      normalizeModelCardMarkdown(
        '<img src="data:image/gif;base64,R0lGOD" data-src="https://example.com/a.png" alt="A">',
      ),
    ).toBe("![A](https://example.com/a.png)");
    expect(
      normalizeModelCardMarkdown(
        '<img srcset="https://example.com/a.webp 1x, https://example.com/b.webp 2x" alt="A">',
      ),
    ).toBe("![A](https://example.com/a.webp)");
  });

  it("turns protocol-relative picture URLs into https", () => {
    expect(
      normalizeModelCardMarkdown(
        '<img src="//cdn.example.com/a.png" alt="A">',
      ),
    ).toBe("![A](https://cdn.example.com/a.png)");
  });
});
