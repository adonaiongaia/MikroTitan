import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import { ModelCardMarkdown } from "./ModelDetailsDrawer";

describe("ModelCardMarkdown", () => {
  it("renders raw HTML card pictures through the card image loader", () => {
    const html = renderToStaticMarkup(
      <ModelCardMarkdown
        repo="unsloth/Qwen3.5-4B-GGUF"
        readme={
          '<p align="center">\n<a href="https://github.com/unslothai/unsloth/"><img src="https://example.com/logo.png" alt="Logo"></a>\n</p>'
        }
      />,
    );
    expect(html).not.toContain("&lt;img");
    expect(html).not.toContain("&lt;p");
    expect(html).not.toContain("![Logo]");
    expect(html).toContain('href="https://github.com/unslothai/unsloth/"');
    expect(html).toContain('aria-hidden="true"');
  });

  it("keeps indented HTML card pictures out of a code block", () => {
    const html = renderToStaticMarkup(
      <ModelCardMarkdown
        repo="unsloth/Qwen3.5-4B-GGUF"
        readme={`<div style="display: flex; gap: 5px">
    <a href="https://github.com/unslothai/unsloth/">
      <img
src="https://github.com/unslothai/unsloth/raw/main/images/unsloth%20new%20logo.png" width="133">
    </a>
  </div>`}
      />,
    );
    expect(html).not.toContain("<pre");
    expect(html).toContain('href="https://github.com/unslothai/unsloth/"');
    expect(html).toContain('aria-hidden="true"');
  });

  it("renders the real Kimi K2.5 HTML picture header and badges", () => {
    const html = renderToStaticMarkup(
      <ModelCardMarkdown
        repo="moonshotai/Kimi-K2.5"
        readme={`<div align="center">
  <picture>
      <img src="figures/kimi-logo.png" width="30%" alt="Kimi K2.5">
  </picture>
</div>
<hr>
<div align="center" style="line-height:1">
  <a href="https://www.kimi.com" target="_blank"><img alt="Chat" src="https://img.shields.io/badge/%F0%9F%A4%96%20Chat-Kimi%20K2.5-ff6b6b?color=1783ff&logoColor=white"/></a>
</div>`}
      />,
    );
    expect(html).not.toContain("<pre");
    expect(html).not.toContain("&lt;picture");
    expect(html).not.toContain("&lt;img");
    expect(html).not.toContain("![Kimi K2.5]");
    expect(html).toContain('href="https://www.kimi.com"');
    expect((html.match(/aria-hidden="true"/g) ?? []).length).toBe(2);
  });

  it("renders pictures from a real Comfy-Org HTML table", () => {
    const html = renderToStaticMarkup(
      <ModelCardMarkdown
        repo="Comfy-Org/Krea-2"
        readme={`<table>
<thead>
<tr><th align="center" valign="middle" style="text-align:center;vertical-align:middle">Workflow</th><th colspan="2" align="center" valign="middle" style="text-align:center;vertical-align:middle">Thumb</th></tr>
</thead>
<tbody>
<tr><td align="center" valign="middle" style="text-align:center;vertical-align:middle"><a href="https://github.com/Comfy-Org/workflow_templates/blob/main/templates/image_krea2_turbo_t2i.json">Krea-2: Text to Image</a></td><td colspan="2" align="center" valign="middle" style="text-align:center;vertical-align:middle"><a href="https://github.com/Comfy-Org/workflow_templates/blob/main/templates/image_krea2_turbo_t2i.json"><img src="https://raw.githubusercontent.com/Comfy-Org/workflow_templates/main/templates/image_krea2_turbo_t2i-1.webp" width="200" height="200" alt="Krea-2: Text to Image"></a></td></tr>
</tbody>
</table>`}
      />,
    );
    expect(html).not.toContain("<pre");
    expect(html).not.toContain("&lt;table");
    expect(html).not.toContain("&lt;img");
    expect(html).not.toContain("![Krea-2");
    expect(html).toContain('href="https://github.com/Comfy-Org/workflow_templates/blob/main/templates/image_krea2_turbo_t2i.json"');
    expect((html.match(/aria-hidden="true"/g) ?? []).length).toBe(1);
  });

  it("renders pictures inside quotes, headings and captioned tables", () => {
    const html = renderToStaticMarkup(
      <ModelCardMarkdown
        repo="example/card"
        readme={`<blockquote>
<img src="https://example.com/quote.png" alt="Quote">
</blockquote>
<h1 align="center"><img src="https://example.com/logo.png" alt="Logo"></h1>
<table><caption>Cap</caption><tr><td><img src="https://example.com/table.png" alt="Table"></td></tr></table>`}
      />,
    );
    expect(html).not.toContain("<pre");
    expect(html).not.toContain("&lt;blockquote");
    expect(html).not.toContain("&lt;h1");
    expect(html).not.toContain("&lt;caption");
    expect(html).not.toContain("&lt;img");
    expect(html).not.toContain("![Quote]");
    expect((html.match(/aria-hidden="true"/g) ?? []).length).toBe(3);
  });

  it("does not render an unsafe HTML image source", () => {
    const html = renderToStaticMarkup(
      <ModelCardMarkdown
        repo="unsloth/Qwen3.5-4B-GGUF"
        readme={'<img src="javascript:alert(1)" alt="Bad">'}
      />,
    );
    expect(html).not.toContain("javascript:");
    expect(html).not.toContain("aria-hidden=\"true\"");
  });
});
