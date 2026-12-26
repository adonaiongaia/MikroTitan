// @vitest-environment jsdom
import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, describe, expect, it } from "vitest";

import { EngineStatusPill } from "./EngineStatusPill";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT =
  true;

let root: Root | null = null;
let container: HTMLDivElement;

afterEach(async () => {
  if (root) {
    await act(async () => {
      root?.unmount();
    });
    root = null;
  }
  container?.remove();
});

async function render(node: React.ReactNode) {
  container = document.createElement("div");
  document.body.appendChild(container);
  root = createRoot(container);
  await act(async () => {
    root?.render(node);
  });
}

describe("EngineStatusPill", () => {
  it("names the Link profile and host in Link mode", async () => {
    await render(
      <EngineStatusPill
        kind="remote"
        status="ready"
        detail="Remote endpoint ready"
        profileName="Home LAN"
        baseUrl="http://192.168.1.50:8080/v1"
      />,
    );
    expect(container.textContent).toContain(
      "Linked: Home LAN • 192.168.1.50:8080",
    );
    expect(container.querySelector("span")?.getAttribute("title")).toBe(
      "Remote endpoint ready",
    );
  });

  it("shows Connecting while the Link is loading", async () => {
    await render(
      <EngineStatusPill
        kind="remote"
        status="loading_model"
        detail="Connecting"
        profileName="Home LAN"
        baseUrl="http://192.168.1.50:8080/v1"
      />,
    );
    expect(container.textContent).toContain(
      "Connecting: Home LAN • 192.168.1.50:8080",
    );
    expect(container.textContent).not.toContain("Linked");
  });

  it("does not claim to be Linked while the Link is stopped", async () => {
    await render(
      <EngineStatusPill
        kind="remote"
        status="disconnected"
        detail="Engine stopped"
        profileName="Home LAN"
        baseUrl="http://192.168.1.50:8080/v1"
      />,
    );
    expect(container.textContent).toContain(
      "Link: Home LAN • 192.168.1.50:8080",
    );
    expect(container.textContent).not.toContain("Linked");
  });

  it("keeps the standard status word for local engines", async () => {
    await render(
      <EngineStatusPill
        kind="janas"
        status="loading_model"
        profileName="Home LAN"
        baseUrl="http://192.168.1.50:8080/v1"
      />,
    );
    expect(container.textContent).toContain("Loading Model");
    expect(container.textContent).not.toContain("Linked");
  });

  it("falls back to Link when no profile name is set", async () => {
    await render(
      <EngineStatusPill
        kind="remote"
        status="disconnected"
        baseUrl="http://localhost:11434/v1"
      />,
    );
    expect(container.textContent).toContain("Link • localhost:11434");
  });
});
