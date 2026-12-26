import { remoteHostLabel } from "../../lib/remoteLink";
import type { EngineKind, EngineStatus } from "../../types";
import { StatusPill } from "./StatusPill";

interface EngineStatusPillProps {
  kind: EngineKind | null | undefined;
  status: EngineStatus;
  detail?: string;
  /** Name and base URL of the selected Remote Link profile. */
  profileName?: string | null;
  baseUrl?: string | null;
  className?: string;
}

/**
 * Header, sidebar and engine-panel status pill. Local engines keep the plain
 * Ready/Disconnected pill; Link mode names the selected profile and host.
 */
export function EngineStatusPill({
  kind,
  status,
  detail,
  profileName,
  baseUrl,
  className,
}: EngineStatusPillProps) {
  if (kind === "remote") {
    const name = profileName?.trim() ?? "";
    const host = baseUrl?.trim() ? remoteHostLabel(baseUrl) : "";
    const prefix =
      status === "ready"
        ? "Linked"
        : status === "loading_model"
          ? "Connecting"
          : status === "indexing"
            ? "Indexing"
            : "Link";
    const label = name
      ? `${prefix}: ${name}${host ? ` • ${host}` : ""}`
      : host
        ? `Link • ${host}`
        : "Link";
    return (
      <StatusPill
        status={status}
        detail={detail ?? label}
        label={label}
        className={className}
      />
    );
  }
  return <StatusPill status={status} detail={detail} className={className} />;
}
