import { Boxes } from "lucide-react";

import { cn } from "../../lib/cn";

/**
 * Short MoE copy for the model library row and the companion drawer.
 * Returns null for dense models so callers can render without a condition.
 */
export function moeBadgeCopy(
  moe: boolean,
  expertCount: number | null | undefined,
  expertUsedCount: number | null | undefined,
): { detail: string; title: string } | null {
  if (!moe) return null;
  const total =
    expertCount != null && expertCount > 0 ? expertCount : null;
  const active =
    expertUsedCount != null && expertUsedCount > 0 ? expertUsedCount : null;
  let detail = "";
  if (total !== null) {
    detail = `${total} expert${total === 1 ? "" : "s"}`;
    if (active !== null) detail += ` · ${active} active`;
  } else if (active !== null) {
    detail = `${active} active`;
  } else {
    detail = "expert weights";
  }
  return {
    detail,
    title: `Mixture-of-Experts: ${detail}. Auto-Tune enables Direct CPU MoE when this model needs a RAM + GPU split.`,
  };
}

/**
 * Header badge naming the MoE status and expert counts read from the GGUF
 * header, so users can see which models Auto-Tune runs with Direct CPU MoE.
 */
export function MoeBadge({
  moe,
  expertCount,
  expertUsedCount,
  className,
}: {
  moe: boolean;
  expertCount: number | null | undefined;
  expertUsedCount: number | null | undefined;
  className?: string;
}) {
  const copy = moeBadgeCopy(moe, expertCount, expertUsedCount);
  if (!copy) return null;
  return (
    <span
      title={copy.title}
      className={cn(
        "inline-flex items-center gap-1 rounded border border-cyan-400/25 bg-cyan-400/10 px-1.5 py-0.5 text-[8px] font-medium text-cyan-200",
        className,
      )}
    >
      <Boxes className="h-2.5 w-2.5" />
      MoE
      <span className="font-mono font-normal text-cyan-200/75">
        · {copy.detail}
      </span>
    </span>
  );
}
