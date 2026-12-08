import {
  Cpu,
  HardDrive,
  TriangleAlert,
  Zap,
  type LucideIcon,
} from "lucide-react";

import { cn } from "../../lib/cn";
import type { FitTier, ModelFitEstimate } from "../../types";

const TONES: Record<
  FitTier,
  { className: string; icon: LucideIcon; hint: string }
> = {
  fits_vram: {
    className: "border-emerald-400/25 bg-emerald-400/10 text-emerald-300",
    icon: Zap,
    hint: "Runs fully on the GPU.",
  },
  ram_gpu_split: {
    className: "border-sky-400/25 bg-sky-400/10 text-sky-300",
    icon: Cpu,
    hint: "Offloads the layers that fit and keeps the rest in RAM.",
  },
  requires_ssd_streaming: {
    className: "border-amber-400/25 bg-amber-400/10 text-amber-300",
    icon: HardDrive,
    hint: "Exceeds RAM: stream the .jns from the SSD with janas-server.",
  },
  tight_or_slow: {
    className: "border-rose-400/25 bg-rose-500/10 text-rose-300",
    icon: TriangleAlert,
    hint: "Exceeds RAM and the drive is too slow to stream comfortably.",
  },
};

interface FitBadgeCopy {
  label: string;
  reason: string;
  hint: string;
}

/**
 * Badge and tooltip text for one fit estimate. The tiers are format-agnostic:
 * every file above RAM lands in a streaming tier, but only a `.jns` can stream
 * from the SSD. A GGUF is told to compile instead of being promised a path
 * llama.cpp does not have.
 */
export function fitBadgeCopy(
  fit: ModelFitEstimate,
  format?: string | null,
): FitBadgeCopy {
  const tone = TONES[fit.tier];
  if (format?.toLowerCase() !== "gguf" || !fit.uses_ssd_streaming) {
    return { label: fit.label, reason: fit.reason, hint: tone.hint };
  }
  return {
    label: "Exceeds RAM",
    reason: fit.reason
      .replace(
        "stream the .jns from the SSD with janas-server",
        "compile it to .jns to stream it from the SSD with janas-server",
      )
      .replace(
        "SSD streaming will be I/O-bound",
        "expect the slow drive to bottleneck .jns streaming",
      ),
    hint: "llama.cpp cannot load it until it is converted.",
  };
}

/** The four-tier fit verdict, shared by the Hub dialog and the local library. */
export function FitBadge({
  fit,
  format,
}: {
  fit: ModelFitEstimate | null | undefined;
  /** The file's format; only a .jns can stream from the SSD. */
  format?: string | null;
}) {
  if (!fit) return null;
  const tone = TONES[fit.tier];
  const Icon = tone.icon;
  const copy = fitBadgeCopy(fit, format);
  return (
    <span
      title={`${copy.label} — ${copy.reason} ${copy.hint}`}
      className={cn(
        "inline-flex items-center gap-1 rounded border px-1.5 py-0.5 text-[8px] font-medium",
        tone.className,
      )}
    >
      <Icon className="h-2.5 w-2.5" />
      {copy.label}
    </span>
  );
}
