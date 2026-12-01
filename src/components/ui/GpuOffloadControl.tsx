import { useEffect, useState } from "react";

import { api } from "../../lib/api";

const ALL_LAYERS = 999;
/** Mirror of `settings::AUTO_GPU_LAYERS`: let the engine fit the offload. */
export const AUTO_GPU_LAYERS = -1;

function useGgufLayerCount(modelPath: string) {
  const [layerCount, setLayerCount] = useState<number | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    let cancelled = false;
    const trimmed = modelPath.trim();
    setLayerCount(null);

    if (!trimmed.toLowerCase().endsWith(".gguf")) {
      setLoading(false);
      return;
    }

    setLoading(true);
    const timer = window.setTimeout(() => {
      void api
        .inspectGgufModel(trimmed)
        .then((info) => {
          if (cancelled) return;
          setLayerCount(
            info.layer_count !== null && info.layer_count > 0
              ? info.layer_count
              : null,
          );
        })
        .catch(() => {
          if (!cancelled) setLayerCount(null);
        })
        .finally(() => {
          if (!cancelled) setLoading(false);
        });
    }, 250);

    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [modelPath]);

  return { layerCount, loading };
}

interface GpuOffloadControlProps {
  modelPath: string;
  value: number;
  onChange: (value: number) => void;
  disabled?: boolean;
}

/**
 * `--n-gpu-layers` control bounded by the selected GGUF's real block count.
 *
 * Auto is the default and must be sent as the literal `auto`: an explicit
 * number disables llama.cpp's own `--fit` pass, which is how a GPU-capable
 * machine ends up computing entirely on the CPU. 0 stays an explicit
 * CPU-only choice.
 */
export function GpuOffloadControl({
  modelPath,
  value,
  onChange,
  disabled = false,
}: GpuOffloadControlProps) {
  const { layerCount, loading } = useGgufLayerCount(modelPath);
  const limit = layerCount ?? ALL_LAYERS;
  const isAuto = value < 0;
  const displayValue = isAuto
    ? limit
    : Math.min(limit, Math.max(0, Math.round(value)));

  useEffect(() => {
    if (!isAuto && value !== displayValue) onChange(displayValue);
  }, [displayValue, isAuto, onChange, value]);

  const setValue = (next: number) => {
    const rounded = Number.isFinite(next) ? Math.round(next) : 0;
    onChange(Math.min(limit, Math.max(0, rounded)));
  };

  const hint = loading
    ? "Reading GGUF layer count…"
    : isAuto
      ? "Auto: llama.cpp fits as many layers and as much KV cache as this machine's VRAM can hold when the model loads. Choose a number, or 0, to pin the launch."
      : layerCount !== null
        ? `${layerCount} layers detected in this model. 0 keeps all layers on the CPU.`
        : modelPath.trim().toLowerCase().endsWith(".gguf")
          ? "Could not read this file's layer count. 999 asks llama.cpp for every layer."
          : "Select a GGUF model to read its layer count. 999 asks llama.cpp for every layer.";

  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between gap-2">
        <button
          type="button"
          role="switch"
          aria-checked={isAuto}
          aria-label="Fit GPU offload automatically"
          disabled={disabled}
          onClick={() => onChange(isAuto ? limit : AUTO_GPU_LAYERS)}
          className={
            isAuto
              ? "rounded-lg border border-acid-400/30 bg-acid-400/10 px-2 py-1 text-[9.5px] font-medium text-acid-200 transition disabled:opacity-40"
              : "rounded-lg border border-white/10 bg-white/5 px-2 py-1 text-[9.5px] text-slate-400 transition hover:bg-white/10 disabled:opacity-40"
          }
        >
          Auto · fit to VRAM
        </button>
        <span className="font-mono text-[9px] text-slate-600">
          {isAuto ? "auto" : `${displayValue} / ${limit}`}
        </span>
      </div>
      <div className="flex items-center gap-3">
        <input
          type="range"
          className="range-acid min-w-0 flex-1"
          min={0}
          max={limit}
          step={1}
          value={displayValue}
          disabled={disabled || isAuto}
          onChange={(event) => setValue(Number(event.target.value))}
          aria-label="GPU layers to offload"
          aria-valuetext={
            isAuto ? "Auto" : `${displayValue} of ${limit} layers`
          }
        />
        <div className="flex shrink-0 items-center gap-1.5">
          <input
            type="number"
            min={0}
            max={limit}
            step={1}
            value={displayValue}
            disabled={disabled || isAuto}
            onChange={(event) => setValue(Number(event.target.value))}
            className="field !w-16 !px-2 !py-1.5 text-right font-mono text-[11px]"
            aria-label="GPU layers to offload value"
          />
          <span className="font-mono text-[9px] text-slate-600">/ {limit}</span>
        </div>
      </div>
      <p className="text-[9.5px] leading-4 text-slate-600">{hint}</p>
    </div>
  );
}
