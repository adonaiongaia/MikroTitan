import { useCallback, useEffect, useState } from "react";
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  Copy,
  Cpu,
  Gauge,
  Info,
  RefreshCw,
  XCircle,
} from "lucide-react";

import { api } from "../../lib/api";
import { cn } from "../../lib/cn";
import { errorMessage, formatBytes } from "../../lib/format";
import type {
  GpuDoctorCheck,
  GpuDoctorReport,
  GpuDoctorStatus,
} from "../../types";
import { Button } from "../ui/Button";

const STATUS_STYLES: Record<GpuDoctorStatus, string> = {
  ok: "border-emerald-400/20 bg-emerald-400/5 text-emerald-300",
  warn: "border-amber-400/20 bg-amber-400/5 text-amber-300",
  fail: "border-rose-400/20 bg-rose-400/5 text-rose-300",
  info: "border-sky-400/20 bg-sky-400/5 text-sky-300",
};

const STATUS_ICONS: Record<GpuDoctorStatus, typeof CheckCircle2> = {
  ok: CheckCircle2,
  warn: AlertTriangle,
  fail: XCircle,
  info: Info,
};

const STATUS_LABELS: Record<GpuDoctorStatus, string> = {
  ok: "healthy",
  warn: "caveat",
  fail: "blocked",
  info: "info",
};

function CheckRow({ check }: { check: GpuDoctorCheck }) {
  const Icon = STATUS_ICONS[check.status];
  return (
    <div className="rounded-xl border border-white/5 bg-white/[0.02] px-3 py-2.5">
      <div className="flex items-start gap-2.5">
        <span
          className={cn(
            "mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full border",
            STATUS_STYLES[check.status],
          )}
        >
          <Icon className="h-3 w-3" />
        </span>
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <p className="text-[10.5px] font-medium text-slate-200">
              {check.label}
            </p>
            <span
              className={cn(
                "text-[8px] uppercase tracking-wider",
                check.status === "ok"
                  ? "text-emerald-300/70"
                  : check.status === "warn"
                    ? "text-amber-300/80"
                    : check.status === "fail"
                      ? "text-rose-300/80"
                      : "text-sky-300/70",
              )}
            >
              {STATUS_LABELS[check.status]}
            </span>
          </div>
          <p className="mt-1 text-[9.5px] leading-4 text-slate-500">
            {check.detail}
          </p>
          {check.fix ? (
            <p className="mt-1.5 rounded-lg border border-acid-400/10 bg-acid-400/[0.03] px-2 py-1.5 text-[9px] leading-4 text-acid-200/80">
              {check.fix}
            </p>
          ) : null}
        </div>
      </div>
    </div>
  );
}

export function GpuDoctorPanel() {
  const [report, setReport] = useState<GpuDoctorReport | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

  const run = useCallback(async () => {
    setBusy(true);
    setError(null);
    try {
      setReport(await api.runGpuDoctor());
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(false);
    }
  }, []);

  useEffect(() => {
    void run();
  }, [run]);

  useEffect(() => {
    if (!copied) return;
    const timer = window.setTimeout(() => setCopied(false), 1_500);
    return () => window.clearTimeout(timer);
  }, [copied]);

  const copy = async () => {
    if (!report) return;
    try {
      await navigator.clipboard.writeText(JSON.stringify(report, null, 2));
      setCopied(true);
    } catch {
      setError("Could not copy the report to the clipboard.");
    }
  };

  const overall = report?.overall ?? "info";
  const gpuName =
    report?.hardware.gpu_name ??
    report?.gpus.find((gpu) => gpu.name.trim())?.name ??
    "No GPU detected";
  const totalVram = report?.hardware.vram_total_bytes ?? 0;
  const freeVram = report?.hardware.vram_free_bytes ?? 0;

  return (
    <section className="panel p-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h3 className="text-[12px] font-semibold text-white">GPU doctor</h3>
          <p className="mt-1 text-[10px] leading-4 text-slate-600">
            Checks the GPU, driver, installed llama.cpp backend, CUDA runtime,
            offload, VRAM headroom and last launch. Nothing leaves this machine.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <span
            className={cn(
              "inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[9px] font-medium uppercase tracking-wider",
              STATUS_STYLES[overall],
            )}
          >
            {overall === "ok" ? (
              <CheckCircle2 className="h-3 w-3" />
            ) : overall === "warn" ? (
              <AlertTriangle className="h-3 w-3" />
            ) : overall === "fail" ? (
              <XCircle className="h-3 w-3" />
            ) : (
              <Info className="h-3 w-3" />
            )}
            {report ? STATUS_LABELS[overall] : "checking"}
          </span>
          <Button
            size="sm"
            variant="secondary"
            busy={busy}
            onClick={() => void run()}
            icon={<RefreshCw className="h-3.5 w-3.5" />}
          >
            Run check
          </Button>
        </div>
      </div>

      {error ? (
        <div className="mt-3 rounded-lg border border-rose-400/20 bg-rose-500/5 px-3 py-2 text-[10px] text-rose-300">
          {error}
        </div>
      ) : null}

      {report ? (
        <>
          <div className="mt-3 rounded-xl border border-white/5 bg-white/[0.02] px-3 py-2.5">
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5">
              <span className="inline-flex items-center gap-1.5 text-[10.5px] text-slate-300">
                <Cpu className="h-3.5 w-3.5 text-slate-500" />
                {gpuName}
              </span>
              <span className="inline-flex items-center gap-1.5 text-[9.5px] text-slate-600">
                <Gauge className="h-3 w-3" />
                {totalVram > 0
                  ? `${formatBytes(freeVram)} free of ${formatBytes(totalVram)}`
                  : "VRAM total unavailable"}
              </span>
              <span className="text-[9.5px] text-slate-600">
                preferred {report.preferred_backend || "unknown"} · installed{" "}
                {report.installed_backend}
              </span>
              {report.active_engine ? (
                <span className="text-[9.5px] text-slate-600">
                  running {report.active_engine.kind} ·{" "}
                  {report.active_engine.model}
                </span>
              ) : (
                <span className="text-[9.5px] text-slate-600">
                  engine not running
                </span>
              )}
            </div>
            <p
              className={cn(
                "mt-2 text-[10px] leading-4",
                overall === "fail"
                  ? "text-rose-200/80"
                  : overall === "warn"
                    ? "text-amber-200/80"
                    : "text-slate-400",
              )}
            >
              {report.summary}
            </p>
          </div>

          <div className="mt-2 grid gap-1.5">
            {report.checks.map((check) => (
              <CheckRow key={check.id} check={check} />
            ))}
          </div>

          <div className="mt-2 flex items-center justify-between gap-2">
            <p className="text-[8.5px] text-slate-700">
              Checked {new Date(report.generated_at_ms).toLocaleTimeString()}
              {report.installed_asset ? ` · ${report.installed_asset}` : ""}
            </p>
            <Button
              size="sm"
              variant="ghost"
              onClick={() => void copy()}
              icon={
                copied ? (
                  <Check className="h-3.5 w-3.5" />
                ) : (
                  <Copy className="h-3.5 w-3.5" />
                )
              }
            >
              {copied ? "Copied" : "Copy report"}
            </Button>
          </div>
        </>
      ) : (
        <p className="mt-3 text-[10px] text-slate-600">
          {busy ? "Checking the GPU path…" : "No report yet."}
        </p>
      )}
    </section>
  );
}
