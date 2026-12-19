import { useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  Cpu,
  Loader2,
  Play,
  RotateCcw,
  X,
} from "lucide-react";

import { api } from "../../lib/api";
import { cn } from "../../lib/cn";
import { errorMessage } from "../../lib/format";
import {
  calibrationPassLabel,
  calibrationPercent,
  calibrationPrimaryAction,
  calibrationStatusLabel,
  formatCalibrationDuration,
} from "../../lib/janasCalibration";
import type { JanasCalibrationState } from "../../types";

type CalibrationAction = "calibrate" | "retune" | "stop" | "keep";

const POLL_RUNNING_MS = 1_000;
const POLL_IDLE_MS = 4_000;

function statusTone(state: JanasCalibrationState): string {
  if (state.running) {
    return "border-sky-400/30 bg-sky-400/10 text-sky-200";
  }
  if (state.tuned >= 2) {
    return "border-acid-400/30 bg-acid-400/10 text-acid-200";
  }
  if (state.tuned === 1 || state.hardware === "changed") {
    return "border-amber-400/30 bg-amber-400/10 text-amber-200";
  }
  return "border-white/10 bg-white/[0.04] text-slate-400";
}

/**
 * Explicit Janas machine calibration using janas-server's own routes.
 * Opening this card only polls status. It never starts a run by itself.
 */
export function JanasCalibrationCard({
  ready,
  supported,
  streaming,
  manualPlacement,
}: {
  /** Janas is the running engine, has a process and is Ready. */
  ready: boolean;
  /** The probed Janas build advertises `--calibrate`. */
  supported: boolean;
  /** A chat or agent reply is still using the engine. */
  streaming: boolean;
  /** Prompt/Reply/Drafts device placement is set by hand. */
  manualPlacement: boolean;
}) {
  const [state, setState] = useState<JanasCalibrationState | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [busyAction, setBusyAction] = useState<CalibrationAction | null>(null);
  const previousRunning = useRef(false);
  const pollNow = useRef<(() => void) | null>(null);

  useEffect(() => {
    setState(null);
    setError(null);
    setNotice(null);
    setLoading(false);
    previousRunning.current = false;
    if (!ready || !supported) return;

    let disposed = false;
    let timer: number | null = null;
    let sequence = 0;

    const poll = async () => {
      if (timer !== null) {
        window.clearTimeout(timer);
        timer = null;
      }
      if (disposed) return;
      const current = ++sequence;
      try {
        const next = await api.getJanasCalibration();
        if (disposed || current !== sequence) return;
        setState(next);
        setError(null);
        setLoading(false);
        timer = window.setTimeout(
          () => void poll(),
          next.running ? POLL_RUNNING_MS : POLL_IDLE_MS,
        );
      } catch (err) {
        if (disposed || current !== sequence) return;
        setError(errorMessage(err));
        setLoading(false);
        timer = window.setTimeout(() => void poll(), POLL_IDLE_MS);
      }
    };

    pollNow.current = () => void poll();
    setLoading(true);
    void poll();
    return () => {
      disposed = true;
      pollNow.current = null;
      if (timer !== null) window.clearTimeout(timer);
    };
  }, [ready, supported]);

  // Detect the running -> stopped transition so a stop or finish gets a notice.
  useEffect(() => {
    if (!state) {
      previousRunning.current = false;
      return;
    }
    const wasRunning = previousRunning.current;
    previousRunning.current = state.running;
    if (wasRunning && !state.running) {
      setNotice(
        state.tuned >= 2
          ? "Calibration finished. Janas uses the new choices now and saved them for the next start."
          : "Calibration stopped. The passes already measured are kept; continue when you are ready.",
      );
    }
  }, [state]);

  const run = async (action: CalibrationAction) => {
    if (busyAction) return;
    setBusyAction(action);
    setError(null);
    setNotice(null);
    try {
      const next =
        action === "calibrate"
          ? await api.startJanasCalibration(false)
          : action === "retune"
            ? await api.startJanasCalibration(true)
            : action === "stop"
              ? await api.stopJanasCalibration()
              : await api.acceptJanasCalibrationHardware();
      setState(next);
      if (action === "keep") {
        setNotice("Kept the current tuning choices for this hardware.");
      } else if (action === "calibrate" || action === "retune") {
        setNotice(
          "Calibration requested. Keep this machine idle for accurate results.",
        );
      }
      pollNow.current?.();
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusyAction(null);
    }
  };

  const busy = busyAction !== null;
  const progress = calibrationPercent(state);
  const hardwareChanged =
    Boolean(state) && !state?.running && state?.hardware === "changed";
  const primary = calibrationPrimaryAction(state);

  return (
    <section className="overflow-hidden rounded-xl border border-white/[0.06] bg-white/[0.015]">
      <div className="flex items-center gap-2 px-3 py-2">
        <Cpu className="h-3 w-3 shrink-0 text-slate-500" />
        <span className="text-[9px] font-semibold uppercase tracking-[0.16em] text-slate-300">
          Machine calibration
        </span>
        {ready && supported && state ? (
          <span
            className={cn(
              "ml-auto shrink-0 rounded-full border px-2 py-0.5 text-[8.5px] font-medium",
              statusTone(state),
            )}
          >
            {calibrationStatusLabel(state)}
          </span>
        ) : null}
      </div>
      <div className="space-y-2.5 border-t border-white/[0.06] px-3 py-3">
        {!ready ? (
          <p className="text-[9.5px] leading-4 text-slate-500">
            Start Janas with a model and wait for{" "}
            <span className="text-slate-400">Ready</span>. Then you can measure
            and save the fastest threads and devices for this machine here.
            Calibration never starts on its own.
          </p>
        ) : !supported ? (
          <div className="flex items-start gap-2 rounded-lg border border-amber-400/20 bg-amber-400/5 px-2.5 py-2">
            <AlertTriangle className="mt-0.5 h-3 w-3 shrink-0 text-amber-300" />
            <p className="text-[9.5px] leading-4 text-amber-200/90">
              This Janas build does not advertise calibration. Update the Janas
              tools in Setup and restart Janas to use it.
            </p>
          </div>
        ) : loading && !state ? (
          <p className="flex items-center gap-1.5 text-[9.5px] text-slate-500">
            <Loader2 className="h-3 w-3 animate-spin" />
            Reading calibration state…
          </p>
        ) : !state ? (
          <div className="space-y-1.5">
            {error ? (
              <p
                role="alert"
                className="rounded-lg border border-rose-400/20 bg-rose-500/5 px-2.5 py-2 text-[9.5px] leading-4 text-rose-200"
              >
                {error}
              </p>
            ) : null}
            <button
              type="button"
              onClick={() => pollNow.current?.()}
              disabled={busy}
              className="inline-flex items-center gap-1 rounded-lg border border-white/10 bg-white/5 px-2 py-1 text-[9px] text-slate-300 transition hover:bg-white/10 disabled:opacity-40"
            >
              <RotateCcw className="h-2.5 w-2.5" />
              Retry status
            </button>
          </div>
        ) : (
          <>
            {state.running ? (
              <div className="space-y-2">
                <div className="flex items-center justify-between gap-2 text-[9.5px]">
                  <span className="font-medium text-sky-200">
                    {state.loading
                      ? "Loading the expert cache…"
                      : `Measuring ${calibrationPassLabel(state.kind)}`}
                  </span>
                  <span className="font-mono text-[9px] text-slate-400">
                    {progress}% · {formatCalibrationDuration(state.seconds)}
                  </span>
                </div>
                <div
                  role="progressbar"
                  aria-label="Calibration progress"
                  aria-valuemin={0}
                  aria-valuemax={100}
                  aria-valuenow={progress}
                  className="h-1.5 overflow-hidden rounded-full bg-white/5"
                >
                  <div
                    className="h-full rounded-full bg-sky-400/70 transition-[width] duration-500"
                    style={{ width: `${progress}%` }}
                  />
                </div>
                <p className="text-[9px] leading-4 text-slate-500">
                  {state.devices?.trim() || "Measuring devices"}
                  {state.threads > 0 ? ` · ${state.threads} threads` : ""}
                </p>
                {state.long ? (
                  <p className="rounded-lg border border-amber-400/20 bg-amber-400/5 px-2.5 py-1.5 text-[9px] leading-4 text-amber-200/90">
                    This model can take tens of minutes. Keep the machine idle
                    for accurate results.
                  </p>
                ) : null}
                <p className="text-[9px] leading-4 text-slate-500">
                  Chat, agent and gateway requests wait while calibration runs.
                </p>
                <button
                  type="button"
                  onClick={() => void run("stop")}
                  disabled={busy}
                  className="inline-flex w-full items-center justify-center gap-1 rounded-lg border border-amber-400/30 bg-amber-400/10 px-2.5 py-1.5 text-[9.5px] font-medium text-amber-200 transition hover:bg-amber-400/20 disabled:cursor-not-allowed disabled:opacity-40"
                >
                  {busyAction === "stop" ? (
                    <Loader2 className="h-3 w-3 animate-spin" />
                  ) : (
                    <X className="h-3 w-3" />
                  )}
                  {busyAction === "stop" ? "Stopping…" : "Stop calibration"}
                </button>
              </div>
            ) : (
              <div className="space-y-2">
                <p className="text-[9.5px] leading-4 text-slate-500">
                  Janas measures which threads and devices are fastest for this
                  model, keeps the fastest choices in its own cache and uses
                  them from now on. Close heavy apps first: chat, agent and
                  gateway requests wait while it runs.
                </p>

                {hardwareChanged ? (
                  <div className="space-y-2 rounded-lg border border-amber-400/25 bg-amber-400/5 px-2.5 py-2">
                    <div className="flex items-start gap-2">
                      <AlertTriangle className="mt-0.5 h-3 w-3 shrink-0 text-amber-300" />
                      <div className="min-w-0 flex-1">
                        <p className="text-[9.5px] font-medium text-amber-200">
                          Hardware changed since this model was tuned.
                        </p>
                        {state.changes.trim() ? (
                          <p className="mt-1 whitespace-pre-line text-[9px] leading-4 text-amber-200/75">
                            {state.changes.trim()}
                          </p>
                        ) : null}
                      </div>
                    </div>
                    <div className="flex flex-wrap gap-1.5">
                      <button
                        type="button"
                        onClick={() => void run("retune")}
                        disabled={busy || streaming}
                        title={
                          streaming
                            ? "Wait for the current reply or agent run to finish."
                            : "Measure this model again for the changed hardware"
                        }
                        className="inline-flex items-center gap-1 rounded-lg border border-amber-400/30 bg-amber-400/10 px-2 py-1 text-[9px] font-medium text-amber-200 transition hover:bg-amber-400/20 disabled:cursor-not-allowed disabled:opacity-40"
                      >
                        {busyAction === "retune" ? (
                          <Loader2 className="h-2.5 w-2.5 animate-spin" />
                        ) : (
                          <RotateCcw className="h-2.5 w-2.5" />
                        )}
                        Retune
                      </button>
                      <button
                        type="button"
                        onClick={() => void run("keep")}
                        disabled={busy}
                        title="Accept the saved choices as they are for this hardware"
                        className="inline-flex items-center gap-1 rounded-lg border border-white/10 bg-white/5 px-2 py-1 text-[9px] text-slate-300 transition hover:bg-white/10 disabled:cursor-not-allowed disabled:opacity-40"
                      >
                        {busyAction === "keep" ? (
                          <Loader2 className="h-2.5 w-2.5 animate-spin" />
                        ) : null}
                        Keep current tuning
                      </button>
                    </div>
                  </div>
                ) : primary ? (
                  <button
                    type="button"
                    onClick={() =>
                      void run(primary.retune ? "retune" : "calibrate")
                    }
                    disabled={busy || streaming}
                    title={
                      streaming
                        ? "Wait for the current reply or agent run to finish."
                        : primary.label
                    }
                    className="inline-flex w-full items-center justify-center gap-1 rounded-lg border border-acid-400/30 bg-acid-400/10 px-2.5 py-1.5 text-[9.5px] font-medium text-acid-200 transition hover:bg-acid-400/20 disabled:cursor-not-allowed disabled:opacity-40"
                  >
                    {busy ? (
                      <Loader2 className="h-3 w-3 animate-spin" />
                    ) : primary.retune ? (
                      <RotateCcw className="h-3 w-3" />
                    ) : (
                      <Play className="h-3 w-3" />
                    )}
                    {primary.label}
                  </button>
                ) : null}

                {streaming ? (
                  <p className="flex items-center gap-1.5 text-[9px] leading-4 text-amber-200/80">
                    <Activity className="h-2.5 w-2.5 shrink-0" />
                    Wait for the current reply or agent run to finish before
                    calibrating.
                  </p>
                ) : null}

                {manualPlacement ? (
                  <p className="text-[9px] leading-4 text-slate-500">
                    Manual Prompt on, Reply on or Drafts on settings win over
                    calibrated choices. Set them to Auto to use this tuning.
                  </p>
                ) : null}
              </div>
            )}

            {notice && !state.running ? (
              <p
                role="status"
                className="rounded-lg border border-white/[0.06] bg-white/[0.02] px-2.5 py-1.5 text-[9px] leading-4 text-slate-400"
              >
                {notice}
              </p>
            ) : null}

            {state.error.trim() ? (
              <p
                role="alert"
                className="rounded-lg border border-rose-400/20 bg-rose-500/5 px-2.5 py-2 text-[9px] leading-4 text-rose-200"
              >
                Last calibration error: {state.error.trim()}
              </p>
            ) : null}

            {error ? (
              <div className="flex items-start gap-2">
                <p
                  role="alert"
                  className="min-w-0 flex-1 rounded-lg border border-rose-400/20 bg-rose-500/5 px-2.5 py-2 text-[9px] leading-4 text-rose-200"
                >
                  {error}
                </p>
                <button
                  type="button"
                  onClick={() => pollNow.current?.()}
                  disabled={busy}
                  className="shrink-0 rounded-lg border border-white/10 bg-white/5 px-2 py-1 text-[9px] text-slate-300 transition hover:bg-white/10 disabled:opacity-40"
                >
                  Retry
                </button>
              </div>
            ) : null}
          </>
        )}
      </div>
    </section>
  );
}
