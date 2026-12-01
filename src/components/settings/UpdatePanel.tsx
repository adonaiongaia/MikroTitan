import { useCallback, useEffect, useState } from "react";
import { listen } from "@tauri-apps/api/event";
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  ExternalLink,
  RefreshCw,
  RotateCw,
} from "lucide-react";

import { api, Events } from "../../lib/api";
import { cn } from "../../lib/cn";
import {
  errorMessage,
  formatBytes,
  formatRelativeDate,
} from "../../lib/format";
import type {
  AppUpdateInfo,
  AppUpdateInstallResult,
  AppUpdateProgress,
} from "../../types";
import { Button } from "../ui/Button";

/** Update status and in-place AppImage controls, rendered in Settings. */
export function UpdatePanel({ onInstalled }: { onInstalled?: () => void }) {
  const [info, setInfo] = useState<AppUpdateInfo | null>(null);
  const [checking, setChecking] = useState(false);
  const [installing, setInstalling] = useState(false);
  const [restarting, setRestarting] = useState(false);
  const [progress, setProgress] = useState<AppUpdateProgress | null>(null);
  const [result, setResult] = useState<AppUpdateInstallResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  const check = useCallback(async (silent: boolean) => {
    if (!silent) {
      setChecking(true);
      setError(null);
    }
    try {
      setInfo(await api.checkAppUpdate());
      if (!silent) setError(null);
    } catch (err) {
      if (!silent) setError(errorMessage(err));
    } finally {
      if (!silent) setChecking(false);
    }
  }, []);

  // A startup check runs in Rust; this also catches up when Settings opens.
  useEffect(() => {
    void check(true);
  }, [check]);

  useEffect(() => {
    let disposed = false;
    let unlisten: (() => void) | undefined;
    void listen<AppUpdateProgress>(Events.appUpdateProgress, (event) => {
      setProgress(event.payload);
    })
      .then((stop) => {
        if (disposed) stop();
        else unlisten = stop;
      })
      .catch(() => undefined);
    return () => {
      disposed = true;
      unlisten?.();
    };
  }, []);

  const install = async () => {
    setInstalling(true);
    setError(null);
    setProgress(null);
    setResult(null);
    try {
      const installed = await api.installAppUpdate();
      setResult(installed);
      onInstalled?.();
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setInstalling(false);
    }
  };

  const restart = async () => {
    setRestarting(true);
    setError(null);
    try {
      // On success the process is replaced, so this promise never resolves.
      await api.restartApp();
    } catch (err) {
      setError(errorMessage(err));
      setRestarting(false);
    }
  };

  const openReleasePage = (url: string) => {
    void api.openExternal(url).catch((err) => setError(errorMessage(err)));
  };

  return (
    <section className="panel p-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h3 className="text-[12px] font-semibold text-white">Updates</h3>
          <p className="mt-1 text-[10px] leading-4 text-slate-600">
            Checks the public GitHub release list. The versioned AppImage is
            installed beside the running one and the previous copy is kept as a
            hidden .bak file.
          </p>
        </div>
        <Button
          size="sm"
          variant="secondary"
          busy={checking}
          disabled={installing || restarting}
          onClick={() => void check(false)}
          icon={<RefreshCw className="h-3.5 w-3.5" />}
        >
          Check for updates
        </Button>
      </div>

      <div className="mt-3 space-y-2.5">
        {!info ? (
          <p className="text-[10.5px] text-slate-500">
            {checking
              ? "Checking GitHub for a newer release…"
              : "No update status yet."}
          </p>
        ) : (
          <>
            <p
              className={cn(
                "flex items-start gap-1.5 text-[10.5px] leading-5",
                info.available ? "text-acid-300" : "text-emerald-300",
              )}
            >
              {info.available ? (
                <Download className="mt-0.5 h-3.5 w-3.5 shrink-0" />
              ) : (
                <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0" />
              )}
              <span>{info.message}</span>
            </p>
            <p className="font-mono text-[9px] leading-4 text-slate-600">
              installed v{info.current_version}
              {info.available ? ` · latest v${info.latest_version}` : ""}
              {info.tag ? ` · tag ${info.tag}` : ""}
              {info.published_at
                ? ` · published ${formatRelativeDate(info.published_at)}`
                : ""}
            </p>
            {info.available && info.asset_name ? (
              <p className="truncate font-mono text-[9px] text-slate-600">
                {info.asset_name}
              </p>
            ) : null}
          </>
        )}

        {info?.available && info.notes ? (
          <p className="line-clamp-4 whitespace-pre-line rounded-lg border border-white/5 bg-white/[0.02] px-2.5 py-2 text-[10px] leading-4 text-slate-500">
            {info.notes}
          </p>
        ) : null}

        {info?.available ? (
          <div className="flex flex-wrap gap-2">
            {info.can_install ? (
              <Button
                size="sm"
                variant="primary"
                busy={installing}
                disabled={Boolean(result) || restarting}
                onClick={() => void install()}
                icon={<Download className="h-3.5 w-3.5" />}
              >
                {result ? "Installed" : "Download & install"}
              </Button>
            ) : null}
            <Button
              size="sm"
              variant="secondary"
              onClick={() => openReleasePage(info.release_url)}
              icon={<ExternalLink className="h-3.5 w-3.5" />}
            >
              Open release page
            </Button>
            {result ? (
              <Button
                size="sm"
                variant="primary"
                busy={restarting}
                onClick={() => void restart()}
                icon={<RotateCw className="h-3.5 w-3.5" />}
              >
                Restart now
              </Button>
            ) : null}
          </div>
        ) : null}

        {progress && !result ? (
          <div className="rounded-lg border border-white/10 bg-white/[0.02] px-2.5 py-2">
            <div className="flex items-center justify-between gap-2 text-[10px]">
              <span className="text-slate-300">{progress.message}</span>
              <span className="shrink-0 font-mono text-[9px] uppercase text-slate-500">
                {progress.percent !== null
                  ? `${Math.round(progress.percent)}%`
                  : progress.phase}
              </span>
            </div>
            {progress.percent !== null ? (
              <div className="mt-2 h-1 overflow-hidden rounded-full bg-white/10">
                <div
                  className="h-full rounded-full bg-acid-400 transition-all"
                  style={{ width: `${progress.percent}%` }}
                />
              </div>
            ) : null}
            {progress.phase === "downloading" && progress.total ? (
              <p className="mt-1 font-mono text-[9px] text-slate-600">
                {formatBytes(progress.downloaded)} /{" "}
                {formatBytes(progress.total)}
              </p>
            ) : null}
          </div>
        ) : null}

        {result ? (
          <div className="rounded-lg border border-emerald-400/20 bg-emerald-400/5 px-2.5 py-2 text-[10px] leading-4 text-emerald-200">
            <p className="flex items-center gap-1 font-medium">
              <CheckCircle2 className="h-3 w-3" />
              {result.message}
            </p>
            <p className="mt-0.5 truncate font-mono text-[9px] opacity-70">
              {result.installed_path}
            </p>
            {result.backup_path ? (
              <p className="mt-0.5 truncate font-mono text-[9px] opacity-70">
                previous: {result.backup_path}
              </p>
            ) : null}
            {result.cleanup_warning ? (
              <p className="mt-1 flex items-start gap-1 text-[9.5px] leading-4 text-amber-200/90">
                <AlertTriangle className="mt-0.5 h-3 w-3 shrink-0" />
                <span className="min-w-0">{result.cleanup_warning}</span>
              </p>
            ) : null}
          </div>
        ) : null}

        {error ? (
          <div className="flex items-start gap-2 rounded-lg border border-rose-400/20 bg-rose-500/5 px-2.5 py-2 text-[10px] leading-4 text-rose-300">
            <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
            <span className="min-w-0 flex-1">{error}</span>
          </div>
        ) : null}
      </div>
    </section>
  );
}
