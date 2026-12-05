import { useCallback, useEffect, useState } from "react";
import { ask } from "@tauri-apps/plugin-dialog";
import {
  AlertTriangle,
  Archive,
  CheckCircle2,
  Plus,
  RefreshCw,
  RotateCw,
  Wrench,
} from "lucide-react";

import { api } from "../../lib/api";
import { errorMessage, formatBytes } from "../../lib/format";
import { cleanupConfirmation } from "../../lib/updateCleanup";
import type {
  AppUpdateBackup,
  AppUpdateCleanupPreview,
  AppUpdateCleanupResult,
  AppUpdateInstallResult,
  DesktopLauncherStatus,
} from "../../types";
import { Button } from "../ui/Button";

interface UpdateRecoveryProps {
  refreshKey?: number;
}

export function UpdateRecovery({ refreshKey = 0 }: UpdateRecoveryProps) {
  const [backups, setBackups] = useState<AppUpdateBackup[] | null>(null);
  const [selected, setSelected] = useState("");
  const [launcher, setLauncher] = useState<DesktopLauncherStatus | null>(null);
  const [cleanup, setCleanup] = useState<AppUpdateCleanupResult | null>(null);
  const [result, setResult] = useState<AppUpdateInstallResult | null>(null);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState<
    "revert" | "restore" | "cleanup" | "repair" | "create" | "restart" | null
  >(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    setBackups(null);
    setSelected("");
    setLauncher(null);
    const [backupResult, launcherResult] = await Promise.allSettled([
      api.listUpdateBackups(),
      api.getDesktopLauncherStatus(),
    ]);
    if (backupResult.status === "fulfilled") {
      const next = backupResult.value;
      setBackups(next);
      setSelected((current) =>
        next.some((backup) => backup.file_name === current)
          ? current
          : (next.find((backup) => backup.can_revert || backup.can_restore)
              ?.file_name ?? ""),
      );
    } else {
      setError(errorMessage(backupResult.reason));
    }
    if (launcherResult.status === "fulfilled") {
      setLauncher(launcherResult.value);
    } else if (backupResult.status === "fulfilled") {
      setError(errorMessage(launcherResult.reason));
    }
    setLoading(false);
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  useEffect(() => {
    if (refreshKey > 0) void load();
  }, [refreshKey, load]);

  const revert = async () => {
    if (!selected) return;
    setBusy("revert");
    setError(null);
    setCleanup(null);
    try {
      setResult(await api.revertAppUpdate(selected));
      await load();
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(null);
    }
  };

  const restore = async () => {
    if (!selected) return;
    setBusy("restore");
    setError(null);
    setCleanup(null);
    try {
      setResult(await api.restoreUpdatePark(selected));
      await load();
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(null);
    }
  };

  const clean = async () => {
    let preview: AppUpdateCleanupPreview;
    try {
      // The backend preview is authoritative for what this cleanup will keep
      // and remove, so the confirmation cannot describe a stale list.
      preview = await api.previewUpdateCleanup();
    } catch (err) {
      setError(errorMessage(err));
      return;
    }
    const confirmed = await ask(cleanupConfirmation(preview), {
      title: "Clean up recovery files",
      kind: "warning",
    });
    if (!confirmed) return;
    setBusy("cleanup");
    setError(null);
    try {
      setCleanup(await api.cleanupUpdateBackups(preview));
      await load();
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(null);
    }
  };

  const repair = async () => {
    setBusy("repair");
    setError(null);
    try {
      setLauncher(await api.repairDesktopShortcuts());
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(null);
    }
  };

  const create = async () => {
    setBusy("create");
    setError(null);
    try {
      setLauncher(await api.createDesktopShortcut());
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(null);
    }
  };

  const restart = async () => {
    setBusy("restart");
    setError(null);
    try {
      await api.restartApp();
    } catch (err) {
      setError(errorMessage(err));
      setBusy(null);
    }
  };

  const selectedBackup = (backups ?? []).find(
    (backup) => backup.file_name === selected,
  );

  return (
    <section className="panel p-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h3 className="text-[12px] font-semibold text-white">
            Recovery and shortcuts
          </h3>
          <p className="mt-1 text-[10px] leading-4 text-slate-600">
            Restore a managed AppImage backup or parked build, clean up old
            copies, or repair desktop shortcuts that still point at a previous
            filename.
          </p>
        </div>
        <Button
          size="sm"
          variant="secondary"
          busy={loading}
          disabled={Boolean(busy)}
          onClick={() => void load()}
          icon={<RefreshCw className="h-3.5 w-3.5" />}
        >
          Refresh
        </Button>
      </div>

      <div className="mt-4 space-y-4">
        <div className="rounded-xl border border-white/5 bg-white/[0.02] px-3 py-3">
          <div className="flex items-center gap-2">
            <Archive className="h-3.5 w-3.5 text-slate-500" />
            <p className="text-[10.5px] font-medium text-slate-300">
              Managed backups
            </p>
            <span className="ml-auto font-mono text-[9px] text-slate-600">
              {backups?.length ?? 0} found
            </span>
          </div>
          {backups?.length ? (
            <div className="mt-2.5 flex flex-wrap items-center gap-2">
              <select
                value={selected}
                onChange={(event) => setSelected(event.target.value)}
                className="field min-w-0 flex-1 font-mono text-[10px]"
                disabled={Boolean(busy)}
              >
                <option value="">Select a backup</option>
                {backups.map((backup) => (
                  <option key={backup.file_name} value={backup.file_name}>
                    v{backup.version} · {formatBytes(backup.bytes)}
                    {backup.kind === "park"
                      ? " · parked build"
                      : backup.can_revert
                        ? ""
                        : " · not older"}
                  </option>
                ))}
              </select>
              {selectedBackup?.kind === "park" ? (
                <Button
                  size="sm"
                  variant="primary"
                  busy={busy === "restore"}
                  disabled={!selectedBackup.can_restore || Boolean(busy)}
                  onClick={() => void restore()}
                  icon={<RotateCw className="h-3.5 w-3.5" />}
                >
                  Restore
                </Button>
              ) : (
                <Button
                  size="sm"
                  variant="primary"
                  busy={busy === "revert"}
                  disabled={!selectedBackup?.can_revert || Boolean(busy)}
                  onClick={() => void revert()}
                  icon={<RotateCw className="h-3.5 w-3.5" />}
                >
                  Revert
                </Button>
              )}
            </div>
          ) : (
            <p className="mt-2 text-[10px] leading-4 text-slate-600">
              {loading
                ? "Scanning the AppImage folder…"
                : backups !== null
                  ? "No managed backups are available."
                  : "Backup scanning is unavailable in this run."}
            </p>
          )}
          {backups !== null ? (
            <div className="mt-2">
              <Button
                size="sm"
                variant="secondary"
                busy={busy === "cleanup"}
                disabled={Boolean(busy)}
                onClick={() => void clean()}
              >
                Clean up
              </Button>
            </div>
          ) : null}
          {selectedBackup ? (
            <p className="mt-2 truncate font-mono text-[9px] text-slate-600">
              {selectedBackup.file_name}
            </p>
          ) : null}
          {cleanup ? (
            <p className="mt-2 flex items-start gap-1 text-[9.5px] leading-4 text-slate-500">
              <CheckCircle2 className="mt-0.5 h-3 w-3 shrink-0 text-emerald-400" />
              <span>
                Removed {cleanup.removed.length} managed file
                {cleanup.removed.length === 1 ? "" : "s"} and freed{" "}
                {formatBytes(cleanup.freed_bytes)}.
                {cleanup.kept.length === 0
                  ? " No recovery point remains."
                  : cleanup.kept.length === 1
                    ? " One recovery point was kept."
                    : ` ${cleanup.kept.length} recovery points were kept.`}
              </span>
            </p>
          ) : null}
        </div>

        <div className="rounded-xl border border-white/5 bg-white/[0.02] px-3 py-3">
          <div className="flex items-center gap-2">
            <Wrench className="h-3.5 w-3.5 text-slate-500" />
            <p className="text-[10.5px] font-medium text-slate-300">
              Desktop shortcut
            </p>
            {launcher?.managed_path ? (
              <span className="ml-auto font-mono text-[9px] text-emerald-400/80">
                managed
              </span>
            ) : null}
          </div>
          <p className="mt-2 text-[10px] leading-4 text-slate-500">
            {launcher?.message ??
              (loading ? "Inspecting shortcuts…" : "Shortcut status is unavailable.")}
          </p>
          {launcher?.managed_path ? (
            <p className="mt-1 truncate font-mono text-[9px] text-slate-600">
              {launcher.managed_path}
            </p>
          ) : null}
          <div className="mt-2.5 flex flex-wrap gap-2">
            <Button
              size="sm"
              variant="secondary"
              busy={busy === "repair"}
              disabled={Boolean(busy)}
              onClick={() => void repair()}
              icon={<Wrench className="h-3.5 w-3.5" />}
            >
              Repair shortcuts
            </Button>
            <Button
              size="sm"
              variant="secondary"
              busy={busy === "create"}
              disabled={Boolean(busy)}
              onClick={() => void create()}
              icon={<Plus className="h-3.5 w-3.5" />}
            >
              Create app menu shortcut
            </Button>
          </div>
        </div>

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
                {result.action === "reverted"
                  ? "current kept"
                  : result.action === "restored"
                    ? "previous kept"
                    : "previous"}
                : {result.backup_path}
              </p>
            ) : null}
            {result.cleanup_warning ? (
              <p className="mt-1 flex items-start gap-1 text-[9.5px] leading-4 text-amber-200/90">
                <AlertTriangle className="mt-0.5 h-3 w-3 shrink-0" />
                <span className="min-w-0">{result.cleanup_warning}</span>
              </p>
            ) : null}
            <Button
              size="sm"
              variant="primary"
              className="mt-2"
              busy={busy === "restart"}
              onClick={() => void restart()}
              icon={<RotateCw className="h-3.5 w-3.5" />}
            >
              Restart now
            </Button>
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
