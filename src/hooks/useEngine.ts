import { useCallback, useEffect, useState } from "react";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";

import { Events } from "../lib/api";
import { engineController } from "../lib/engine-controller";
import { errorMessage } from "../lib/format";
import { persistentStore } from "../lib/persistentStore";
import type {
  ActiveEngineInfo,
  AdapterWarningEvent,
  EngineKind,
  EngineLog,
  EngineSnapshot,
  EngineTelemetry,
} from "../types";

const MAX_ENGINE_LOGS = 500;

/**
 * The engine the user last selected. `active` is null whenever the child is
 * stopped, so the panel reads this instead of falling back to Janas and
 * showing the wrong engine's settings after a stopped llama.cpp.
 */
const selectedEngineStore = persistentStore<EngineKind>(
  "engine.selected",
  "janas",
);

const INITIAL: EngineSnapshot = {
  status: "disconnected",
  detail: "Checking engine state…",
  pid: null,
  model: null,
  port: 8080,
  started_at_ms: null,
};

export interface EngineController {
  snapshot: EngineSnapshot;
  active: ActiveEngineInfo | null;
  /** Running engine, else the engine the user last selected. */
  selected: EngineKind;
  telemetry: EngineTelemetry | null;
  adapterWarning: AdapterWarningEvent | null;
  logs: EngineLog[];
  clearLogs: () => void;
  busy: boolean;
  error: string | null;
  start: () => Promise<void>;
  stop: () => Promise<void>;
  switchTo: (kind: EngineKind | "none") => Promise<void>;
  refresh: () => Promise<void>;
  clearError: () => void;
  clearAdapterWarning: () => void;
}

export function useEngine(): EngineController {
  const [snapshot, setSnapshot] = useState<EngineSnapshot>(INITIAL);
  const [active, setActive] = useState<ActiveEngineInfo | null>(null);
  const [telemetry, setTelemetry] = useState<EngineTelemetry | null>(null);
  const [adapterWarning, setAdapterWarning] =
    useState<AdapterWarningEvent | null>(null);
  const [logs, setLogs] = useState<EngineLog[]>([]);
  // A missing or legacy stored value falls back to Janas instead of leaking
  // an unexpected string into the panel and badge.
  const [selectedKind, setSelectedKind] = useState<EngineKind>(() => {
    const stored = selectedEngineStore.get();
    return stored === "llama" || stored === "remote" ? stored : "janas";
  });
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const rememberSelected = useCallback((kind: EngineKind) => {
    setSelectedKind(kind);
    selectedEngineStore.set(kind);
  }, []);

  // A successful launch is the strongest signal; record it so the panel and
  // the next app start keep showing the same engine.
  useEffect(() => {
    if (active?.kind) rememberSelected(active.kind);
  }, [active?.kind, rememberSelected]);

  // Adapter warnings describe one launch. Once another engine is selected the
  // old child is stopped, so its warning must not linger in the panel.
  useEffect(() => {
    setAdapterWarning((warning) =>
      warning && warning.engine !== selectedKind ? null : warning,
    );
  }, [selectedKind]);

  const refresh = useCallback(async () => {
    try {
      const [nextSnapshot, nextActive] = await Promise.all([
        engineController.currentStatus(),
        engineController.current(),
      ]);
      setSnapshot(nextSnapshot);
      setActive(nextActive);
    } catch (err) {
      setError(errorMessage(err));
    }
  }, []);

  useEffect(() => {
    let disposed = false;
    const unlisteners: UnlistenFn[] = [];

    const attach = async () => {
      const statusUnlisten = await listen<EngineSnapshot>(
        Events.engineStatus,
        (event) => setSnapshot(event.payload),
      );
      const activeUnlisten = await listen<ActiveEngineInfo | null>(
        Events.engineActive,
        (event) => {
          setActive(event.payload);
          if (!event.payload) setTelemetry(null);
        },
      );
      const telemetryUnlisten = await listen<EngineTelemetry>(
        Events.engineTelemetry,
        (event) => setTelemetry(event.payload),
      );
      const logUnlisten = await listen<EngineLog>(Events.engineLog, (event) => {
        setLogs((previous) => {
          const next = [...previous, event.payload];
          return next.length > MAX_ENGINE_LOGS
            ? next.slice(next.length - MAX_ENGINE_LOGS)
            : next;
        });
      });
      const warningUnlisten = await listen<AdapterWarningEvent>(
        Events.engineAdapterWarning,
        (event) => setAdapterWarning(event.payload),
      );
      const exitUnlisten = await listen(Events.engineExited, () => {
        void Promise.all([
          engineController.currentStatus(),
          engineController.current(),
        ])
          .then(([nextSnapshot, nextActive]) => {
            setSnapshot(nextSnapshot);
            setActive(nextActive);
          })
          .catch(() => undefined);
      });
      if (disposed) {
        statusUnlisten();
        activeUnlisten();
        telemetryUnlisten();
        logUnlisten();
        warningUnlisten();
        exitUnlisten();
      } else {
        unlisteners.push(
          statusUnlisten,
          activeUnlisten,
          telemetryUnlisten,
          logUnlisten,
          warningUnlisten,
          exitUnlisten,
        );
      }
    };

    void attach().catch(() => undefined);
    void refresh();

    return () => {
      disposed = true;
      unlisteners.forEach((unlisten) => unlisten());
    };
  }, [refresh]);

  const stop = useCallback(async () => {
    setBusy(true);
    setError(null);
    try {
      await engineController.stop();
      setSnapshot(await engineController.currentStatus());
      setActive(null);
      setTelemetry(null);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(false);
    }
  }, []);

  const switchTo = useCallback(async (kind: EngineKind | "none") => {
    // Follow the click immediately: the panel shows the target engine's
    // controls while the other child is still shutting down.
    if (kind !== "none") rememberSelected(kind);
    setBusy(true);
    setError(null);
    try {
      setSnapshot(await engineController.switchTo(kind));
      setActive(await engineController.current());
    } catch (err) {
      setError(errorMessage(err));
      await refresh();
    } finally {
      setBusy(false);
    }
  }, [refresh, rememberSelected]);

  // The backend's start command uses its preferred engine — the last one that
  // spawned successfully. After a restart that can differ from the selection
  // the panel and badge show, so start the selected engine itself.
  const start = useCallback(async () => {
    await switchTo(active?.kind ?? selectedKind);
  }, [active?.kind, selectedKind, switchTo]);

  const clearError = useCallback(() => setError(null), []);
  const clearAdapterWarning = useCallback(() => setAdapterWarning(null), []);
  const clearLogs = useCallback(() => setLogs([]), []);

  return {
    snapshot,
    active,
    // A switch records the target first and then stops the old child, so the
    // panel and badge follow the click instead of the process being replaced.
    selected: busy ? selectedKind : (active?.kind ?? selectedKind),
    telemetry,
    adapterWarning,
    logs,
    clearLogs,
    busy,
    error,
    start,
    stop,
    switchTo,
    refresh,
    clearError,
    clearAdapterWarning,
  };
}
