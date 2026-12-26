import { useCallback, useEffect, useState, useSyncExternalStore } from "react";

import { api } from "../lib/api";
import { errorMessage } from "../lib/format";
import { normalizeSettings } from "../lib/llamaHardening";
import type { AppSettings } from "../types";

export interface EngineSelection {
  llamaModel: string;
  llamaPort: number;
  janasModel: string;
  janasPort: number;
  remoteProfileId: string | null;
  remoteProfileName: string;
  remoteBaseUrl: string;
  remoteModel: string;
}

const INITIAL_SELECTION: EngineSelection = {
  llamaModel: "",
  llamaPort: 8081,
  janasModel: "",
  janasPort: 8080,
  remoteProfileId: null,
  remoteProfileName: "",
  remoteBaseUrl: "",
  remoteModel: "",
};

let selection = INITIAL_SELECTION;
const selectionListeners = new Set<() => void>();

/**
 * The sidebar lives outside the chat view, but it still has to name the
 * selected engine's configured model and port while that child is stopped.
 * Settings are loaded per view, so publish the two fields both engines need
 * into one shared snapshot instead of fetching them a second time.
 */
function publishSelection(settings: AppSettings) {
  const activeRemote = (settings.remote_profiles ?? []).find(
    (profile) => profile.id === settings.active_remote_profile_id,
  );
  const next: EngineSelection = {
    llamaModel: settings.llama_model_path,
    llamaPort: settings.llama_port,
    janasModel: settings.model_path,
    janasPort: settings.port,
    remoteProfileId: activeRemote?.id ?? null,
    remoteProfileName: activeRemote?.name ?? "",
    remoteBaseUrl: activeRemote?.base_url ?? "",
    remoteModel: activeRemote?.default_model ?? "",
  };
  if (
    next.llamaModel === selection.llamaModel &&
    next.llamaPort === selection.llamaPort &&
    next.janasModel === selection.janasModel &&
    next.janasPort === selection.janasPort &&
    next.remoteProfileId === selection.remoteProfileId &&
    next.remoteProfileName === selection.remoteProfileName &&
    next.remoteBaseUrl === selection.remoteBaseUrl &&
    next.remoteModel === selection.remoteModel
  ) {
    return;
  }
  selection = next;
  for (const listener of [...selectionListeners]) listener();
}

function subscribeSelection(listener: () => void) {
  selectionListeners.add(listener);
  return () => {
    selectionListeners.delete(listener);
  };
}

export function useEngineSelection(): EngineSelection {
  return useSyncExternalStore(subscribeSelection, () => selection);
}

/**
 * One settings document, one write path.
 *
 * Every panel used to post its own whole-form snapshot, so two saves in flight
 * could land out of order and put back a value the other panel had just
 * written (a gateway switch reverting a voice toggle, for example). Writes are
 * now serialized through this queue, and each one merges a patch onto the
 * newest known payload: a save can only change the fields it names. All
 * mounted views read the same snapshot, so no consumer keeps a private copy
 * that can go stale.
 */
let latest: AppSettings | null = null;
const settingsListeners = new Set<() => void>();
let pending: Promise<void> = Promise.resolve();

function publishSettings(next: AppSettings) {
  latest = next;
  publishSelection(next);
  for (const listener of [...settingsListeners]) listener();
}

function subscribeSettings(listener: () => void) {
  settingsListeners.add(listener);
  return () => {
    settingsListeners.delete(listener);
  };
}

/** Run one settings read or write after every earlier one has settled. */
function enqueue<T>(operation: () => Promise<T>): Promise<T> {
  const run = pending.then(operation);
  // A failed operation must not poison the queue for the next one.
  pending = run.then(
    () => undefined,
    () => undefined,
  );
  return run;
}

/** The single write path. `patch` merges onto the freshest known settings. */
export function persistSettings(
  patch: Partial<AppSettings>,
): Promise<AppSettings> {
  return enqueue(async () => {
    const base = latest ?? normalizeSettings(await api.getSettings());
    const saved = normalizeSettings(
      await api.saveSettings({ ...base, ...patch }),
    );
    publishSettings(saved);
    return saved;
  });
}

/**
 * Adopt a settings document another command already persisted (for example
 * `choose_llama_model`), so every mounted view sees the change.
 */
export function adoptSettings(next: AppSettings): AppSettings {
  const saved = normalizeSettings(next);
  publishSettings(saved);
  return saved;
}

export function useSettings() {
  const settings = useSyncExternalStore(subscribeSettings, () => latest);
  const [loading, setLoading] = useState(latest === null);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    // Only a cold start needs the loading screen; a view that mounts later
    // re-reads through the queue without blanking the shared snapshot.
    setLoading(latest === null);
    try {
      await enqueue(async () => {
        publishSettings(normalizeSettings(await api.getSettings()));
      });
      setError(null);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setLoading(false);
    }
  }, []);

  // Each mount refreshes, as every view did with its own copy before the
  // snapshot was shared; the queue keeps that read behind any pending write.
  useEffect(() => {
    void refresh();
  }, [refresh]);

  const save = useCallback(async (patch: Partial<AppSettings>) => {
    const saved = await persistSettings(patch);
    setError(null);
    return saved;
  }, []);

  return { settings, loading, error, save, refresh, adoptSettings };
}
