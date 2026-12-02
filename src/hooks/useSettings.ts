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
}

const INITIAL_SELECTION: EngineSelection = {
  llamaModel: "",
  llamaPort: 8081,
  janasModel: "",
  janasPort: 8080,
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
  const next: EngineSelection = {
    llamaModel: settings.llama_model_path,
    llamaPort: settings.llama_port,
    janasModel: settings.model_path,
    janasPort: settings.port,
  };
  if (
    next.llamaModel === selection.llamaModel &&
    next.llamaPort === selection.llamaPort &&
    next.janasModel === selection.janasModel &&
    next.janasPort === selection.janasPort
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

export function useSettings() {
  const [settings, setSettings] = useState<AppSettings | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const apply = useCallback((next: AppSettings | null) => {
    setSettings(next);
    if (next) publishSelection(next);
  }, []);

  const refresh = useCallback(async () => {
    setLoading(true);
    try {
      apply(normalizeSettings(await api.getSettings()));
      setError(null);
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setLoading(false);
    }
  }, [apply]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const save = useCallback(
    async (next: AppSettings) => {
      const saved = normalizeSettings(await api.saveSettings(next));
      apply(saved);
      setError(null);
      return saved;
    },
    [apply],
  );

  return { settings, loading, error, save, refresh, setSettings: apply };
}
