import { useSyncExternalStore } from "react";

import {
  remoteModelsFor,
  subscribeRemoteModels,
} from "../lib/remoteLink";
import type { RemoteModelInfo } from "../types";

/**
 * Read the models fetched for a saved Remote Link profile. The cache lives in
 * a shared persistent store so the Link card, the chat model selector, the
 * schedule editor and the benchmark configurator all see the same list.
 * `remoteModelsFor` returns a stable empty array so `getSnapshot` stays cached.
 */
export function useRemoteModels(
  profileId: string | null | undefined,
): RemoteModelInfo[] {
  return useSyncExternalStore(
    subscribeRemoteModels,
    () => remoteModelsFor(profileId),
    () => remoteModelsFor(profileId),
  );
}
