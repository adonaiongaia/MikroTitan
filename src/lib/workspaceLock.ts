// The agent workspace is pinned per chat: a live run or an unresolved undo in
// the active chat keeps its picker locked, and only that chat. Scanning every
// chat left the picker locked in a fresh chat while the only Restore/Keep
// controls lived on another chat's Agent card.
export type WorkspaceLockTrace = {
  status?: string;
  undo_available?: boolean;
  undone?: boolean;
};

export type WorkspaceLockMessage = {
  agentTrace?: WorkspaceLockTrace | null;
};

export type WorkspaceLockSession = {
  id: string;
  messages: WorkspaceLockMessage[];
};

export function sessionPinsWorkspace(
  session: WorkspaceLockSession | null | undefined,
): boolean {
  if (!session) return false;
  return session.messages.some((message) => {
    const trace = message.agentTrace;
    return Boolean(
      trace &&
        (trace.status === "running" ||
          (trace.undo_available && !trace.undone)),
    );
  });
}

export function workspacePinned(
  sessions: WorkspaceLockSession[],
  activeId: string | null | undefined,
): boolean {
  return sessionPinsWorkspace(
    sessions.find((session) => session.id === activeId),
  );
}
