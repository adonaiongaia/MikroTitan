import { useCallback, useEffect, useRef, useState } from "react";
import { listen } from "@tauri-apps/api/event";
import { Loader2, Play, Square, X } from "lucide-react";

import { BenchmarkView } from "./components/benchmark/BenchmarkView";
import { useBenchmark } from "./components/benchmark/useBenchmark";
import { ChatView } from "./components/chat/ChatView";
import { ConverterView } from "./components/converter/ConverterView";
import { KnowledgeVaultView } from "./components/knowledge/KnowledgeVaultView";
import { McpView } from "./components/mcp/McpView";
import { DownloadsTray } from "./components/models/DownloadsTray";
import { ModelLibraryView } from "./components/models/ModelLibraryView";
import { ModelsView } from "./components/models/ModelsView";
import { SchedulesView } from "./components/schedules/SchedulesView";
import { SettingsView } from "./components/settings/SettingsView";
import { ShortcutsModal } from "./components/ShortcutsModal";
import { Sidebar } from "./components/Sidebar";
import { Button } from "./components/ui/Button";
import { EngineStatusPill } from "./components/ui/EngineStatusPill";
import { useChat } from "./hooks/useChat";
import { useConverter } from "./hooks/useConverter";
import { useDownloads } from "./hooks/useDownloads";
import { useEngine } from "./hooks/useEngine";
import { adoptSettings, useSettings } from "./hooks/useSettings";
import { useKeyboardShortcuts } from "./hooks/useKeyboardShortcuts";
import { api, Events } from "./lib/api";
import { engineActionLabel, engineLabel } from "./lib/engine-controller";
import { activeRemoteProfile, linkedStatusText } from "./lib/remoteLink";
import { errorMessage } from "./lib/format";
import type {
  AppQuitRequestedEvent,
  AppUpdateInfo,
  ScheduleRunEvent,
  ViewId,
} from "./types";

const FLUSH_TIMEOUT_MS = 1_500;

const HEADINGS: Record<ViewId, { title: string; subtitle: string }> = {
  chat: {
    title: "Chat Workspace",
    subtitle: "Streaming inference over Janas, llama.cpp or Remote Link",
  },
  models: {
    title: "Model Explorer",
    subtitle: "Discover GGUF builds on the Hugging Face Hub",
  },
  library: {
    title: "Model Library",
    subtitle: "The models on this machine, their architecture and quantization",
  },
  compiler: {
    title: "GGUF → JNS Compiler",
    subtitle: "Rewrite GGUF weights into Janas's native format",
  },
  benchmark: {
    title: "Side-by-Side Bench",
    subtitle: "Engine and quantization trade-offs on local or remote targets",
  },
  knowledge: {
    title: "Knowledge Vault",
    subtitle: "Persistent local document collections for retrieval",
  },
  mcp: {
    title: "MCP Server Hub",
    subtitle: "Register, probe and inspect local tool servers",
  },
  schedules: {
    title: "Scheduled Wakeup Timers",
    subtitle: "Background agent tasks with on-demand model loading",
  },
  settings: {
    title: "Settings",
    subtitle: "Runtime binaries, model paths, and the local server",
  },
};

export default function App() {
  const engine = useEngine();
  // Load the shared settings snapshot at the shell so the header and sidebar
  // can name the selected Remote Link profile before any view mounts.
  const { settings } = useSettings();
  const activeRemote = activeRemoteProfile(settings);
  // Long-lived async state lives above the tabs so switching views never
  // interrupts a stream, a conversion, or an in-flight model download.
  const chat = useChat();
  const converter = useConverter();
  const downloads = useDownloads();
  const benchmark = useBenchmark();
  const [view, setView] = useState<ViewId>("chat");
  // Set by the download tray after a LoRA download. The Library opens the Pair
  // drawer for this base model once its companion scan finishes.
  const [libraryPairTarget, setLibraryPairTarget] = useState<string | null>(
    null,
  );
  const [toast, setToast] = useState<string | null>(null);
  const [shortcutsOpen, setShortcutsOpen] = useState(false);
  // Mod+K from another view has to switch to chat and then hand focus down to
  // the rail. The rail consumes this token after focusing, so a remount cannot
  // replay an old request and steal focus.
  const [focusSearchSignal, setFocusSearchSignal] = useState(0);
  // The rail clears the request after focusing so remounting Chat cannot
  // replay an old Mod+K and steal focus.
  const consumeSearchFocus = useCallback(() => setFocusSearchSignal(0), []);
  const hiding = useRef(false);
  const quitting = useRef(false);

  // App-wide shortcuts. ChatView owns the rail, panel and composer bindings;
  // these also work from every other view.
  useKeyboardShortcuts(
    {
      "new-chat": () => {
        // createSession leaves system_prompt unset, which makes the new chat
        // follow the saved default prompt in ChatView.
        chat.newChat();
        setView("chat");
      },
      "search-chats": () => {
        setView("chat");
        setFocusSearchSignal((value) => value + 1);
      },
      "open-knowledge": () => setView("knowledge"),
      "open-models": () => setView("models"),
      "open-settings": () => setView("settings"),
      "open-shortcuts": () => setShortcutsOpen(true),
      dismiss: () => {
        if (!chat.busy) return false;
        void chat.stop();
      },
    },
    { priority: 50 },
  );

  // A debounced save can still be waiting when the window closes. Flush the
  // dirty sessions on blur/visibility and, for Tauri, wait for the write before
  // letting the close request through.
  useEffect(() => {
    const flush = () => {
      void chat.flushAll();
    };
    const onVisibility = () => {
      if (document.visibilityState === "hidden") flush();
    };
    window.addEventListener("beforeunload", flush);
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      window.removeEventListener("beforeunload", flush);
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [chat.flushAll]);

  useEffect(() => {
    let disposed = false;
    let unlisten: (() => void) | undefined;
    void import("@tauri-apps/api/window")
      .then(({ getCurrentWindow }) => {
        const window = getCurrentWindow();
        return window.onCloseRequested(async (event) => {
          // Close hides to the tray; only the tray Quit item exits. Give dirty
          // chats a short flush budget, then hide so a save problem cannot
          // trap the window open.
          event.preventDefault();
          if (hiding.current) return;
          hiding.current = true;
          try {
            try {
              await Promise.race([
                chat.flushAll(),
                new Promise<void>((resolve) =>
                  globalThis.setTimeout(resolve, FLUSH_TIMEOUT_MS),
                ),
              ]);
            } catch (err) {
              setToast(errorMessage(err));
            }
            try {
              await window.hide();
            } catch (err) {
              setToast(errorMessage(err));
            }
          } finally {
            hiding.current = false;
          }
        });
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
  }, [chat.flushAll]);

  // The tray's Quit item asks the webview to flush first. Rust exits on its own
  // fallback timer when the webview is gone or wedged.
  useEffect(() => {
    let disposed = false;
    let unlisten: (() => void) | undefined;
    void listen<AppQuitRequestedEvent>(Events.appQuitRequested, () => {
      if (quitting.current) return;
      quitting.current = true;
      void (async () => {
        try {
          await Promise.race([
            chat.flushAll(),
            new Promise<void>((resolve) =>
              globalThis.setTimeout(resolve, FLUSH_TIMEOUT_MS),
            ),
          ]);
        } catch {
          // A failed save must not block Quit; Rust also exits on its timer.
        }
        try {
          await api.quitApp();
        } catch (err) {
          quitting.current = false;
          setToast(errorMessage(err));
        }
      })();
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
  }, [chat.flushAll]);

  useEffect(() => {
    if (!toast) return;
    const timer = window.setTimeout(() => setToast(null), 4_000);
    return () => window.clearTimeout(timer);
  }, [toast]);

  // The startup check runs in Rust and emits only when a newer release exists.
  // It also queues the notice, because the check can finish before this
  // webview mounts. Once the listener is attached, drain that queue so the
  // notification cannot be lost. Settings owns the install controls.
  useEffect(() => {
    let disposed = false;
    let announced: string | null = null;
    let unlisten: (() => void) | undefined;
    const announce = (info: AppUpdateInfo | null | undefined) => {
      if (!info?.available || announced === info.latest_version) return;
      announced = info.latest_version;
      setToast(
        `MikroTitan ${info.latest_version} is available — open Settings to update.`,
      );
    };
    void listen<AppUpdateInfo>(Events.appUpdateAvailable, (event) => {
      announce(event.payload);
      // Rust queues the same notice before emitting it. Drain that copy as
      // soon as the event is delivered, or a webview remount would take it
      // after listening again and show the toast a second time.
      void api.takeAppUpdateNotice().catch(() => undefined);
    })
      .then(async (stop) => {
        if (disposed) {
          stop();
          return;
        }
        unlisten = stop;
        try {
          const pending = await api.takeAppUpdateNotice();
          if (!disposed) announce(pending);
        } catch {
          // No queued notice is not an app error.
        }
      })
      .catch(() => undefined);
    return () => {
      disposed = true;
      unlisten?.();
    };
  }, []);

  // Scheduled timers run in Rust even when the window is minimized. Surface
  // their lifecycle as toasts and refresh chat history so each [Auto] audit
  // session appears as soon as it is written.
  useEffect(() => {
    let disposed = false;
    const unlisteners: Array<() => void> = [];
    const attach = async () => {
      const started = await listen<ScheduleRunEvent>(
        Events.scheduleRunStarted,
        (event) => {
          if (event.payload.name) {
            setToast(`Scheduled task started: ${event.payload.name}`);
          }
          window.dispatchEvent(new Event("janas:chat-history-changed"));
        },
      );
      const finished = await listen<ScheduleRunEvent>(
        Events.scheduleRunFinished,
        (event) => {
          const { name, status, message } = event.payload;
          if (status === "success") {
            setToast(`Scheduled task finished: ${name}`);
          } else if (status === "skipped") {
            setToast(`Scheduled task skipped: ${name}`);
          } else {
            setToast(
              message
                ? `Scheduled task failed: ${name} — ${message}`
                : `Scheduled task failed: ${name}`,
            );
          }
          window.dispatchEvent(new Event("janas:chat-history-changed"));
        },
      );
      if (disposed) {
        started();
        finished();
      } else {
        unlisteners.push(started, finished);
      }
    };
    void attach().catch(() => undefined);
    return () => {
      disposed = true;
      for (const unlisten of unlisteners) unlisten();
    };
  }, []);

  // A profile can drop a companion file that no longer exists. The engine panel
  // is not mounted while the Library is open, so the app shell shows the
  // non-blocking warning instead.
  useEffect(() => {
    let disposed = false;
    let unlisten: (() => void) | undefined;
    void listen<{ message: string }>(Events.modelProfileNotice, (event) => {
      if (event.payload.message) setToast(event.payload.message);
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

  const useModel = async (path: string) => {
    const isGguf = path.toLowerCase().endsWith(".gguf");
    try {
      // Activating a library model re-applies its saved bundle and settings
      // profile in the same click: the projector, draft model and engine flags
      // follow the main weights instead of whatever the previous model left
      // behind, and a model without a bundle clears them. Rust owns that rule
      // (settings::activate_model) so the local API gateway applies it too.
      const saved = await api.activateLocalModel(path);
      adoptSettings(saved);
      if (engine.snapshot.status !== "disconnected") await engine.stop();
      await engine.switchTo(isGguf ? "llama" : "janas");
      setView("chat");
      setToast(
        isGguf
          ? "GGUF selected. llama.cpp is loading it."
          : "Model selected. Janas is loading it.",
      );
    } catch (err) {
      setToast(errorMessage(err));
    }
  };

  const running = engine.snapshot.status !== "disconnected";
  const heading = HEADINGS[view];

  return (
    <div className="flex h-screen overflow-hidden bg-ink-950 text-slate-200">
      <Sidebar
        view={view}
        onNavigate={setView}
        engine={engine}
        onOpenShortcuts={() => setShortcutsOpen(true)}
      />

      <main className="flex min-w-0 flex-1 flex-col">
        <header className="flex h-[68px] shrink-0 items-center justify-between gap-4 border-b border-white/5 bg-ink-900/30 px-6 backdrop-blur">
          <div className="min-w-0">
            <h1 className="truncate text-[15px] font-semibold tracking-tight text-white">
              {heading.title}
            </h1>
            <p className="mt-0.5 truncate text-[10.5px] text-slate-500">
              {heading.subtitle}
              {engine.active
                ? engine.active.kind === "remote"
                  ? activeRemote
                    ? ` · ${linkedStatusText(
                        activeRemote.name,
                        engine.active.base_url ?? activeRemote.base_url,
                      )}`
                    : " · Link active"
                  : ` · ${engineLabel(engine.active.kind)} active`
                : ""}
            </p>
          </div>

          <div className="flex shrink-0 items-center gap-3">
            <EngineStatusPill
              kind={engine.selected}
              status={engine.snapshot.status}
              detail={engine.snapshot.detail}
              profileName={activeRemote?.name}
              baseUrl={
                engine.active?.kind === "remote" && engine.active.base_url
                  ? engine.active.base_url
                  : activeRemote?.base_url
              }
            />
            <Button
              size="sm"
              variant={running ? "secondary" : "primary"}
              busy={engine.busy}
              onClick={() => {
                if (running) void engine.stop();
                else void engine.start();
              }}
              icon={
                engine.busy ? (
                  <Loader2 className="h-3 w-3 animate-spin" />
                ) : running ? (
                  <Square className="h-3 w-3" />
                ) : (
                  <Play className="h-3 w-3" />
                )
              }
            >
              {engineActionLabel(engine.selected, running)}
            </Button>
          </div>
        </header>

        {engine.error ? (
          <div className="flex shrink-0 items-start gap-2 border-b border-rose-400/15 bg-rose-500/5 px-6 py-2.5 text-[10.5px] leading-5 text-rose-300">
            <span className="flex-1">{engine.error}</span>
            <button
              type="button"
              onClick={engine.clearError}
              className="text-rose-400/60 transition hover:text-rose-200"
              aria-label="Dismiss engine error"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        ) : null}

        <div className="min-h-0 flex-1 overflow-hidden">
          {view === "chat" ? (
            <ChatView
              engine={engine}
              chat={chat}
              focusSearchSignal={focusSearchSignal}
              onFocusSearchHandled={consumeSearchFocus}
              onOpenKnowledge={() => setView("knowledge")}
              onOpenSettings={() => setView("settings")}
              onOpenModelLibrary={() => setView("library")}
            />
          ) : null}
          {view === "models" ? (
            <ModelsView
              downloads={downloads.downloads}
              onStart={downloads.start}
              onCancel={downloads.cancel}
              onPause={downloads.pause}
              onResume={downloads.resume}
            />
          ) : null}
          {view === "library" ? (
            <ModelLibraryView
              onUseModel={useModel}
              onStartDownload={downloads.start}
              pairTarget={libraryPairTarget}
              onPairTargetHandled={() => setLibraryPairTarget(null)}
              onNotify={setToast}
            />
          ) : null}
          {view === "compiler" ? (
            <ConverterView converter={converter} onUseModel={useModel} />
          ) : null}
          {view === "benchmark" ? (
            <BenchmarkView benchmark={benchmark} />
          ) : null}
          {view === "knowledge" ? <KnowledgeVaultView /> : null}
          {view === "mcp" ? <McpView /> : null}
          {view === "schedules" ? (
            <SchedulesView
              onOpenSession={(sessionId) => {
                chat.setActiveId(sessionId);
                setView("chat");
                window.dispatchEvent(new Event("janas:chat-history-changed"));
              }}
            />
          ) : null}
          {view === "settings" ? <SettingsView engine={engine} /> : null}
        </div>
      </main>

      <DownloadsTray
        downloads={downloads.downloads}
        onCancel={(id) => void downloads.cancel(id)}
        onPause={(id) => void downloads.pause(id)}
        onResume={(id) => void downloads.resume(id)}
        onClearFinished={downloads.clearFinished}
        onPairBase={(path) => {
          setLibraryPairTarget(path);
          setView("library");
        }}
        convertBusy={converter.running}
        builtHeads={downloads.builtHeads}
        onConvertHead={(head, main) => {
          setView("compiler");
          void converter.startHeadAfterDownload({ head, main });
        }}
        onPairDownloaded={async (kind, main, companion) => {
          try {
            const current = await api.inspectModelCompanions(main);
            const projector =
              kind === "projector" ? companion : current.vision.bound_path;
            const mtp = kind === "mtp" ? companion : current.mtp.bound_path;
            await api.pairModelCompanions(
              main,
              projector,
              null,
              8,
              mtp,
              [],
            );
            setToast(
              kind === "projector"
                ? "Vision projector paired beside the .jns model. Use the model or restart Janas to apply."
                : "MTP head paired beside the .jns model. Use the model or restart Janas to apply.",
            );
          } catch (err) {
            setToast(errorMessage(err));
            throw err;
          }
        }}
      />

      <ShortcutsModal
        open={shortcutsOpen}
        onClose={() => setShortcutsOpen(false)}
      />

      {toast ? (
        <div className="fixed bottom-5 left-1/2 z-50 -translate-x-1/2 animate-fade-in rounded-xl border border-acid-400/25 bg-ink-850 px-4 py-2.5 text-[11px] text-slate-200 shadow-panel">
          {toast}
        </div>
      ) : null}
    </div>
  );
}
