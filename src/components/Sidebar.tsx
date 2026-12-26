import {
  AlarmClock,
  Binary,
  Boxes,
  Compass,
  Cpu,
  Database,
  Gauge,
  Keyboard,
  Loader2,
  MessageSquare,
  Play,
  Plug,
  Settings,
  Square,
} from "lucide-react";

import { cn } from "../lib/cn";
import { engineActionLabel, engineLabel } from "../lib/engine-controller";
import { basename } from "../lib/format";
import { remoteHostLabel } from "../lib/remoteLink";
import { shortcutKeys, shortcutLabel } from "../lib/shortcuts";
import type { EngineController } from "../hooks/useEngine";
import { useEngineSelection } from "../hooks/useSettings";
import type { ViewId } from "../types";
import { Logo } from "./Logo";
import { Button } from "./ui/Button";
import { EngineStatusPill } from "./ui/EngineStatusPill";

interface SidebarProps {
  view: ViewId;
  onNavigate: (view: ViewId) => void;
  engine: EngineController;
  onOpenShortcuts: () => void;
}

const NAV: Array<{
  id: ViewId;
  label: string;
  hint: string;
  icon: typeof MessageSquare;
}> = [
  { id: "chat", label: "Chat", hint: "Streaming workspace", icon: MessageSquare },
  { id: "models", label: "Models", hint: "Hugging Face explorer", icon: Compass },
  { id: "library", label: "Library", hint: "Local model shelf", icon: Boxes },
  { id: "compiler", label: "Compiler", hint: "GGUF to JNS", icon: Binary },
  {
    id: "benchmark",
    label: "Bench",
    hint: "Side-by-side runs",
    icon: Gauge,
  },
  {
    id: "knowledge",
    label: "Knowledge",
    hint: "Local document vault",
    icon: Database,
  },
  { id: "mcp", label: "MCP Hub", hint: "Local tool servers", icon: Plug },
  {
    id: "schedules",
    label: "Schedules",
    hint: "Wakeup timers",
    icon: AlarmClock,
  },
  { id: "settings", label: "Settings", hint: "Runtime and paths", icon: Settings },
];

export function Sidebar({
  view,
  onNavigate,
  engine,
  onOpenShortcuts,
}: SidebarProps) {
  const { snapshot, busy } = engine;
  const running = snapshot.status !== "disconnected";
  // Follow the same selection as the panel and the composer badge. While the
  // child is stopped the snapshot has no model or live port, so read the
  // selected engine's configured values instead of falling back to Janas.
  const selection = useEngineSelection();
  const kind = engine.selected;
  const isRemote = kind === "remote";
  // Only trust the snapshot while it belongs to the selected engine. During a
  // switch the old child is still alive, so use the target's configured model
  // and port until the new process publishes its own. A Remote Link has no
  // pid, so its status carries readiness.
  const launched =
    engine.active?.kind === kind &&
    (isRemote ? snapshot.status !== "disconnected" : snapshot.pid !== null);
  const modelPath =
    (launched ? snapshot.model : "") ||
    (isRemote
      ? selection.remoteModel
      : kind === "llama"
        ? selection.llamaModel
        : selection.janasModel);
  const port = launched
    ? snapshot.port
    : kind === "llama"
      ? selection.llamaPort
      : selection.janasPort;
  const remoteBaseUrl =
    engine.active?.kind === "remote" && engine.active.base_url
      ? engine.active.base_url
      : selection.remoteBaseUrl;

  return (
    <aside className="flex w-[248px] shrink-0 flex-col border-r border-white/5 bg-ink-900/50">
      <div className="flex items-center gap-3 px-5 py-5">
        <Logo className="h-9 w-9" />
        <div className="min-w-0">
          <p className="text-sm font-semibold tracking-tight text-white">
            MikroTitan
          </p>
          <p className="text-[10px] uppercase tracking-[0.18em] text-slate-600">
            local inference
          </p>
        </div>
      </div>

      <nav className="space-y-1 px-3">
        {NAV.map((item) => {
          const Icon = item.icon;
          const active = view === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => onNavigate(item.id)}
              className={cn(
                "group flex w-full items-center gap-3 rounded-xl px-3 py-2.5 text-left transition",
                active
                  ? "bg-white/[0.06] text-white"
                  : "text-slate-400 hover:bg-white/[0.03] hover:text-slate-200",
              )}
            >
              <span
                className={cn(
                  "flex h-7 w-7 items-center justify-center rounded-lg border transition",
                  active
                    ? "border-acid-400/30 bg-acid-400/10 text-acid-300"
                    : "border-white/5 bg-white/[0.02] text-slate-500 group-hover:text-slate-300",
                )}
              >
                <Icon className="h-3.5 w-3.5" />
              </span>
              <span className="min-w-0 flex-1">
                <span className="block text-[13px] font-medium">
                  {item.label}
                </span>
                <span className="block truncate text-[10px] text-slate-600">
                  {item.hint}
                </span>
              </span>
            </button>
          );
        })}
      </nav>

      <div className="mt-auto space-y-3 p-3">
        <div className="rounded-2xl border border-white/10 bg-ink-850 p-3.5">
          <div className="flex items-center justify-between gap-2">
            <EngineStatusPill
              kind={kind}
              status={snapshot.status}
              detail={snapshot.detail}
              profileName={selection.remoteProfileName}
              baseUrl={remoteBaseUrl}
            />
            <span className="flex min-w-0 items-center gap-1 text-[10px] text-slate-600">
              <Cpu className="h-3 w-3 shrink-0" />
              <span className="truncate">
                {isRemote ? remoteHostLabel(remoteBaseUrl) || "remote" : `:${port}`}
              </span>
            </span>
          </div>

          <p className="mt-3 flex items-center gap-1.5 text-[9px] uppercase tracking-[0.16em] text-slate-600">
            <Cpu className="h-2.5 w-2.5" />
            {engineLabel(kind)}
          </p>
          <p className="mt-1.5 truncate text-xs font-medium text-slate-300">
            {modelPath
              ? isRemote
                ? modelPath
                : basename(modelPath)
              : isRemote
                ? selection.remoteProfileName
                  ? "No model selected"
                  : "No Link profile"
                : kind === "llama"
                  ? "No GGUF selected"
                  : "No model selected"}
          </p>
          <p className="mt-0.5 line-clamp-2 text-[10px] leading-4 text-slate-600">
            {snapshot.detail}
          </p>

          {engine.error ? (
            <p className="mt-2 text-[10px] leading-4 text-rose-300">
              {engine.error}
            </p>
          ) : null}
          {engine.adapterWarning &&
          engine.active?.kind === engine.adapterWarning.engine ? (
            <p className="mt-2 text-[10px] leading-4 text-amber-300/80">
              {engine.adapterWarning.message}
            </p>
          ) : null}

          <Button
            size="sm"
            variant={running ? "secondary" : "primary"}
            busy={busy}
            className="mt-3 w-full justify-center"
            onClick={() => {
              if (running) void engine.stop();
              else void engine.start();
            }}
            icon={
              busy ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : running ? (
                <Square className="h-3 w-3" />
              ) : (
                <Play className="h-3 w-3" />
              )
            }
          >
            {engineActionLabel(kind, running)}
          </Button>
        </div>

        <button
          type="button"
          onClick={onOpenShortcuts}
          title={`Keyboard shortcuts (${shortcutLabel("open-shortcuts")})`}
          className="flex w-full items-center justify-between rounded-xl border border-white/5 bg-white/[0.02] px-3 py-2 text-[10.5px] text-slate-500 transition hover:border-white/10 hover:text-slate-200"
        >
          <span className="flex items-center gap-2">
            <Keyboard className="h-3.5 w-3.5" />
            Keyboard shortcuts
          </span>
          <span className="font-mono text-[9px] text-slate-600">
            {shortcutKeys("open-shortcuts")[0]}
          </span>
        </button>

        <p className="px-1 text-[10px] leading-4 text-slate-600">
          {isRemote
            ? `Remote Link forwards prompts to ${
                remoteHostLabel(remoteBaseUrl) || "the configured endpoint"
              }. Prompts leave this machine.`
            : engine.active?.kind === "llama"
              ? "llama.cpp runs on this machine. Prompts never leave it."
              : "janas-server runs on this machine. Prompts never leave it."}
        </p>
      </div>
    </aside>
  );
}
