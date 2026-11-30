import { useEffect, useState } from "react";
import {
  AlertTriangle,
  RefreshCw,
  Shield,
  ShieldCheck,
  ShieldOff,
  WifiOff,
} from "lucide-react";

import { api } from "../../lib/api";
import { cn } from "../../lib/cn";
import { errorMessage } from "../../lib/format";
import type { AgentSandboxMode, SandboxStatus } from "../../types";
import { Button } from "../ui/Button";

const MODES: Array<{
  value: AgentSandboxMode;
  label: string;
  hint: string;
  icon: typeof Shield;
}> = [
  {
    value: "off",
    label: "Off",
    hint: "Approvals and workspace path checks only. The shell can read and write what your user can.",
    icon: ShieldOff,
  },
  {
    value: "workspace",
    label: "Workspace only",
    hint: "Host files are read-only; the workspace is writable and the network stays available.",
    icon: Shield,
  },
  {
    value: "strict",
    label: "Strict",
    hint: "The home folder is hidden, the workspace is writable and the shell has no network.",
    icon: ShieldCheck,
  },
];

interface AgentSandboxPanelProps {
  mode: AgentSandboxMode;
  onChange: (mode: AgentSandboxMode) => void;
}

export function AgentSandboxPanel({ mode, onChange }: AgentSandboxPanelProps) {
  const [status, setStatus] = useState<SandboxStatus | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const check = async () => {
    setBusy(true);
    setError(null);
    try {
      setStatus(await api.getSandboxStatus());
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(false);
    }
  };

  useEffect(() => {
    void check();
  }, []);

  const unavailable = status != null && !status.available && mode !== "off";

  return (
    <section className="panel p-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h3 className="text-[12px] font-semibold text-white">
            Agent shell sandbox
          </h3>
          <p className="mt-1 text-[10px] leading-4 text-slate-600">
            Optional OS-level isolation for commands the built-in agent runs.
            File tools are always scoped to the workspace; this also isolates the
            shell process. Changes apply when the run starts.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <span
            className={cn(
              "inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[9px] font-medium uppercase tracking-wider",
              status?.available
                ? "border-emerald-400/20 bg-emerald-400/5 text-emerald-300"
                : "border-amber-400/20 bg-amber-400/5 text-amber-300",
            )}
          >
            {status?.available ? (
              <ShieldCheck className="h-3 w-3" />
            ) : (
              <AlertTriangle className="h-3 w-3" />
            )}
            {status?.available ? "available" : status ? "unavailable" : "checking"}
          </span>
          <Button
            size="sm"
            variant="secondary"
            busy={busy}
            onClick={() => void check()}
            icon={<RefreshCw className="h-3.5 w-3.5" />}
          >
            Recheck
          </Button>
        </div>
      </div>

      {error ? (
        <div className="mt-3 rounded-lg border border-rose-400/20 bg-rose-500/5 px-3 py-2 text-[10px] text-rose-300">
          {error}
        </div>
      ) : null}

      {unavailable ? (
        <div className="mt-3 rounded-lg border border-amber-400/20 bg-amber-400/5 px-3 py-2 text-[10px] leading-4 text-amber-200/80">
          <p className="font-medium text-amber-200">
            This mode cannot start without bubblewrap.
          </p>
          <p className="mt-0.5">{status?.reason}</p>
          <p className="mt-1 text-amber-200/60">
            Shell tool calls will fail with an explanation rather than silently
            run unsandboxed. Install bubblewrap (
            <code className="font-mono text-amber-100">sudo apt install bubblewrap</code>
            ) or set the mode to Off.
          </p>
        </div>
      ) : status ? (
        <p className="mt-2 text-[9px] leading-4 text-slate-600">
          {status.reason}
          {status.version ? ` · ${status.version}` : ""}
        </p>
      ) : null}

      <div className="mt-3 grid gap-1.5 sm:grid-cols-3">
        {MODES.map((option) => {
          const Icon = option.icon;
          const active = mode === option.value;
          return (
            <button
              key={option.value}
              type="button"
              aria-pressed={active}
              onClick={() => onChange(option.value)}
              className={cn(
                "rounded-xl border px-3 py-2.5 text-left transition",
                active
                  ? "border-acid-400/40 bg-acid-400/10"
                  : "border-white/10 bg-white/[0.02] hover:bg-white/[0.05]",
              )}
            >
              <span className="flex items-center gap-1.5 text-[10.5px] font-medium text-slate-200">
                <Icon
                  className={cn(
                    "h-3.5 w-3.5",
                    active ? "text-acid-300" : "text-slate-500",
                  )}
                />
                {option.label}
              </span>
              <span className="mt-1 block text-[9px] leading-4 text-slate-600">
                {option.hint}
              </span>
            </button>
          );
        })}
      </div>

      {mode === "strict" ? (
        <p className="mt-2 inline-flex items-center gap-1.5 text-[9px] text-sky-300/70">
          <WifiOff className="h-3 w-3" />
          Network-dependent commands, downloads and package installs will fail in
          strict mode.
        </p>
      ) : null}

      <p className="mt-2 text-[8.5px] leading-4 text-slate-700">
        Only the built-in shell tool is sandboxed. MCP servers and the chat's own
        tool calls run in their own processes. Linux only for now.
      </p>
    </section>
  );
}
