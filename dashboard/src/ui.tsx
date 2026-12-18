/** Shared trading-desk primitives: panels, KPI tiles, chart theme. */

import type { ReactNode } from "react";

export function Panel({
  title,
  action,
  children,
}: {
  title: string;
  action?: ReactNode;
  children: ReactNode;
}) {
  return (
    <section className="rounded border border-neutral-800 bg-neutral-900">
      <header className="flex items-center justify-between gap-2 border-b border-neutral-800 px-3 py-2">
        <h2 className="text-[11px] font-semibold uppercase tracking-widest text-neutral-400">
          {title}
        </h2>
        {action}
      </header>
      <div className="p-3">{children}</div>
    </section>
  );
}

export function Kpi({
  label,
  value,
  sub,
  tone,
  size = "text-2xl",
}: {
  label: string;
  value: string;
  sub?: string;
  tone?: string;
  size?: string;
}) {
  return (
    <div className="rounded border border-neutral-800 bg-neutral-900 px-3 py-2">
      <div className="text-[10px] font-semibold uppercase tracking-widest text-neutral-500">
        {label}
      </div>
      <div className={`font-mono font-bold tabular-nums ${size} ${tone ?? "text-neutral-100"}`}>
        {value}
      </div>
      {sub && <div className="truncate font-mono text-[11px] text-neutral-500">{sub}</div>}
    </div>
  );
}
