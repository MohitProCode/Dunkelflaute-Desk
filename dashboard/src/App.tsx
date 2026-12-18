import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { useEffect, useState } from "react";
import { fmt, fmtInt, fmtMoney, fmtPct, fmtSigned, loadAll, modelKey, modelLabel } from "./data";
import type { DashboardData, EquityCurve, ManifestFile, ModelMetrics } from "./data";
import { CHART, pnlClass } from "./theme";
import { Kpi, Panel } from "./ui";
import { About, Agent, Episode, Regimes } from "./views";
import { TradeLab } from "./TradeLab";
import { Pipeline } from "./Pipeline";

type Tab = "overview" | "lab" | "regimes" | "episode" | "pipeline" | "agent" | "about";

const TABS: { id: Tab; label: string }[] = [
  { id: "overview", label: "Overview" },
  { id: "lab", label: "Trade Lab" },
  { id: "regimes", label: "Regimes" },
  { id: "episode", label: "Case study" },
  { id: "pipeline", label: "Pipeline" },
  { id: "agent", label: "Agent eval" },
  { id: "about", label: "About" },
];

export default function App() {
  const [tab, setTab] = useState<Tab>("overview");
  const [data, setData] = useState<DashboardData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState("linear@1.5");

  useEffect(() => {
    loadAll().then(setData).catch((e: Error) => setError(e.message));
  }, []);

  const models = data?.[0].models;
  const active = models?.find((m) => modelKey(m) === selected) ?? models?.[0] ?? null;

  return (
    <div className="min-h-screen bg-neutral-950 text-neutral-200">
      <header className="border-b border-neutral-800">
        <div className="mx-auto flex max-w-[1500px] flex-wrap items-center gap-x-6 gap-y-2 px-3 py-2.5">
          <div>
            <h1 className="flex items-center text-lg font-bold uppercase tracking-wide text-neutral-100">
              <span aria-hidden className="mr-2 inline-block h-2.5 w-2.5 bg-amber-400" />
              dunkelflaute-desk
            </h1>
            <p className="text-[11px] uppercase tracking-widest text-neutral-500">
              DE-LU day-ahead · weather-to-power
            </p>
          </div>
          <div className="ml-auto flex flex-wrap items-center gap-x-5 gap-y-1 font-mono text-xs">
            <DeskClock />
            {data && <SourceBadge manifest={data[5]} />}
          </div>
        </div>
        {data && <Ticker models={data[0].models} />}
        <nav className="mx-auto flex max-w-[1500px] gap-1 px-3" aria-label="Desk views">
          {TABS.map((t) => (
            <button
              key={t.id}
              onClick={() => setTab(t.id)}
              aria-pressed={tab === t.id}
              className={`border-b-2 px-3 py-2 text-xs font-semibold uppercase tracking-wider ${
                tab === t.id
                  ? "border-amber-400 text-amber-300"
                  : "border-transparent text-neutral-500 hover:text-neutral-200"
              }`}
            >
              {t.label}
            </button>
          ))}
        </nav>
      </header>
      <main className="mx-auto max-w-[1500px] px-3 py-3">
        {error && (
          <div className="rounded border border-red-900 bg-red-950/40 p-4 font-mono text-sm text-red-300">
            FEED ERROR · {error}
          </div>
        )}
        {!error && !data && (
          <p className="font-mono text-sm text-neutral-500">Loading desk data…</p>
        )}
        {data && tab === "overview" && active && (
          <Overview data={data} active={active} onSelect={setSelected} />
        )}
        {data && tab === "lab" && <TradeLab lab={data[6]} />}
        {data && tab === "regimes" && <Regimes data={data} />}
        {data && tab === "episode" && <Episode data={data} />}
        {data && tab === "pipeline" && <Pipeline manifest={data[5]} lab={data[6]} />}
        {data && tab === "agent" && <Agent data={data} />}
        {data && tab === "about" && <About data={data} />}
      </main>
      {data && <StatusBar manifest={data[5]} />}
    </div>
  );
}

const utcFmt = new Intl.DateTimeFormat("en-GB", {
  timeZone: "UTC",
  hour: "2-digit",
  minute: "2-digit",
  second: "2-digit",
  hour12: false,
});
const berlinFmt = new Intl.DateTimeFormat("en-GB", {
  timeZone: "Europe/Berlin",
  hour: "2-digit",
  minute: "2-digit",
  second: "2-digit",
  hour12: false,
});

function DeskClock() {
  const [now, setNow] = useState(() => new Date());
  useEffect(() => {
    const id = setInterval(() => setNow(new Date()), 1000);
    return () => clearInterval(id);
  }, []);
  return (
    <div className="flex gap-4 tabular-nums" aria-label="Desk clocks">
      <span>
        <span className="text-neutral-500">UTC </span>
        <span className="text-neutral-200">{utcFmt.format(now)}</span>
      </span>
      <span>
        <span className="text-neutral-500">BERLIN </span>
        <span className="text-neutral-200">{berlinFmt.format(now)}</span>
      </span>
    </div>
  );
}

function SourceBadge({ manifest }: { manifest: ManifestFile }) {
  const live = manifest.source === "live";
  return (
    <span
      className={`rounded-sm px-2 py-1 text-[11px] font-bold tracking-wider ${
        live ? "bg-emerald-400 text-neutral-950" : "bg-amber-400 text-neutral-950"
      }`}
    >
      {live ? "LIVE DATA" : "SYNTHETIC DATA"} · {manifest.window_start}…{manifest.window_end}
    </span>
  );
}

function Ticker({ models }: { models: ModelMetrics[] }) {
  const items = models.map((m) => (
    <span key={modelKey(m)} className="flex items-center gap-2 px-4 tabular-nums">
      <span className="font-semibold text-neutral-400">{modelLabel(m)}</span>
      <span className={`font-bold ${pnlClass(m.total_pnl)}`}>{fmtSigned(m.total_pnl)}€</span>
      <span className="text-neutral-500">SH {fmt(m.sharpe)}</span>
    </span>
  ));
  return (
    <div className="overflow-hidden border-y border-neutral-800/70 bg-neutral-900/60 py-1 font-mono text-[11px]">
      <div className="ticker-track">
        <div className="flex divide-x divide-neutral-800">{items}</div>
        <div className="flex divide-x divide-neutral-800" aria-hidden>
          {items}
        </div>
      </div>
    </div>
  );
}

function StatusBar({ manifest }: { manifest: ManifestFile }) {
  return (
    <footer className="border-t border-neutral-800">
      <div className="mx-auto flex max-w-[1500px] flex-wrap gap-x-6 gap-y-1 px-3 py-2 font-mono text-[11px] text-neutral-500">
        <span>WALK-FORWARD 120D TRAIN · 7D STEP · 7D EMBARGO · CASH-SETTLED HOURLY</span>
        <span className="ml-auto">GENERATED {manifest.generated_at.replace("T", " ").slice(0, 19)} UTC</span>
      </div>
    </footer>
  );
}

function Overview({
  data,
  active,
  onSelect,
}: {
  data: DashboardData;
  active: ModelMetrics;
  onSelect: (key: string) => void;
}) {
  const [metrics, equity] = [data[0], data[1]];
  const merged = equity.curves[0]?.points.map((p, i) => ({
    t: p.t.slice(0, 10),
    ...Object.fromEntries(equity.curves.map((c) => [c.model, c.points[i]?.equity ?? null])),
  }));
  const activeCurve = equity.curves.find((c) => c.model === active.model) ?? null;
  return (
    <div className="flex flex-col gap-3">
      <div className="grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-6">
        <Kpi
          label="Total PnL"
          value={`${fmtMoney(active.total_pnl)} €`}
          sub={`${modelLabel(active)} · after costs`}
          tone={pnlClass(active.total_pnl)}
        />
        <Kpi label="Sharpe" value={fmt(active.sharpe)} />
        <Kpi label="Hit rate" value={fmt(active.hit_rate, 3)} />
        <Kpi
          label="Max drawdown"
          value={`${fmtMoney(active.max_drawdown)} €`}
          tone={pnlClass(active.max_drawdown)}
        />
        <Kpi label="Traded hours" value={fmtInt(active.n_traded)} />
        <Kpi label="Turnover" value={fmt(active.turnover, 3)} />
      </div>
      <Panel
        title="Cumulative PnL by model (daily, walk-forward, after costs)"
        action={<span className="font-mono text-[11px] text-amber-300">{modelLabel(active)}</span>}
      >
        <ResponsiveContainer width="100%" height={300}>
          <LineChart data={merged}>
            <CartesianGrid strokeDasharray="3 3" stroke={CHART.grid} />
            <XAxis
              dataKey="t"
              minTickGap={40}
              tick={{ fontSize: 11, fill: CHART.tick, fontFamily: "var(--font-mono)" }}
            />
            <YAxis
              tick={{ fontSize: 11, fill: CHART.tick, fontFamily: "var(--font-mono)" }}
              tickFormatter={(v: number) => fmtMoney(v, 0)}
            />
            <Tooltip {...CHART.tooltip} />
            <Legend wrapperStyle={{ fontSize: 12, fontFamily: "var(--font-mono)" }} />
            <ReferenceLine y={0} stroke={CHART.refLine} />
            {equity.curves.map((c) => {
              const emphasized = c.model === active.model;
              return (
                <Line
                  key={c.model}
                  type="monotone"
                  dataKey={c.model}
                  dot={false}
                  stroke={CHART.curve[c.model] ?? CHART.curveFallback}
                  strokeWidth={emphasized ? 2.5 : 1.25}
                  strokeOpacity={emphasized ? 1 : 0.35}
                />
              );
            })}
          </LineChart>
        </ResponsiveContainer>
      </Panel>
      {activeCurve && (
        <Panel title={`Daily P&L — ${modelLabel(active)} (€, after costs)`}>
          <ResponsiveContainer width="100%" height={180}>
            <BarChart data={activeCurve.daily}>
              <CartesianGrid strokeDasharray="3 3" stroke={CHART.grid} />
              <XAxis
                dataKey="t"
                minTickGap={40}
                tick={{ fontSize: 11, fill: CHART.tick, fontFamily: "var(--font-mono)" }}
                tickFormatter={(t: string) => t.slice(0, 10)}
              />
              <YAxis
                tick={{ fontSize: 11, fill: CHART.tick, fontFamily: "var(--font-mono)" }}
                tickFormatter={(v: number) => fmtMoney(v, 0)}
              />
              <Tooltip {...CHART.tooltip} />
              <ReferenceLine y={0} stroke={CHART.refLine} />
              <Bar dataKey="pnl" name="daily PnL €">
                {activeCurve.daily.map((d) => (
                  <Cell key={d.t} fill={d.pnl >= 0 ? CHART.up : CHART.down} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </Panel>
      )}
      <Panel title="Risk by model (daily P&L, after costs)">
        <RiskTable curves={equity.curves} active={active} />
      </Panel>
      <Panel title="Results table (generated — never hand-edited)" action={<BlotterHint />}>
        <Blotter models={metrics.models} active={active} onSelect={onSelect} />
      </Panel>
    </div>
  );
}

function RiskTable({ curves, active }: { curves: EquityCurve[]; active: ModelMetrics }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-sm">
        <thead>
          <tr className="border-b border-neutral-800 text-left text-[11px] uppercase tracking-wider text-neutral-500">
            {["model", "VaR95 €", "best €", "worst €", "PF", "W/L days", "long", "short"].map(
              (h) => (
                <th key={h} className="px-2 py-1 font-semibold">
                  {h}
                </th>
              )
            )}
          </tr>
        </thead>
        <tbody className="font-mono tabular-nums">
          {curves.map((c) => {
            const isActive = c.model === active.model;
            const r = c.risk;
            return (
              <tr key={c.model} className={`border-b border-neutral-800/60 last:border-0 ${isActive ? "bg-amber-400/10" : ""}`}>
                <td className={`px-2 py-1 font-bold ${isActive ? "text-amber-300" : "text-neutral-100"}`}>{c.model}</td>
                <td className={`px-2 py-1 ${pnlClass(r.var95_daily)}`}>{fmtMoney(r.var95_daily)}</td>
                <td className={`px-2 py-1 ${pnlClass(r.best_day)}`}>{fmtMoney(r.best_day)}</td>
                <td className={`px-2 py-1 ${pnlClass(r.worst_day)}`}>{fmtMoney(r.worst_day)}</td>
                <td className="px-2 py-1 text-neutral-300">{fmt(r.profit_factor)}</td>
                <td className="px-2 py-1 text-neutral-400">
                  {fmtInt(r.win_days)} / {fmtInt(r.loss_days)}
                </td>
                <td className="px-2 py-1 text-neutral-400">{fmtPct(r.exposure_long)}</td>
                <td className="px-2 py-1 text-neutral-400">{fmtPct(r.exposure_short)}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function BlotterHint() {
  return <span className="font-mono text-[11px] text-neutral-500">CLICK ROW TO SELECT MODEL</span>;
}

function Blotter({
  models,
  active,
  onSelect,
}: {
  models: ModelMetrics[];
  active: ModelMetrics;
  onSelect: (key: string) => void;
}) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-sm">
        <thead>
          <tr className="border-b border-neutral-800 text-left text-[11px] uppercase tracking-wider text-neutral-500">
            {["model", "cost", "n trd", "hit", "PnL €", "Sharpe", "max DD €", "turn", "MAE"].map(
              (h) => (
                <th key={h} className="px-2 py-1 font-semibold">
                  {h}
                </th>
              )
            )}
          </tr>
        </thead>
        <tbody className="font-mono tabular-nums">
          {models.map((m) => {
            const isActive = modelKey(m) === modelKey(active);
            return (
              <tr
                key={modelKey(m)}
                onClick={() => onSelect(modelKey(m))}
                className={`cursor-pointer border-b border-neutral-800/60 last:border-0 hover:bg-neutral-800/60 ${
                  isActive ? "bg-amber-400/10" : ""
                }`}
              >
                <td className="px-2 py-1">
                  <button
                    onClick={() => onSelect(modelKey(m))}
                    aria-pressed={isActive}
                    title={`Select ${modelLabel(m)}`}
                    className={`font-bold ${isActive ? "text-amber-300" : "text-neutral-100"}`}
                  >
                    {m.model}
                  </button>
                </td>
                <td className="px-2 py-1 text-neutral-400">{fmt(m.cost)}</td>
                <td className="px-2 py-1 text-neutral-400">{fmtInt(m.n_traded)}</td>
                <td className="px-2 py-1 text-neutral-400">{fmt(m.hit_rate, 3)}</td>
                <td className={`px-2 py-1 font-bold ${pnlClass(m.total_pnl)}`}>
                  {fmtMoney(m.total_pnl)}
                </td>
                <td className="px-2 py-1 text-neutral-300">{fmt(m.sharpe)}</td>
                <td className={`px-2 py-1 ${pnlClass(m.max_drawdown)}`}>{fmtMoney(m.max_drawdown)}</td>
                <td className="px-2 py-1 text-neutral-400">{fmt(m.turnover, 3)}</td>
                <td className="px-2 py-1 text-neutral-400">{fmt(m.mae)}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
