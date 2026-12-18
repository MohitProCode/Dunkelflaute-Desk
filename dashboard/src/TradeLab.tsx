/** Trade Lab: cost playground, hourly tape, and per-trade inspector. */

import { useMemo, useState } from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { CHART, pnlClass } from "./theme";
import { Kpi, Panel } from "./ui";
import { fmt, fmtInt, fmtMoney, fmtPct, fmtSigned } from "./data";
import type { LabFile, LabHour } from "./data";
import {
  DEFAULT_RISK,
  EMPTY_FILTER,
  applyCost,
  applyRisk,
  auditStatus,
  filterTrades,
  paginate,
  summarize,
  toDaily,
} from "./lab";
import type { SizedTrade, TapeFilter } from "./lab";

const MODEL_ORDER = ["linear", "lgbm", "last_week", "persistence"];

const FEAT_GROUPS: { title: string; keys: [string, string][] }[] = [
  {
    title: "Day-ahead forecast (TSO, pre-gate)",
    keys: [
      ["residual_fc_gw", "Residual (GW)"],
      ["load_fc_gw", "Load (GW)"],
      ["wind_fc_gw", "Wind (GW)"],
      ["solar_fc_gw", "Solar (GW)"],
    ],
  },
  {
    title: "Model view (day-2 weather vintage)",
    keys: [
      ["implied_residual_gw", "Implied residual (GW)"],
      ["surprise_gw", "Surprise vs TSO (GW)"],
      ["central_temperature_2m_d2", "Temp d-2 (°C)"],
      ["central_wind_speed_100m_d2", "Wind100 d-2 (m/s)"],
      ["central_shortwave_radiation_d2", "Sun d-2 (W/m²)"],
    ],
  },
  {
    title: "Lags & storage/fuels (latest known)",
    keys: [
      ["lag_price_wk", "Price wk-ago (€)"],
      ["lag_residual_wk", "Residual wk-ago (GW)"],
      ["de_full_pct", "DE storage (%)"],
      ["storage_dev_pct", "Storage dev (pp)"],
      ["ttf_eur_mwh", "TTF (€/MWh)"],
      ["eua_eur_t", "EUA (€/t)"],
    ],
  },
];

export function TradeLab({ lab }: { lab: LabFile }) {
  const models = MODEL_ORDER.filter((m) => lab.models.includes(m));
  const [model, setModel] = useState(models.includes("linear") ? "linear" : (models[0] ?? ""));
  const [cost, setCost] = useState(1.5);
  const [riskOn, setRiskOn] = useState(false);
  const [riskCfg, setRiskCfg] = useState({
    targetVolAnnual: DEFAULT_RISK.targetVolAnnual ?? 3000,
    dayLossLimit: DEFAULT_RISK.dayLossLimit ?? 1500,
    maxDrawdown: DEFAULT_RISK.maxDrawdown ?? 3000,
  });
  const [filter, setFilter] = useState<TapeFilter>(EMPTY_FILTER);
  const [page, setPage] = useState(0);
  const [selected, setSelected] = useState<string | null>(null);

  const { trades: raw } = useMemo(
    () => applyCost(lab.hours, model, cost, lab.edge_multiple),
    [lab, model, cost]
  );
  const trades: SizedTrade[] = useMemo(
    () =>
      riskOn
        ? applyRisk(raw, { ...DEFAULT_RISK, ...riskCfg })
        : raw.map((t) => ({ ...t, size: 1 })),
    [raw, riskOn, riskCfg]
  );
  const kpis = useMemo(() => summarize(trades), [trades]);
  const daily = useMemo(() => toDaily(trades), [trades]);
  const filtered = useMemo(() => filterTrades(trades, filter), [trades, filter]);
  const tape = useMemo(() => paginate(filtered, page, 25), [filtered, page]);
  const byHour = useMemo(() => new Map(lab.hours.map((h) => [h.t, h])), [lab]);
  const best = useMemo(
    () => trades.reduce<SizedTrade | null>((acc, t) => (acc === null || t.pnl > acc.pnl ? t : acc), null),
    [trades]
  );
  const activeT = selected ?? best?.t ?? null;
  const activeTrade = activeT !== null ? (trades.find((t) => t.t === activeT) ?? null) : null;
  const activeHour = activeT !== null ? (byHour.get(activeT) ?? null) : null;
  const hurdle = 2.0 * cost * lab.edge_multiple;

  if (models.length === 0 || model === "") {
    return (
      <Panel title="Trade Lab">
        <p className="text-sm text-neutral-400">No trade data in this bundle.</p>
      </Panel>
    );
  }

  const setF = (patch: Partial<TapeFilter>) => {
    setFilter((f) => ({ ...f, ...patch }));
    setPage(0);
  };

  return (
    <div className="flex flex-col gap-4">
      <Panel title="Cost playground (positions recompute live)">
        <div className="flex flex-wrap items-center gap-2">
          {models.map((m) => (
            <button
              key={m}
              onClick={() => setModel(m)}
              className={`rounded border px-3 py-1 font-mono text-sm ${
                m === model
                  ? "border-amber-400/60 bg-amber-400/10 text-amber-300"
                  : "border-neutral-800 bg-neutral-900 text-neutral-400 hover:text-neutral-200"
              }`}
            >
              {m}
            </button>
          ))}
          <label className="ml-2 flex items-center gap-2 font-mono text-sm text-neutral-300">
            cost €/MWh
            <input
              type="range"
              min={0}
              max={5}
              step={0.25}
              value={cost}
              onChange={(e) => setCost(Number(e.target.value))}
              className="w-48 accent-amber-400"
              aria-label="Cost assumption in EUR per MWh"
            />
            <span className="w-12 text-amber-300">{cost.toFixed(2)}</span>
          </label>
          <span className="font-mono text-xs text-neutral-500">
            hurdle |edge| &gt; {fmt(hurdle)} € (2 × cost × {fmt(lab.edge_multiple, 1)})
          </span>
        </div>
        <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-2 border-t border-neutral-800 pt-2">
          <label className="flex items-center gap-2 font-mono text-sm text-neutral-300">
            <input
              type="checkbox"
              checked={riskOn}
              onChange={(e) => setRiskOn(e.target.checked)}
              className="accent-amber-400"
              aria-label="Risk overlay"
            />
            risk overlay
          </label>
          {riskOn && (
            <>
              <RiskSlider
                label="target vol €/yr"
                value={riskCfg.targetVolAnnual}
                min={500}
                max={10000}
                step={250}
                onChange={(v) => setRiskCfg((c) => ({ ...c, targetVolAnnual: v }))}
              />
              <RiskSlider
                label="day-loss limit €"
                value={riskCfg.dayLossLimit}
                min={250}
                max={5000}
                step={250}
                onChange={(v) => setRiskCfg((c) => ({ ...c, dayLossLimit: v }))}
              />
              <RiskSlider
                label="DD brake €"
                value={riskCfg.maxDrawdown}
                min={500}
                max={10000}
                step={250}
                onChange={(v) => setRiskCfg((c) => ({ ...c, maxDrawdown: v }))}
              />
            </>
          )}
        </div>
      </Panel>

      <div className="grid grid-cols-2 gap-3 md:grid-cols-6">
        <Kpi label="total PnL €" value={fmtMoney(kpis.total_pnl)} tone={pnlClass(kpis.total_pnl)} size="text-xl" />
        <Kpi label="hit rate" value={kpis.hit_rate === null ? "—" : fmtPct(kpis.hit_rate)} size="text-xl" />
        <Kpi label="traded" value={`${fmtInt(kpis.n_traded)} / ${fmtInt(kpis.n_hours)}`} sub={fmtPct(kpis.turnover)} size="text-xl" />
        <Kpi label="max DD €" value={fmtMoney(kpis.max_drawdown)} tone={pnlClass(kpis.max_drawdown)} size="text-xl" />
        <Kpi label="sharpe" value={fmt(kpis.sharpe)} size="text-xl" />
        <Kpi label="MAE €" value={fmt(kpis.mae)} size="text-xl" />
      </div>

      <Panel title={`Equity — ${model}@${cost.toFixed(2)}${riskOn ? " + risk" : ""} (recomputed, €)`}>
        <ResponsiveContainer width="100%" height={220}>
          <LineChart data={daily}>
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
            <ReferenceLine y={0} stroke={CHART.refLine} />
            <Line type="monotone" dataKey="equity" name="equity €" dot={false} stroke={CHART.curve[model] ?? CHART.curveFallback} strokeWidth={2} />
          </LineChart>
        </ResponsiveContainer>
      </Panel>

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        <Panel
          title={`Tape — ${fmtInt(tape.total)} hours (page ${tape.totalPages === 0 ? 0 : Math.min(page + 1, tape.totalPages)} of ${tape.totalPages})`}
          action={
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <select
                value={filter.side}
                onChange={(e) => setF({ side: e.target.value as TapeFilter["side"] })}
                className="rounded border border-neutral-800 bg-neutral-900 px-1 py-0.5 font-mono text-neutral-300"
                aria-label="Filter by side"
              >
                <option value="all">all sides</option>
                <option value="long">long</option>
                <option value="short">short</option>
                <option value="flat">flat</option>
              </select>
              <select
                value={filter.outcome}
                onChange={(e) => setF({ outcome: e.target.value as TapeFilter["outcome"] })}
                className="rounded border border-neutral-800 bg-neutral-900 px-1 py-0.5 font-mono text-neutral-300"
                aria-label="Filter by outcome"
              >
                <option value="all">win + loss</option>
                <option value="win">wins</option>
                <option value="loss">losses</option>
              </select>
              <input
                type="date"
                value={filter.from}
                onChange={(e) => setF({ from: e.target.value })}
                className="rounded border border-neutral-800 bg-neutral-900 px-1 py-0.5 font-mono text-neutral-300"
                aria-label="From date"
              />
              <input
                type="date"
                value={filter.to}
                onChange={(e) => setF({ to: e.target.value })}
                className="rounded border border-neutral-800 bg-neutral-900 px-1 py-0.5 font-mono text-neutral-300"
                aria-label="To date"
              />
            </div>
          }
        >
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-neutral-800 text-left text-[11px] uppercase tracking-wider text-neutral-500">
                  {(riskOn
                    ? ["hour (UTC)", "side", "size", "pred", "anchor", "edge", "actual", "PnL"]
                    : ["hour (UTC)", "side", "pred", "anchor", "edge", "actual", "PnL"]
                  ).map((h) => (
                    <th key={h} className="px-2 py-1 font-semibold">
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="font-mono tabular-nums">
                {tape.rows.map((t) => (
                  <tr
                    key={t.t}
                    onClick={() => setSelected(t.t)}
                    className={`cursor-pointer border-b border-neutral-800/60 last:border-0 hover:bg-neutral-800/50 ${
                      t.t === activeT ? "bg-amber-400/10" : ""
                    }`}
                  >
                    <td className="px-2 py-1 text-neutral-400">{t.t.slice(0, 13)}:00</td>
                    <td className={`px-2 py-1 font-bold ${t.pos > 0 ? "text-emerald-400" : t.pos < 0 ? "text-red-400" : "text-neutral-600"}`}>
                      {t.pos > 0 ? "LONG" : t.pos < 0 ? "SHORT" : "flat"}
                    </td>
                    {riskOn && <td className="px-2 py-1 text-neutral-400">{fmt(t.size)}</td>}
                    <td className="px-2 py-1 text-neutral-200">{fmt(t.pred)}</td>
                    <td className="px-2 py-1 text-neutral-400">{fmt(t.anchor)}</td>
                    <td className={`px-2 py-1 ${pnlClass(t.edge)}`}>{fmtSigned(t.edge)}</td>
                    <td className="px-2 py-1 text-neutral-200">{fmt(t.actual)}</td>
                    <td className={`px-2 py-1 font-bold ${pnlClass(t.pnl)}`}>{fmtSigned(t.pnl)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="mt-2 flex items-center justify-between">
            <button
              onClick={() => setPage((p) => Math.max(0, p - 1))}
              disabled={page === 0}
              className="rounded border border-neutral-800 px-2 py-0.5 font-mono text-xs text-neutral-300 disabled:opacity-40"
            >
              ← prev
            </button>
            <span className="font-mono text-xs text-neutral-500">click a row to inspect it</span>
            <button
              onClick={() => setPage((p) => p + 1)}
              disabled={page >= tape.totalPages - 1}
              className="rounded border border-neutral-800 px-2 py-0.5 font-mono text-xs text-neutral-300 disabled:opacity-40"
            >
              next →
            </button>
          </div>
        </Panel>

        <Inspector trade={activeTrade} hour={activeHour} hurdle={hurdle} cost={cost} model={model} />
      </div>
    </div>
  );
}

function RiskSlider({
  label,
  value,
  min,
  max,
  step,
  onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (v: number) => void;
}) {
  return (
    <label className="flex items-center gap-2 font-mono text-xs text-neutral-300">
      {label}
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="w-28 accent-amber-400"
        aria-label={label}
      />
      <span className="w-12 text-amber-300">{fmtInt(value)}</span>
    </label>
  );
}

function Inspector({
  trade,
  hour,
  hurdle,
  cost,
  model,
}: {
  trade: SizedTrade | null;
  hour: LabHour | null;
  hurdle: number;
  cost: number;
  model: string;
}) {
  if (trade === null || hour === null) {
    return (
      <Panel title="Why this trade?">
        <p className="text-sm text-neutral-400">Click any tape row to inspect it.</p>
      </Panel>
    );
  }
  const edgeAbs = trade.edge === null ? 0 : Math.abs(trade.edge);
  const scale = Math.max(hurdle * 1.5, edgeAbs, 1e-9);
  return (
    <Panel title={`Why this trade? — ${trade.t.slice(0, 13)}:00 UTC (${model}@${cost.toFixed(2)})`}>
      <div className="flex flex-col gap-3">
        <div className="grid grid-cols-3 gap-2 text-center">
          <div className="rounded border border-neutral-800 p-2">
            <div className="text-[10px] uppercase tracking-widest text-neutral-500">anchor (d-1)</div>
            <div className="font-mono text-lg text-neutral-200">{fmt(trade.anchor)} €</div>
          </div>
          <div className="rounded border border-neutral-800 p-2">
            <div className="text-[10px] uppercase tracking-widest text-neutral-500">model pred</div>
            <div className={`font-mono text-lg font-bold ${pnlClass(trade.edge)}`}>{fmt(trade.pred)} €</div>
          </div>
          <div className="rounded border border-neutral-800 p-2">
            <div className="text-[10px] uppercase tracking-widest text-neutral-500">actual</div>
            <div className="font-mono text-lg text-neutral-200">{fmt(trade.actual)} €</div>
          </div>
        </div>
        <div>
          <div className="mb-1 flex justify-between font-mono text-xs text-neutral-400">
            <span>
              edge {fmtSigned(trade.edge)} € vs hurdle {fmt(hurdle)} € →{" "}
              <span className={trade.pos > 0 ? "text-emerald-400" : trade.pos < 0 ? "text-red-400" : "text-neutral-500"}>
                {trade.pos > 0 ? "LONG" : trade.pos < 0 ? "SHORT" : "FLAT"}
              </span>
              {trade.size !== 1 && <span className="text-neutral-400"> @ {fmt(trade.size)}×</span>}
            </span>
            <span className={pnlClass(trade.pnl)}>PnL {fmtSigned(trade.pnl)} €</span>
          </div>
          <div className="relative h-3 rounded bg-neutral-800">
            <div
              className={`absolute left-0 top-0 h-3 rounded ${edgeAbs > hurdle ? "bg-amber-400" : "bg-neutral-600"}`}
              style={{ width: `${Math.min(100, (edgeAbs / scale) * 100)}%` }}
            />
            <div className="absolute top-[-4px] h-5 w-0.5 bg-red-400" style={{ left: `${Math.min(100, (hurdle / scale) * 100)}%` }} />
          </div>
        </div>
        {FEAT_GROUPS.map((g) => (
          <div key={g.title}>
            <div className="mb-1 text-[10px] font-semibold uppercase tracking-widest text-neutral-500">{g.title}</div>
            <dl className="grid grid-cols-2 gap-x-4 gap-y-0.5 md:grid-cols-3">
              {g.keys.map(([key, label]) => (
                <div key={key} className="flex justify-between font-mono text-xs">
                  <dt className="text-neutral-500">{label}</dt>
                  <dd className="text-neutral-200">{fmt(hour.feat[key] ?? null)}</dd>
                </div>
              ))}
            </dl>
          </div>
        ))}
        <Audit hour={hour} />
      </div>
    </Panel>
  );
}

function Audit({ hour }: { hour: LabHour }) {
  const rows: [string, string, string][] = [
    ["lag_price_d1", hour.asof.lag_price_d1, "price 24h earlier, its auction gate"],
    ["lag_price_wk", hour.asof.lag_price_wk, "price 8d earlier, its auction gate"],
    ["lag_residual_wk", hour.asof.lag_residual_wk, "residual 9d earlier, embargo + 7d"],
  ];
  return (
    <div>
      <div className="mb-1 text-[10px] font-semibold uppercase tracking-widest text-neutral-500">
        Knowability audit — gate {hour.gate.slice(0, 16)}Z
      </div>
      <table className="w-full font-mono text-xs">
        <tbody>
          {rows.map(([name, asof, rule]) => {
            const status = auditStatus(asof, hour.gate);
            return (
              <tr key={name} className="border-b border-neutral-800/60 last:border-0">
                <td className="py-0.5 pr-2 text-neutral-300">{name}</td>
                <td className="py-0.5 pr-2 text-neutral-500">{rule}</td>
                <td className="py-0.5 pr-2 text-neutral-400">{asof.slice(0, 16)}Z</td>
                <td
                  className={`py-0.5 text-right font-bold ${
                    status === "known" ? "text-emerald-400" : "text-amber-300"
                  }`}
                >
                  {status === "known" ? "✓ pre-gate" : "○ post-gate → NaN"}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <p className="mt-1 font-mono text-[11px] text-neutral-500">
        Forecasts/vintages: day-2 model runs complete 48h before valid time; storage/fuels: latest
        gas-day close with as-of ≤ gate. Post-gate stamps (autumn clock-change days) correctly
        yield NaN — the embargo had not cleared, so the join contributes nothing.
      </p>
    </div>
  );
}
