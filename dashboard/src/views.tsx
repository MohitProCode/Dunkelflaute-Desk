/** Desk views for regimes, the dunkelflaute case study, agent eval, and about. */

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
import { fmt, fmtInt, fmtMoney } from "./data";
import type { DashboardData, EvalFile, RegimeRow } from "./data";
import { CHART, pnlClass } from "./theme";
import { Kpi, Panel } from "./ui";

export function Regimes({ data }: { data: DashboardData }) {
  const regimes = data[2];
  return (
    <div className="flex flex-col gap-3">
      <Panel title={`PnL by forecast-residual decile (${regimes.model}, after costs)`}>
        <ResponsiveContainer width="100%" height={300}>
          <BarChart data={regimes.rows}>
            <CartesianGrid strokeDasharray="3 3" stroke={CHART.grid} />
            <XAxis
              dataKey="decile"
              tick={{ fontSize: 11, fill: CHART.tick, fontFamily: "var(--font-mono)" }}
              label={{
                value: "residual decile (0=low)",
                position: "insideBottom",
                offset: -2,
                fontSize: 11,
                fill: CHART.tick,
              }}
            />
            <YAxis tick={{ fontSize: 11, fill: CHART.tick, fontFamily: "var(--font-mono)" }} />
            <Tooltip {...CHART.tooltip} />
            <ReferenceLine y={0} stroke={CHART.refLine} />
            <Bar dataKey="pnl" name="PnL €">
              {regimes.rows.map((r: RegimeRow) => (
                <Cell key={r.decile} fill={r.pnl >= 0 ? CHART.up : CHART.down} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </Panel>
      <Panel title="Regime detail">
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-neutral-800 text-left text-[11px] uppercase tracking-wider text-neutral-500">
                {["decile", "hours", "traded", "PnL €", "hit"].map((h) => (
                  <th key={h} className="px-2 py-1 font-semibold">
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="font-mono tabular-nums">
              {regimes.rows.map((r) => (
                <tr key={r.decile} className="border-b border-neutral-800/60 last:border-0">
                  <td className="px-2 py-1 text-neutral-200">{r.decile}</td>
                  <td className="px-2 py-1 text-neutral-400">{fmtInt(r.n_hours)}</td>
                  <td className="px-2 py-1 text-neutral-400">{fmtInt(r.n_traded)}</td>
                  <td className={`px-2 py-1 ${pnlClass(r.pnl)}`}>{fmtMoney(r.pnl)}</td>
                  <td className="px-2 py-1 text-neutral-400">{fmt(r.hit_rate, 3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>
    </div>
  );
}

export function Episode({ data }: { data: DashboardData }) {
  const ep = data[3];
  return (
    <div className="flex flex-col gap-3">
      <div className="grid grid-cols-2 gap-3 xl:grid-cols-4">
        <Kpi
          label="Window"
          value={`${ep.start.slice(0, 10)} … ${ep.end.slice(0, 10)}`}
          sub="highest 72h mean residual"
          size="text-base"
        />
        <Kpi label="Peak residual" value={`${fmt(ep.peak_residual)} GW`} />
        <Kpi label="Max price" value={`${fmtMoney(ep.max_price)} €/MWh`} />
        <Kpi
          label="Window trade PnL"
          value={ep.trade_pnl === null ? "—" : `${fmtMoney(ep.trade_pnl)} €`}
          sub={ep.trade_n === null ? "run backtests first" : `${fmtInt(ep.trade_n)} hours traded`}
          tone={pnlClass(ep.trade_pnl)}
        />
      </div>
      <Panel title="Residual load: day-ahead forecast vs actual (GW)">
        <ResponsiveContainer width="100%" height={280}>
          <LineChart data={ep.hourly}>
            <CartesianGrid strokeDasharray="3 3" stroke={CHART.grid} />
            <XAxis
              dataKey="t"
              minTickGap={60}
              tick={{ fontSize: 11, fill: CHART.tick, fontFamily: "var(--font-mono)" }}
              tickFormatter={(t: string) => t.slice(5, 13)}
            />
            <YAxis tick={{ fontSize: 11, fill: CHART.tick, fontFamily: "var(--font-mono)" }} />
            <Tooltip {...CHART.tooltip} />
            <Legend wrapperStyle={{ fontSize: 12, fontFamily: "var(--font-mono)" }} />
            <Line type="monotone" dataKey="residual" name="actual" dot={false} stroke={CHART.down} strokeWidth={2} />
            <Line type="monotone" dataKey="residual_fc" name="forecast" dot={false} stroke="#60a5fa" strokeWidth={2} />
          </LineChart>
        </ResponsiveContainer>
      </Panel>
      <Panel title="Day-ahead price and clean spark spread (€/MWh)">
        <ResponsiveContainer width="100%" height={280}>
          <LineChart data={ep.hourly}>
            <CartesianGrid strokeDasharray="3 3" stroke={CHART.grid} />
            <XAxis
              dataKey="t"
              minTickGap={60}
              tick={{ fontSize: 11, fill: CHART.tick, fontFamily: "var(--font-mono)" }}
              tickFormatter={(t: string) => t.slice(5, 13)}
            />
            <YAxis tick={{ fontSize: 11, fill: CHART.tick, fontFamily: "var(--font-mono)" }} />
            <Tooltip {...CHART.tooltip} />
            <Legend wrapperStyle={{ fontSize: 12, fontFamily: "var(--font-mono)" }} />
            <ReferenceLine y={0} stroke={CHART.refLine} />
            <Line type="monotone" dataKey="price" name="price" dot={false} stroke={CHART.up} strokeWidth={2} />
            <Line type="monotone" dataKey="spark" name="spark" dot={false} stroke="#fbbf24" strokeWidth={2} />
          </LineChart>
        </ResponsiveContainer>
      </Panel>
      <Panel title="Position — linear@1.50 (1 long / 0 flat / −1 short)">
        <ResponsiveContainer width="100%" height={140}>
          <BarChart data={ep.hourly}>
            <CartesianGrid strokeDasharray="3 3" stroke={CHART.grid} />
            <XAxis
              dataKey="t"
              minTickGap={60}
              tick={{ fontSize: 11, fill: CHART.tick, fontFamily: "var(--font-mono)" }}
              tickFormatter={(t: string) => t.slice(5, 13)}
            />
            <YAxis
              domain={[-1, 1]}
              ticks={[-1, 0, 1]}
              tick={{ fontSize: 11, fill: CHART.tick, fontFamily: "var(--font-mono)" }}
            />
            <Tooltip {...CHART.tooltip} />
            <ReferenceLine y={0} stroke={CHART.refLine} />
            <Bar dataKey="pos" name="position">
              {ep.hourly.map((h) => (
                <Cell
                  key={h.t}
                  fill={h.pos === 1 ? CHART.up : h.pos === -1 ? CHART.down : "#525252"}
                />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </Panel>
    </div>
  );
}

export function Agent({ data }: { data: DashboardData }) {
  const ev: EvalFile = data[4];
  return (
    <div className="flex flex-col gap-3">
      <div className="grid grid-cols-2 gap-3 xl:grid-cols-5">
        <Kpi label="Cases" value={fmtInt(ev.n_cases)} />
        <Kpi label="Numeric accuracy" value={fmt(ev.numeric_accuracy, 3)} />
        <Kpi label="Abstention rate" value={fmt(ev.abstention_rate, 3)} />
        <Kpi label="Mean tokens" value={fmtMoney(ev.mean_tokens)} />
        <Kpi label="Mean latency" value={`${fmt(ev.mean_latency_seconds, 2)} s`} />
      </div>
      <Panel title="Unsupported-claim rate: verifier on vs off">
        <ResponsiveContainer width="100%" height={260}>
          <BarChart
            data={[
              { name: "verifier on", rate: ev.unsupported_with_verifier },
              { name: "verifier off", rate: ev.unsupported_without_verifier },
            ]}
          >
            <CartesianGrid strokeDasharray="3 3" stroke={CHART.grid} />
            <XAxis dataKey="name" tick={{ fontSize: 12, fill: CHART.tick, fontFamily: "var(--font-mono)" }} />
            <YAxis domain={[0, 1]} tick={{ fontSize: 11, fill: CHART.tick, fontFamily: "var(--font-mono)" }} />
            <Tooltip {...CHART.tooltip} />
            <Bar dataKey="rate" name="unsupported rate">
              <Cell fill={CHART.up} />
              <Cell fill={CHART.down} />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
        <p className="mt-2 text-sm text-neutral-400">
          Every numeric claim is re-executed and compared within tolerance. Attacks that a
          naive pipeline would publish (wrong values, fabricated query ids, prompt
          injection) are rejected; the agent retries within budget, then abstains.
        </p>
      </Panel>
    </div>
  );
}

export function About({ data }: { data: DashboardData }) {
  const manifest = data[5];
  const facts: [string, string][] = [
    ["source", manifest.source],
    ["modeled hours", fmtInt(manifest.rows)],
    ["window", `${manifest.window_start} … ${manifest.window_end}`],
    ["calibration end", manifest.calibration_end.slice(0, 10)],
    ["generated", manifest.generated_at.replace("T", " ").slice(0, 19)],
  ];
  return (
    <div className="flex flex-col gap-3">
      <Panel title="Methodology in 60 seconds">
        <ul className="list-disc space-y-2 pl-5 text-sm text-neutral-300">
          <li>Bitemporal UTC model: every fact carries delivery time and knowability time; all joins are point-in-time.</li>
          <li>Signal: forecast surprise = weather-implied residual load (day-2 vintages, strictly pre-gate) minus official day-ahead residual forecast.</li>
          <li>Backtest: walk-forward with a 7-day embargo, 1.50 €/MWh round-trip cost hurdle, cash-settled hourly positions.</li>
          <li>Data window: {manifest.window_start}…{manifest.window_end}, {manifest.rows} modeled hours, calibration ends {manifest.calibration_end.slice(0, 10)}.</li>
          <li>Provenance: {manifest.source}. Numbers on this page are generated by the pipeline, never hand-edited.</li>
        </ul>
      </Panel>
      <Panel title="Desk provenance">
        <dl className="grid grid-cols-2 gap-3 md:grid-cols-5">
          {facts.map(([k, v]) => (
            <div key={k}>
              <dt className="text-[10px] font-semibold uppercase tracking-widest text-neutral-500">{k}</dt>
              <dd className="font-mono text-sm text-neutral-200">{v}</dd>
            </div>
          ))}
        </dl>
      </Panel>
      <Panel title="Bronze coverage (partitions per table)">
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-neutral-800 text-left text-[11px] uppercase tracking-wider text-neutral-500">
                {["table", "partitions", "first", "last"].map((h) => (
                  <th key={h} className="px-2 py-1 font-semibold">
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="font-mono tabular-nums">
              {Object.entries(manifest.coverage ?? {}).map(([table, cov]) => (
                <tr key={table} className="border-b border-neutral-800/60 last:border-0">
                  <td className="px-2 py-1 text-neutral-200">{table}</td>
                  <td className="px-2 py-1 text-neutral-400">{fmtInt(cov.partitions)}</td>
                  <td className="px-2 py-1 text-neutral-400">{cov.first ?? "—"}</td>
                  <td className="px-2 py-1 text-neutral-400">{cov.last ?? "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>
    </div>
  );
}
