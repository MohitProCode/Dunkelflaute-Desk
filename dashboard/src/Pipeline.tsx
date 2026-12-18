/** Pipeline: why the desk cost a data pipeline — stages plus a datum replay. */

import { useMemo, useState } from "react";
import { Kpi, Panel } from "./ui";
import { fmt, fmtInt, fmtMoney, fmtSigned } from "./data";
import { pnlClass } from "./theme";
import type { LabFile, ManifestFile } from "./data";
import { applyCost } from "./lab";

interface Stage {
  id: string;
  title: string;
  metric: string;
  what: string;
  broke: string;
  guard: string;
}

export function Pipeline({ manifest, lab }: { manifest: ManifestFile; lab: LabFile }) {
  const bronzeParts = Object.values(manifest.coverage ?? {}).reduce((s, c) => s + c.partitions, 0);
  const warehouse = manifest.warehouse ?? {};
  const silverRows = Object.entries(warehouse)
    .filter(([k]) => k.startsWith("silver_"))
    .reduce((s, [, n]) => s + n, 0);
  const goldRows = Object.entries(warehouse)
    .filter(([k]) => k.startsWith("gold_"))
    .reduce((s, [, n]) => s + n, 0);

  const stages: Stage[] = [
    {
      id: "api",
      title: "1 · Live APIs",
      metric: "4 sources",
      what: "ENTSO-E transparency (prices, load, wind/solar, generation), Open-Meteo standard + historical forecast vintages, AGSI+ gas storage, and the TTF/EUA closes CSV.",
      broke: "Live answers arrived as GL_MarketDocument (not Publication), numbers as JSON strings, weather older than 92 days rejected, and the gateway timed out (HTTP 599) mid-backfill.",
      guard: "Fixture-parity client tests, 599-aware retries, and monthly spans that halve to daily on failure.",
    },
    {
      id: "bronze",
      title: "2 · Bronze lake",
      metric: `${fmtInt(bronzeParts)} partitions`,
      what: "One immutable partition per day per table, each with a JSON sidecar (redacted request, source URL, row counts). Raw truth — never cleaned, never mixed across runs.",
      broke: "SDAC published nothing for 24 hours on 20–21 Nov 2026. Those partitions stay missing and every downstream layer says so explicitly.",
      guard: "Freshness SLA checks, per-table gap reports, and idempotent resume-safe backfills.",
    },
    {
      id: "silver",
      title: "3 · Silver typed",
      metric: `${fmtInt(silverRows)} rows`,
      what: "Typed, deduplicated, bitemporal tables: quarter-hours expanded, MW→GW, fuels from MktPSRType, production vs consumption direction, unique bkeys.",
      broke: "A75 carries 16 fuels (not 3) with in/out dual series — pumped storage both legs all window. Fuel-only bkeys collided 102k times.",
      guard: "dbt uniqueness + accepted-values tests and strict Pandera contracts with a quarantine dir (this run: 0 quarantined).",
    },
    {
      id: "gold",
      title: "4 · Gold marts",
      metric: `${fmtInt(goldRows)} rows`,
      what: "Hourly research marts: epoch-bucketed hours, per-fuel averaging, SDAC auction series, latest-known fuel joins, clean spark spreads.",
      broke: "Summing quarter-hours instead of averaging them quadrupled wind/solar — invisible on hourly synthetic data, residual mean −45 GW.",
      guard: "A gold_hourly_plausible dbt test trips when physics leave credible bands.",
    },
    {
      id: "feat",
      title: "5 · Point-in-time features",
      metric: "29 features",
      what: "Every feature for hour H joins only data knowable at the D-1 noon gate: price lags, 9-day embargoed residual lag, day-2 weather surprise, ffill'd storage/fuels.",
      broke: "The 8-day residual lag was never knowable (off by ~12h); auction calendars left weekend closes null.",
      guard: "Strict as-of joins that raise on nulls, tamper-proof leakage tests, and per-hour gate stamps shipped in lab.json.",
    },
    {
      id: "trade",
      title: "6 · Backtest → you",
      metric: `${fmtInt(lab.hours.length)} test hrs`,
      what: "Walk-forward 120d/7d/7d-embargo, positions only past a 2×-cost hurdle, cash-settled hourly — then this dashboard bundle, generated never hand-edited.",
      broke: "Flat hours computed 0 × NaN into NaN PnL, poisoning totals near gap days.",
      guard: "Flat-at-zero accounting, cost-monotonicity, attribution reconciliation, and the Trade Lab recompute you can replay.",
    },
  ];

  const [active, setActive] = useState(stages[0]);
  return (
    <div className="flex flex-col gap-4">
      <div className="grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-6">
        {stages.map((s) => (
          <button
            key={s.id}
            onClick={() => setActive(s)}
            className={`rounded border p-3 text-left ${
              s.id === active.id
                ? "border-amber-400/60 bg-amber-400/10"
                : "border-neutral-800 bg-neutral-900 hover:border-neutral-600"
            }`}
          >
            <div className="text-[11px] font-semibold uppercase tracking-widest text-neutral-400">{s.title}</div>
            <div className="mt-1 font-mono text-lg font-bold text-neutral-100">{s.metric}</div>
          </button>
        ))}
      </div>
      <Panel title={active.title}>
        <dl className="flex flex-col gap-2 text-sm">
          <div>
            <dt className="text-[10px] font-semibold uppercase tracking-widest text-neutral-500">What happens</dt>
            <dd className="text-neutral-200">{active.what}</dd>
          </div>
          <div>
            <dt className="text-[10px] font-semibold uppercase tracking-widest text-neutral-500">What live data broke</dt>
            <dd className="text-neutral-200">{active.broke}</dd>
          </div>
          <div>
            <dt className="text-[10px] font-semibold uppercase tracking-widest text-neutral-500">What guards it</dt>
            <dd className="text-neutral-200">{active.guard}</dd>
          </div>
        </dl>
      </Panel>
      <Replay lab={lab} />
    </div>
  );
}

function Replay({ lab }: { lab: LabFile }) {
  const trace = lab.trace;
  const row = trace !== null ? (lab.hours.find((h) => h.t === trace.t) ?? null) : null;
  const trade = useMemo(() => {
    if (row === null) return null;
    const model = lab.models.includes("linear") ? "linear" : lab.models[0];
    if (model === undefined) return null;
    const { trades } = applyCost([row], model, 1.5, lab.edge_multiple);
    return { model, ...trades[0] };
  }, [lab, row]);

  if (trace === null || row === null || trade === null) {
    return (
      <Panel title="Replay: one datum, API → PnL">
        <p className="text-sm text-neutral-400">No trace data in this bundle.</p>
      </Panel>
    );
  }
  const steps: [string, string][] = [
    ["Auction gate", `${trace.gate.slice(0, 16)}Z — the decision point. Everything below was knowable then.`],
    [
      "APIs → bronze",
      `ENTSO-E delivery ${trace.partitions["entsoe.*"]}, weather valid ${trace.partitions["open_meteo.weather_vintages"]}, gas day ${trace.partitions["agsi.storage"]}, prices ${trace.partitions["prices.ttf_eua"]}.`,
    ],
    [
      "Silver → gold",
      `Quarter-hours averaged into ${trace.t.slice(0, 13)}:00Z: price ${fmt(row.actual)} €, residual ${fmt(row.residual)} GW (fc ${fmt(row.residual_fc)} GW).`,
    ],
    [
      "Features",
      `Anchor ${fmt(row.anchor)} €, surprise ${fmt(row.feat["surprise_gw"])} GW, storage ${fmt(row.feat["de_full_pct"])}%, TTF ${fmt(row.feat["ttf_eur_mwh"])} €.`,
    ],
    [
      `Trade (${trade.model}@1.50)`,
      `Pred ${fmt(trade.pred)} € vs anchor ${fmt(trade.anchor)} € → ${trade.pos === 1 ? "LONG" : trade.pos === -1 ? "SHORT" : "FLAT"}, PnL ${fmtSigned(trade.pnl)} €.`,
    ],
  ];
  return (
    <Panel title={`Replay: the ${fmt(row.actual)} € peak hour, API → PnL`}>
      <ol className="flex flex-col gap-2">
        {steps.map(([title, body], i) => (
          <li key={title} className="flex gap-3">
            <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-amber-400/15 font-mono text-xs font-bold text-amber-300">
              {i + 1}
            </span>
            <div>
              <div className="text-[11px] font-semibold uppercase tracking-widest text-neutral-400">{title}</div>
              <div className="font-mono text-sm text-neutral-200">{body}</div>
            </div>
          </li>
        ))}
      </ol>
      <div className="mt-3 grid grid-cols-2 gap-3 md:grid-cols-4">
        <Kpi label="price €" value={fmtMoney(row.actual)} size="text-xl" />
        <Kpi label="residual GW" value={fmt(row.residual)} size="text-xl" />
        <Kpi label="edge €" value={fmtSigned(trade.edge)} tone={pnlClass(trade.edge)} size="text-xl" />
        <Kpi label="PnL €" value={fmtSigned(trade.pnl)} tone={pnlClass(trade.pnl)} size="text-xl" />
      </div>
    </Panel>
  );
}
