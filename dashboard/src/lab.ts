/** Trade Lab math: client-side port of models.backtest._to_trades + _metrics.

Stay bit-for-bit with the Python: hurdle = 2 * cost * edge_multiple, trade
only when both edge and anchor are known and |edge| clears the hurdle, flat
hours earn exactly 0. The exporter passes actual/anchor/pred through at full
precision so slider recomputes match the grid artifacts. One deliberate
deviation: a null actual forces flat instead of NaN PnL (impossible in lab
data — the dataset drops null targets — but NaN must never poison a client
total).
 */

import type { LabHour } from "./data";

export interface LabTrade {
  t: string;
  gate: string;
  pred: number | null;
  actual: number | null;
  anchor: number | null;
  edge: number | null;
  pos: number;
  pnl: number;
  residual_fc: number | null;
  residual: number | null;
}

export interface LabKpis {
  n_hours: number;
  n_traded: number;
  turnover: number;
  total_pnl: number;
  hit_rate: number | null;
  sharpe: number;
  max_drawdown: number;
  mae: number | null;
}

export function applyCost(
  hours: LabHour[],
  model: string,
  cost: number,
  edgeMultiple: number
): { trades: LabTrade[]; kpis: LabKpis } {
  const hurdle = 2.0 * cost * edgeMultiple;
  const trades: LabTrade[] = hours.map((h) => {
    const pred = h.pred[model] ?? null;
    const edge = pred !== null && h.anchor !== null ? pred - h.anchor : null;
    const tradable = edge !== null && h.anchor !== null && Math.abs(edge) > hurdle;
    const pos = tradable ? Math.sign(edge) : 0;
    const pnl =
      tradable && h.actual !== null ? pos * (h.actual - (h.anchor as number)) - Math.abs(pos) * cost : 0;
    return {
      t: h.t,
      gate: h.gate,
      pred,
      actual: h.actual,
      anchor: h.anchor,
      edge,
      pos,
      pnl,
      residual_fc: h.residual_fc,
      residual: h.residual,
    };
  });
  return { trades, kpis: summarize(trades) };
}

export function summarize(trades: LabTrade[]): LabKpis {
  const n = trades.length;
  const taken = trades.filter((t) => t.pos !== 0);
  const total = trades.reduce((s, t) => s + t.pnl, 0);
  let peak = 0;
  let running = 0;
  let maxDd = 0;
  for (const t of trades) {
    running += t.pnl;
    if (running > peak) peak = running;
    const dd = running - peak;
    if (dd < maxDd) maxDd = dd;
  }
  // Mirror trade_metrics: Sharpe over traded hours only; turnover is mean
  // |position| (identical to the traded share at unit size).
  const takenPnl = taken.map((t) => t.pnl);
  const tMean = takenPnl.length > 0 ? total / takenPnl.length : 0;
  const tVar =
    takenPnl.length > 1
      ? takenPnl.reduce((s, p) => s + (p - tMean) ** 2, 0) / (takenPnl.length - 1)
      : 0;
  const tStd = Math.sqrt(tVar);
  const sharpe = takenPnl.length > 1 && tStd > 0 ? (tMean / tStd) * Math.sqrt(8760) : 0;
  const absErrs = trades
    .map((t) => (t.pred !== null && t.actual !== null ? Math.abs(t.pred - t.actual) : null))
    .filter((v): v is number => v !== null);
  return {
    n_hours: n,
    n_traded: taken.length,
    turnover: n > 0 ? trades.reduce((s, t) => s + Math.abs(t.pos), 0) / n : 0,
    total_pnl: total,
    hit_rate: taken.length > 0 ? taken.filter((t) => t.pnl > 0).length / taken.length : null,
    sharpe,
    max_drawdown: maxDd,
    mae: absErrs.length > 0 ? absErrs.reduce((s, v) => s + v, 0) / absErrs.length : null,
  };
}

export function auditStatus(asof: string, gate: string): "known" | "pending" {
  // ISO stamps share one offset, so lexicographic order is chronological.
  // "pending" is not a leak: across the 25-hour autumn day the 9-day lag
  // spans only 8 Berlin midnights, the embargo hasn't cleared, and the join
  // correctly yields NaN (18 such hours in the live window).
  return asof <= gate ? "known" : "pending";
}

export interface RiskConfig {
  targetVolAnnual: number | null;
  lookbackHours: number;
  minHours: number;
  maxLeverage: number;
  dayLossLimit: number | null;
  maxDrawdown: number | null;
}

export const DEFAULT_RISK: RiskConfig = {
  targetVolAnnual: 3000,
  lookbackHours: 720,
  minHours: 24,
  maxLeverage: 2,
  dayLossLimit: 1500,
  maxDrawdown: 3000,
};

export interface SizedTrade extends LabTrade {
  size: number;
}

/** Port of models.risk.apply_overlay: identical order of operations. */
export function applyRisk(trades: LabTrade[], cfg: RiskConfig): SizedTrade[] {
  const sized: SizedTrade[] = [];
  let equity = 0;
  let peak = 0;
  let dayPnl = 0;
  let day = "";
  for (let i = 0; i < trades.length; i++) {
    const t = trades[i];
    const key = t.t.slice(0, 10);
    if (key !== day) {
      day = key;
      dayPnl = 0;
    }
    const halted = cfg.maxDrawdown !== null && peak - equity >= cfg.maxDrawdown;
    const dayHalted = cfg.dayLossLimit !== null && dayPnl <= -cfg.dayLossLimit;
    const size = halted || dayHalted ? 0 : volMultiplier(trades, i, cfg);
    const pnl = size * t.pnl;
    equity += pnl;
    dayPnl += pnl;
    if (equity > peak) peak = equity;
    sized.push({ ...t, pos: t.pos * size, pnl, size });
  }
  return sized;
}

function volMultiplier(trades: LabTrade[], i: number, cfg: RiskConfig): number {
  if (cfg.targetVolAnnual === null) return 1;
  const window = trades.slice(Math.max(0, i - cfg.lookbackHours), i).map((t) => t.pnl);
  if (window.length < cfg.minHours) return 1;
  const mean = window.reduce((s, p) => s + p, 0) / window.length;
  const variance = window.reduce((s, p) => s + (p - mean) ** 2, 0) / (window.length - 1);
  const std = Math.sqrt(variance);
  if (std <= 0) return cfg.maxLeverage;
  return Math.min(cfg.maxLeverage, cfg.targetVolAnnual / (std * Math.sqrt(8760)));
}

export interface TapeFilter {
  side: "all" | "long" | "short" | "flat";
  outcome: "all" | "win" | "loss";
  from: string;
  to: string;
}

export const EMPTY_FILTER: TapeFilter = { side: "all", outcome: "all", from: "", to: "" };

export function filterTrades<T extends LabTrade>(trades: T[], filter: TapeFilter): T[] {
  return trades.filter((t) => {
    const day = t.t.slice(0, 10);
    if (filter.from !== "" && day < filter.from) return false;
    if (filter.to !== "" && day > filter.to) return false;
    if (filter.side === "long" && !(t.pos > 0)) return false;
    if (filter.side === "short" && !(t.pos < 0)) return false;
    if (filter.side === "flat" && t.pos !== 0) return false;
    if (filter.outcome === "win" && !(t.pnl > 0)) return false;
    if (filter.outcome === "loss" && !(t.pnl < 0)) return false;
    return true;
  });
}

export function paginate<T>(rows: T[], page: number, perPage: number): { rows: T[]; totalPages: number; total: number } {
  const total = rows.length;
  const totalPages = Math.max(1, Math.ceil(total / perPage));
  const safe = Math.min(Math.max(0, page), totalPages - 1);
  return { rows: rows.slice(safe * perPage, (safe + 1) * perPage), totalPages, total };
}

export interface DailyBar {
  t: string;
  pnl: number;
  equity: number;
}

export function toDaily(trades: LabTrade[]): DailyBar[] {
  const byDay = new Map<string, number>();
  for (const t of trades) {
    const day = t.t.slice(0, 10);
    byDay.set(day, (byDay.get(day) ?? 0) + t.pnl);
  }
  const days = [...byDay.entries()].sort(([a], [b]) => (a < b ? -1 : 1));
  let equity = 0;
  return days.map(([t, pnl]) => {
    equity += pnl;
    return { t, pnl, equity };
  });
}
