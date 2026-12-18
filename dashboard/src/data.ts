/** Typed loaders for the static JSON exported by research/export_dashboard.py. */

export interface ModelMetrics {
  model: string;
  cost: number;
  n_traded: number;
  hit_rate: number | null;
  total_pnl: number;
  sharpe: number;
  max_drawdown: number;
  turnover: number;
  mae: number;
}

export interface MetricsFile {
  generated_at: string;
  source: string;
  models: ModelMetrics[];
  quantile: Record<string, number>;
  attribution: Record<string, Record<string, number>>;
}

export interface EquityPoint {
  t: string;
  equity: number;
}

export interface DailyPnl {
  t: string;
  pnl: number;
}

export interface RiskStats {
  var95_daily: number | null;
  best_day: number | null;
  worst_day: number | null;
  profit_factor: number | null;
  win_days: number;
  loss_days: number;
  avg_win: number | null;
  avg_loss: number | null;
  exposure_long: number | null;
  exposure_short: number | null;
}

export interface EquityCurve {
  model: string;
  points: EquityPoint[];
  daily: DailyPnl[];
  risk: RiskStats;
}

export interface EquityFile {
  generated_at: string;
  curves: EquityCurve[];
}

export interface RegimeRow {
  decile: number;
  n_hours: number;
  n_traded: number;
  pnl: number;
  hit_rate: number | null;
}

export interface RegimesFile {
  generated_at: string;
  model: string;
  rows: RegimeRow[];
}

export interface EpisodeHour {
  t: string;
  residual: number;
  residual_fc: number;
  price: number;
  spark: number;
  pos: number | null;
}

export interface EpisodeFile {
  start: string;
  end: string;
  mean_residual: number;
  peak_residual: number;
  mean_price: number;
  max_price: number;
  mean_spark: number;
  min_spark: number;
  trade_pnl: number | null;
  trade_n: number | null;
  hourly: EpisodeHour[];
}

export interface EvalFile {
  n_cases: number;
  numeric_accuracy: number;
  unsupported_with_verifier: number;
  unsupported_without_verifier: number;
  abstention_rate: number;
  mean_latency_seconds: number;
  mean_tokens: number;
}

export interface CoverageEntry {
  partitions: number;
  first: string | null;
  last: string | null;
}

export interface ManifestFile {
  generated_at: string;
  source: string;
  rows: number;
  calibration_end: string;
  window_start: string;
  window_end: string;
  coverage: Record<string, CoverageEntry>;
  warehouse: Record<string, number>;
}

export interface LabHour {
  t: string;
  gate: string;
  actual: number | null;
  anchor: number | null;
  pred: Record<string, number | null>;
  residual_fc: number | null;
  residual: number | null;
  asof: {
    lag_price_d1: string;
    lag_price_wk: string;
    lag_residual_wk: string;
  };
  feat: Record<string, number | null>;
}

export interface LabTrace {
  t: string;
  gate: string;
  partitions: Record<string, string>;
}

export interface LabFile {
  edge_multiple: number;
  models: string[];
  hours: LabHour[];
  trace: LabTrace | null;
}

async function load<T>(name: string): Promise<T> {
  const res = await fetch(`${import.meta.env.BASE_URL}data/${name}.json`);
  if (!res.ok) throw new Error(`missing data/${name}.json (run make dashboard-data)`);
  return (await res.json()) as T;
}

export const loadAll = () =>
  Promise.all([
    load<MetricsFile>("metrics"),
    load<EquityFile>("equity"),
    load<RegimesFile>("regimes"),
    load<EpisodeFile>("episode"),
    load<EvalFile>("eval"),
    load<ManifestFile>("manifest"),
    load<LabFile>("lab"),
  ]);

export type DashboardData = Awaited<ReturnType<typeof loadAll>>;

export function fmt(n: number | null, digits = 2): string {
  if (n === null || n === undefined || Number.isNaN(n)) return "—";
  return n.toFixed(digits);
}

/** Grouped-thousands money format for blotter figures, e.g. 10,729.3. */
export function fmtMoney(n: number | null, digits = 1): string {
  if (n === null || n === undefined || Number.isNaN(n)) return "—";
  return n.toLocaleString("en-US", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

/** Signed variant for ticker deltas, e.g. +10,729.3 / -807.2. */
export function fmtSigned(n: number | null, digits = 1): string {
  if (n === null || n === undefined || Number.isNaN(n)) return "—";
  const sign = n > 0 ? "+" : n < 0 ? "-" : "";
  return `${sign}${fmtMoney(Math.abs(n), digits)}`;
}

/** Grouped integer, e.g. 3,670. */
export function fmtInt(n: number | null): string {
  if (n === null || n === undefined || Number.isNaN(n)) return "—";
  return Math.round(n).toLocaleString("en-US");
}

/** Share as a percentage, e.g. 0.423 -> "42.3%". */
export function fmtPct(n: number | null, digits = 1): string {
  if (n === null || n === undefined || Number.isNaN(n)) return "—";
  return `${(n * 100).toFixed(digits)}%`;
}

/** Stable blotter key for a model row, e.g. "linear@1.5". */
export function modelKey(m: ModelMetrics): string {
  return `${m.model}@${m.cost}`;
}

/** Display key with fixed cost decimals, e.g. "linear@1.50". */
export function modelLabel(m: ModelMetrics): string {
  return `${m.model}@${m.cost.toFixed(2)}`;
}
