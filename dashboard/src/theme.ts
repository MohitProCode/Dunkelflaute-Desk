/** Dark-terminal presentation theme (no components live here). */

/** Profit green / loss red / flat neutral for blotter numerals. */
export function pnlClass(n: number | null): string {
  if (n === null || Number.isNaN(n) || n === 0) return "text-neutral-500";
  return n > 0 ? "text-emerald-400" : "text-red-400";
}

/** Dark-terminal chart theme shared by every recharts panel. */
export const CHART = {
  grid: "#262626",
  tick: "#737373",
  refLine: "#525252",
  tooltip: {
    contentStyle: {
      backgroundColor: "#171717",
      border: "1px solid #404040",
      borderRadius: 4,
      fontSize: 12,
      fontFamily: "var(--font-mono)",
      color: "#e5e5e5",
    },
    labelStyle: { color: "#a3a3a3" },
  },
  /** Equity curve colors, keyed by bare model name. */
  curve: {
    persistence: "#737373",
    last_week: "#60a5fa",
    linear: "#fbbf24",
    lgbm: "#34d399",
  } as Record<string, string>,
  curveFallback: "#e5e5e5",
  up: "#34d399",
  down: "#f87171",
} as const;
