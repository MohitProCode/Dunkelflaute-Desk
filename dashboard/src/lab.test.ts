/** Unit tests for the Trade Lab math (must mirror models.backtest). */

import { describe, expect, it } from "vitest";
import { applyCost, applyRisk, auditStatus, filterTrades, paginate, summarize, toDaily } from "./lab";
import type { LabTrade } from "./lab";
import type { LabHour } from "./data";

function hour(over: Partial<LabHour> & { t: string }): LabHour {
  return {
    gate: "2024-01-01T11:45:00+00:00",
    actual: 55,
    anchor: 50,
    pred: { linear: 58 },
    residual_fc: 40,
    residual: 41,
    asof: { lag_price_d1: "2024-01-01T11:45:00+00:00", lag_price_wk: "2024-01-01T11:45:00+00:00", lag_residual_wk: "2024-01-01T11:45:00+00:00" },
    feat: {},
    ...over,
  };
}

describe("applyCost", () => {
  it("ports the hurdle/cost mechanics exactly", () => {
    // edge = 58-50 = 8 clears hurdle 2*1.5*1 = 3 -> long;
    // pnl = 1*(55-50) - 1.5 = 3.5.
    const hours = [hour({ t: "2024-01-02T00:00:00+00:00" })];
    const { trades, kpis } = applyCost(hours, "linear", 1.5, 1.0);
    expect(trades[0].pos).toBe(1);
    expect(trades[0].pnl).toBeCloseTo(3.5, 10);
    expect(kpis.total_pnl).toBeCloseTo(3.5, 10);
    expect(kpis.n_traded).toBe(1);
    // At cost 5 the hurdle is 10: edge 8 stays flat at exactly 0.
    const flat = applyCost(hours, "linear", 5, 1.0);
    expect(flat.trades[0].pos).toBe(0);
    expect(flat.trades[0].pnl).toBe(0);
    expect(flat.kpis.total_pnl).toBe(0);
  });

  it("keeps flat hours at zero with null inputs", () => {
    const hours = [
      hour({ t: "2024-01-02T00:00:00+00:00", pred: { linear: null } }),
      hour({ t: "2024-01-02T01:00:00+00:00", anchor: null }),
    ];
    const { trades, kpis } = applyCost(hours, "linear", 1.5, 1.0);
    expect(trades.map((t) => t.pos)).toEqual([0, 0]);
    expect(trades.map((t) => t.pnl)).toEqual([0, 0]);
    expect(kpis.total_pnl).toBe(0);
    expect(kpis.hit_rate).toBeNull();
  });

  it("picks the requested model column", () => {
    const hours = [hour({ t: "2024-01-02T00:00:00+00:00", pred: { linear: 58, lgbm: 40 } })];
    expect(applyCost(hours, "linear", 1.5, 1.0).trades[0].pos).toBe(1);
    expect(applyCost(hours, "lgbm", 1.5, 1.0).trades[0].pos).toBe(-1);
  });
});

describe("summarize", () => {
  it("computes drawdown, sharpe, mae", () => {
    const hours = [
      hour({ t: "2024-01-02T00:00:00+00:00" }),
      hour({ t: "2024-01-02T01:00:00+00:00", actual: 45 }),
    ];
    const { kpis } = applyCost(hours, "linear", 1.5, 1.0);
    // Hour two: long into 45 -> pnl = -5 - 1.5 = -6.5. Peak 3.5, trough -3.
    expect(kpis.total_pnl).toBeCloseTo(-3.0, 10);
    expect(kpis.max_drawdown).toBeCloseTo(-6.5, 10);
    expect(kpis.hit_rate).toBeCloseTo(0.5, 10);
    expect(kpis.mae).toBeCloseTo((3 + 13) / 2, 10);
    expect(kpis.sharpe).toBeLessThan(0);
  });
});

describe("filter + paginate + daily", () => {
  it("filters by side, outcome, and date range", () => {
    const hours = [
      hour({ t: "2024-01-02T00:00:00+00:00" }),
      hour({ t: "2024-01-03T00:00:00+00:00", actual: 45 }),
    ];
    const { trades } = applyCost(hours, "linear", 1.5, 1.0);
    expect(filterTrades(trades, { side: "long", outcome: "all", from: "", to: "" })).toHaveLength(2);
    expect(filterTrades(trades, { side: "all", outcome: "win", from: "", to: "" })).toHaveLength(1);
    expect(filterTrades(trades, { side: "all", outcome: "all", from: "2024-01-03", to: "" })).toHaveLength(1);
    expect(filterTrades(trades, { side: "short", outcome: "all", from: "", to: "" })).toHaveLength(0);
  });

  it("paginates and rolls daily equity", () => {
    const hours = [
      hour({ t: "2024-01-02T00:00:00+00:00" }),
      hour({ t: "2024-01-02T01:00:00+00:00", actual: 45 }),
      hour({ t: "2024-01-03T00:00:00+00:00" }),
    ];
    const { trades } = applyCost(hours, "linear", 1.5, 1.0);
    const page = paginate(trades, 1, 2);
    expect(page.total).toBe(3);
    expect(page.totalPages).toBe(2);
    expect(page.rows).toHaveLength(1);
    const daily = toDaily(trades);
    expect(daily).toHaveLength(2);
    expect(daily[0].pnl).toBeCloseTo(-3.0, 10);
    expect(daily[1].equity).toBeCloseTo(0.5, 10);
  });

  it("summarize handles the empty tape", () => {
    const kpis = summarize([]);
    expect(kpis.total_pnl).toBe(0);
    expect(kpis.hit_rate).toBeNull();
    expect(kpis.sharpe).toBe(0);
    expect(kpis.max_drawdown).toBe(0);
  });

  it("audits stamps against the gate without false leaks", () => {
    expect(auditStatus("2024-01-04T11:45:00+00:00", "2024-01-05T11:45:00+00:00")).toBe("known");
    expect(auditStatus("2024-01-05T11:45:00+00:00", "2024-01-05T11:45:00+00:00")).toBe("known");
    expect(auditStatus("2024-01-05T12:00:00+00:00", "2024-01-05T11:45:00+00:00")).toBe("pending");
  });
});

function tape(pnls: number[], startDay = "2024-01-06"): LabTrade[] {
  return pnls.map((pnl, i) => {
    const hour = i.toString().padStart(2, "0");
    return {
      t: `${startDay}T${hour}:00:00+00:00`,
      gate: "2024-01-05T11:45:00+00:00",
      pred: 50,
      actual: 55,
      anchor: 50,
      edge: 0,
      pos: pnl >= 0 ? 1 : -1,
      pnl,
      residual_fc: 40,
      residual: 41,
    };
  });
}

describe("applyRisk", () => {
  const VOL = { targetVolAnnual: 1000, lookbackHours: 4, minHours: 2, maxLeverage: 2, dayLossLimit: null, maxDrawdown: null };

  it("sizes from strictly-past trailing vol (mirrors models.risk)", () => {
    const sized = applyRisk(tape([10, -4, 6, -2, 8, -6]), VOL);
    expect(sized[0].size).toBe(1);
    expect(sized[1].size).toBe(1);
    // Hour 2 sees [10, -4]: std(ddof=1) = sqrt(98).
    expect(sized[2].size).toBeCloseTo(1000 / (Math.sqrt(98) * Math.sqrt(8760)), 10);
    expect(sized.every((t) => t.size <= 2 && t.size >= 0)).toBe(true);
  });

  it("uses max leverage on zero vol and caps rich targets", () => {
    const flat = applyRisk(tape([5, 5, 5]), VOL);
    expect(flat.map((t) => t.size)).toEqual([1, 1, 2]);
    const rich = applyRisk(tape([10, -4, 6]), { ...VOL, targetVolAnnual: 1e9, maxLeverage: 1.5 });
    expect(rich[2].size).toBe(1.5);
  });

  it("halts the rest of a breached day only", () => {
    const day1 = [3, -9, 4, ...Array(21).fill(2)];
    const hours = [...day1.map((_, i) => `2024-01-06T${i.toString().padStart(2, "0")}:00:00+00:00`), "2024-01-07T00:00:00+00:00", "2024-01-07T01:00:00+00:00"];
    const trades = [...day1, 7, -1].map((pnl, i) => ({ ...tape([pnl])[0], t: hours[i] }));
    const sized = applyRisk(trades, { ...VOL, targetVolAnnual: null, dayLossLimit: 5 });
    expect(sized.slice(0, 2).map((t) => t.size)).toEqual([1, 1]);
    expect(sized.slice(2, 24).every((t) => t.size === 0)).toBe(true);
    expect(sized.slice(24).map((t) => t.size)).toEqual([1, 1]);
  });

  it("gates terminally on max drawdown", () => {
    const sized = applyRisk(tape([5, 5, -8, -8, 5]), { ...VOL, targetVolAnnual: null, maxDrawdown: 10 });
    expect(sized.map((t) => t.size)).toEqual([1, 1, 1, 1, 0]);
    expect(sized.map((t) => t.pnl)).toEqual([5, 5, -8, -8, 0]);
  });
});
