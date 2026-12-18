/** Minimal data-contract fixtures for component tests (shape mirrors the exporter). */

export const sampleFiles: Record<string, unknown> = {
  metrics: {
    generated_at: "2024-08-01T00:00:00+00:00",
    source: "synthetic",
    models: [
      {
        model: "linear",
        cost: 1.5,
        n_traded: 100,
        hit_rate: 0.55,
        total_pnl: 123.4,
        sharpe: 0.8,
        max_drawdown: -20.0,
        turnover: 0.5,
        mae: 3.0,
      },
      {
        model: "lgbm",
        cost: 1.5,
        n_traded: 90,
        hit_rate: 0.52,
        total_pnl: 50.0,
        sharpe: 0.4,
        max_drawdown: -30.0,
        turnover: 0.45,
        mae: 3.2,
      },
    ],
    quantile: { pinball_p50: 1.5 },
    attribution: {},
  },
  equity: {
    generated_at: "2024-08-01T00:00:00+00:00",
    curves: [
      {
        model: "linear",
        points: [
          { t: "2024-05-01", equity: 0.0 },
          { t: "2024-05-02", equity: 10.5 },
        ],
        daily: [
          { t: "2024-05-01", pnl: 0.0 },
          { t: "2024-05-02", pnl: 10.5 },
        ],
        risk: {
          var95_daily: -5.0,
          best_day: 10.5,
          worst_day: -5.0,
          profit_factor: 2.1,
          win_days: 1,
          loss_days: 1,
          avg_win: 10.5,
          avg_loss: -5.0,
          exposure_long: 0.4,
          exposure_short: 0.1,
        },
      },
    ],
  },
  regimes: {
    generated_at: "2024-08-01T00:00:00+00:00",
    model: "linear@1.50",
    rows: [
      { decile: 0, n_hours: 50, n_traded: 20, pnl: -5.0, hit_rate: 0.4 },
      { decile: 9, n_hours: 50, n_traded: 30, pnl: 40.0, hit_rate: 0.7 },
    ],
  },
  episode: {
    start: "2024-01-15T00:00:00+00:00",
    end: "2024-01-17T23:00:00+00:00",
    mean_residual: 45.0,
    peak_residual: 55.0,
    mean_price: 120.0,
    max_price: 250.0,
    mean_spark: 10.0,
    min_spark: -5.0,
    trade_pnl: 33.0,
    trade_n: 20,
    hourly: [
      { t: "2024-01-15T00:00:00+00:00", residual: 44.0, residual_fc: 43.0, price: 118.0, spark: 9.0, pos: 1 },
      { t: "2024-01-15T01:00:00+00:00", residual: 45.0, residual_fc: 44.0, price: 120.0, spark: 10.0, pos: -1 },
    ],
  },
  eval: {
    n_cases: 59,
    numeric_accuracy: 1.0,
    unsupported_with_verifier: 0.0,
    unsupported_without_verifier: 1.0,
    abstention_rate: 0.136,
    mean_latency_seconds: 0.01,
    mean_tokens: 500.0,
  },
  manifest: {
    generated_at: "2024-08-01T00:00:00+00:00",
    source: "synthetic",
    rows: 3672,
    calibration_end: "2024-03-01T00:00:00+00:00",
    window_start: "2024-03-01",
    window_end: "2024-07-31",
    coverage: {
      "entsoe.da_prices": { partitions: 212, first: "2024-01-01", last: "2024-07-31" },
      "open_meteo.weather_vintages": { partitions: 212, first: "2024-01-01", last: "2024-07-31" },
    },
    warehouse: {
      silver_entsoe_da_prices: 10176,
      silver_entsoe_generation_actual: 30528,
      gold_hourly: 5088,
    },
  },
  lab: {
    edge_multiple: 1.0,
    models: ["linear", "lgbm"],
    hours: [
      {
        t: "2024-05-01T00:00:00+00:00",
        gate: "2024-04-30T11:45:00+00:00",
        actual: 55.0,
        anchor: 50.0,
        pred: { linear: 58.0, lgbm: 57.0 },
        residual_fc: 40.0,
        residual: 41.0,
        asof: {
          lag_price_d1: "2024-04-29T11:45:00+00:00",
          lag_price_wk: "2024-04-22T11:45:00+00:00",
          lag_residual_wk: "2024-04-28T22:00:00+00:00",
        },
        feat: {
          residual_fc_gw: 40.0,
          surprise_gw: 1.5,
          lag_price_wk: 48.0,
          de_full_pct: 62.0,
          ttf_eur_mwh: 42.5,
        },
      },
      {
        t: "2024-05-01T01:00:00+00:00",
        gate: "2024-04-30T11:45:00+00:00",
        actual: 45.0,
        anchor: 50.0,
        pred: { linear: 58.0, lgbm: 44.0 },
        residual_fc: 38.0,
        residual: 37.0,
        asof: {
          lag_price_d1: "2024-04-29T11:45:00+00:00",
          lag_price_wk: "2024-04-22T11:45:00+00:00",
          lag_residual_wk: "2024-04-28T22:00:00+00:00",
        },
        feat: {
          residual_fc_gw: 38.0,
          surprise_gw: -1.0,
          lag_price_wk: 49.0,
          de_full_pct: 62.1,
          ttf_eur_mwh: 42.5,
        },
      },
      {
        t: "2024-05-01T02:00:00+00:00",
        gate: "2024-04-30T11:45:00+00:00",
        actual: 120.0,
        anchor: 50.0,
        pred: { linear: 110.0, lgbm: 115.0 },
        residual_fc: 60.0,
        residual: 62.0,
        asof: {
          lag_price_d1: "2024-04-29T11:45:00+00:00",
          lag_price_wk: "2024-04-22T11:45:00+00:00",
          lag_residual_wk: "2024-04-28T22:00:00+00:00",
        },
        feat: {
          residual_fc_gw: 60.0,
          surprise_gw: 2.0,
          lag_price_wk: 51.0,
          de_full_pct: 61.0,
          ttf_eur_mwh: 44.0,
        },
      },
    ],
    trace: {
      t: "2024-05-01T02:00:00+00:00",
      gate: "2024-04-30T11:45:00+00:00",
      partitions: {
        "entsoe.*": "2024-05-01",
        "open_meteo.weather_vintages": "2024-05-01",
        "agsi.storage": "2024-04-30",
        "prices.ttf_eua": "history=full",
      },
    },
  },
};

export function mockFetch(): void {
  globalThis.fetch = (async (url: unknown) => {
    const name = String(url).split("/").pop()?.replace(".json", "") ?? "";
    const body = sampleFiles[name];
    if (body === undefined) {
      return { ok: false, json: async () => ({}) };
    }
    return { ok: true, json: async () => body };
  }) as unknown as typeof fetch;
}
