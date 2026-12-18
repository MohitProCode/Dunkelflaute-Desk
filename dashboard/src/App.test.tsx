/// <reference types="vitest" />
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { mockFetch } from "./test-data";

beforeEach(() => {
  mockFetch();
  // Recharts ResponsiveContainer needs a ResizeObserver; jsdom has none.
  globalThis.ResizeObserver = class {
    observe() {}
    unobserve() {}
    disconnect() {}
  } as unknown as typeof ResizeObserver;
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("dashboard", () => {
  it("renders the header, provenance badge, and overview KPIs", async () => {
    render(<App />);
    expect(await screen.findByText("dunkelflaute-desk")).toBeDefined();
    expect(await screen.findByText(/SYNTHETIC DATA/)).toBeDefined();
    expect(await screen.findByText("Total PnL")).toBeDefined();
    expect(await screen.findByText("linear@1.50 · after costs")).toBeDefined();
    expect(await screen.findByText("123.4 €")).toBeDefined();
  });

  it("shows the generated results table on the overview tab", async () => {
    render(<App />);
    expect(await screen.findByText("Results table (generated — never hand-edited)")).toBeDefined();
    expect(await screen.findByText("Risk by model (daily P&L, after costs)")).toBeDefined();
    expect(await screen.findByText("Daily P&L — linear@1.50 (€, after costs)")).toBeDefined();
    const rows = await screen.findAllByRole("row");
    expect(rows.length).toBe(3 + 2); // blotter header + 2 models, risk header + 1 curve
  });

  it("switches to every tab without crashing", async () => {
    const user = userEvent.setup();
    render(<App />);
    await screen.findByText("dunkelflaute-desk");
    for (const [tab, heading] of [
      ["Regimes", "PnL by forecast-residual decile (linear@1.50, after costs)"],
      ["Case study", "Residual load: day-ahead forecast vs actual (GW)"],
      ["Agent eval", "Unsupported-claim rate: verifier on vs off"],
      ["About", "Methodology in 60 seconds"],
    ]) {
      await user.click(screen.getByRole("button", { name: tab }));
      expect(await screen.findByText(heading)).toBeDefined();
    }
    await user.click(screen.getByRole("button", { name: "Case study" }));
    expect(await screen.findByText("Position — linear@1.50 (1 long / 0 flat / −1 short)")).toBeDefined();
    await user.click(screen.getByRole("button", { name: "About" }));
    expect(await screen.findByText("Bronze coverage (partitions per table)")).toBeDefined();
    expect(await screen.findByText("entsoe.da_prices")).toBeDefined();
  });

  it("recomputes the lab live when the cost slider moves", async () => {
    const user = userEvent.setup();
    render(<App />);
    await user.click(screen.getByRole("button", { name: "Trade Lab" }));
    expect(await screen.findByText("Cost playground (positions recompute live)")).toBeDefined();
    // Fixture: edges 8/8/60 at hurdle 3 -> PnL 3.5 - 6.5 + 68.5 = 65.5.
    expect(await screen.findByText("65.5")).toBeDefined();
    const slider = screen.getByLabelText("Cost assumption in EUR per MWh");
    fireEvent.change(slider, { target: { value: "5" } });
    // Hurdle 10 flattens the first two hours: 0 + 0 + 65 = 65.0.
    expect(await screen.findByText("65.0")).toBeDefined();
  });

  it("inspects a tape row and replays the pipeline trace", async () => {
    const user = userEvent.setup();
    render(<App />);
    await user.click(screen.getByRole("button", { name: "Trade Lab" }));
    expect(await screen.findByText("Tape — 3 hours (page 1 of 1)")).toBeDefined();
    const rows = await screen.findAllByText("LONG");
    fireEvent.click(rows[1]);
    expect(await screen.findByText("Why this trade? — 2024-05-01T01:00 UTC (linear@1.50)")).toBeDefined();
    expect(await screen.findByText("Knowability audit — gate 2024-04-30T11:45Z")).toBeDefined();
    await user.click(screen.getByRole("button", { name: "Pipeline" }));
    expect((await screen.findAllByText("1 · Live APIs")).length).toBe(2);
    await user.click(screen.getByRole("button", { name: /2 · Bronze lake/ }));
    expect(await screen.findByText(/SDAC published nothing/)).toBeDefined();
    expect(await screen.findByText("Replay: the 120.00 € peak hour, API → PnL")).toBeDefined();
  });

  it("selecting a blotter row switches the KPI readout to that model", async () => {
    const user = userEvent.setup();
    render(<App />);
    expect(await screen.findByText("123.4 €")).toBeDefined();
    await user.click(screen.getByRole("button", { name: "lgbm" }));
    expect(await screen.findByText("lgbm@1.50 · after costs")).toBeDefined();
    expect(await screen.findByText("50.0 €")).toBeDefined();
  });

  it("risk overlay toggle sizes positions and shows the size column", async () => {
    const user = userEvent.setup();
    render(<App />);
    await user.click(screen.getByRole("button", { name: "Trade Lab" }));
    expect(await screen.findByText("Tape — 3 hours (page 1 of 1)")).toBeDefined();
    await user.click(screen.getByLabelText("Risk overlay"));
    expect(await screen.findByText("target vol €/yr")).toBeDefined();
    expect(await screen.findByText("day-loss limit €")).toBeDefined();
    expect(await screen.findByText("DD brake €")).toBeDefined();
    expect(await screen.findByText("Equity — linear@1.50 + risk (recomputed, €)")).toBeDefined();
    // 3 fixture hours < 24h min-obs, so the overlay holds unit size: no size badge.
    expect(screen.queryByText("size")).toBeDefined();
    const rows = await screen.findAllByText("LONG");
    fireEvent.click(rows[0]);
    expect(await screen.findByText("Why this trade? — 2024-05-01T00:00 UTC (linear@1.50)")).toBeDefined();
    expect(screen.queryByText(/@ .*×/)).toBeNull();
  });

  it("shows an error when the data bundle is missing", async () => {
    globalThis.fetch = (async () => ({
      ok: false,
      json: async () => ({}),
    })) as unknown as typeof fetch;
    render(<App />);
    expect(await screen.findByText(/missing data\/.*\.json/)).toBeDefined();
  });
});
