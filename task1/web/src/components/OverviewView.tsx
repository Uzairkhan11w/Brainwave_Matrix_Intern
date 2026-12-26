import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { COLORS, fmtCompact, fmtNum } from "../lib/salesEngine";
import type { AnalyticsBundle } from "../lib/types";

interface Props {
  bundle: AnalyticsBundle;
  onSelectStore: (outletId: string) => void;
}

export function OverviewView({ bundle, onSelectStore }: Props) {
  const { kpis, outlets, formats, categories, price_bands, mrp_bins } = bundle.analytics;
  const maxCatSales = Math.max(...categories.map((c) => c.total_sales), 1);

  return (
    <div className="stack fade">
      <div className="page-head">
        <div>
          <h1>Retail Sales Overview</h1>
          <p>
            Revenue, shelf placement, and pricing patterns across {fmtNum(kpis.rows)} sales records
            and {kpis.unique_outlets} retail outlets.
          </p>
        </div>
        <span className="mono muted" style={{ fontSize: "0.78rem" }}>
          {fmtNum(kpis.unique_skus)} SKUs · {fmtNum(bundle.data.combined_rows)} total catalog rows
        </span>
      </div>

      <section className="kpi-strip" aria-label="Headline metrics">
        <div className="kpi">
          <div className="kpi-label">Total Sales</div>
          <div className="kpi-val pine">{fmtCompact(kpis.total_sales)}</div>
          <div className="kpi-sub">Across {kpis.unique_outlets} outlets</div>
        </div>
        <div className="kpi">
          <div className="kpi-label">Average / SKU</div>
          <div className="kpi-val">{fmtNum(kpis.mean_sales)}</div>
          <div className="kpi-sub">Median {fmtNum(kpis.median_sales)}</div>
        </div>
        <div className="kpi">
          <div className="kpi-label">Average MRP</div>
          <div className="kpi-val">{kpis.mean_mrp.toFixed(1)}</div>
          <div className="kpi-sub">
            Range {kpis.mrp_min.toFixed(0)}–{kpis.mrp_max.toFixed(0)}
          </div>
        </div>
        <div className="kpi">
          <div className="kpi-label">Best Forecast R²</div>
          <div className="kpi-val pine">{bundle.modeling.benchmarks[0].r2.toFixed(3)}</div>
          <div className="kpi-sub">
            RMSE {fmtNum(bundle.modeling.benchmarks[0].rmse)} · 5-fold CV
          </div>
        </div>
      </section>

      <section className="format-grid" aria-label="Sales by store format">
        {formats.map((f) => (
          <div
            key={f.outlet_type}
            className={`format-item ${f.outlet_type === "Grocery Store" ? "grocery" : ""}`}
          >
            <div className="format-name">{f.outlet_type}</div>
            <div className="format-num">{fmtNum(f.mean_sales)} avg</div>
            <div className="format-meta">
              {f.store_count} {f.store_count === 1 ? "store" : "stores"} ·{" "}
              {f.sales_share_pct.toFixed(1)}% of sales
            </div>
          </div>
        ))}
      </section>

      <div className="grid-main-side">
        <div className="panel">
          <div className="panel-head">
            <div>
              <h2>Total Sales by Store</h2>
              <p>Select any bar to inspect that store in detail.</p>
            </div>
            <div className="legend-inline">
              <span className="legend-swatch">
                <i style={{ background: COLORS.pine }} /> Supermarket
              </span>
              <span className="legend-swatch">
                <i style={{ background: COLORS.clay }} /> Grocery
              </span>
            </div>
          </div>
          <div style={{ width: "100%", height: 295 }}>
            <ResponsiveContainer>
              <BarChart
                data={outlets}
                layout="vertical"
                margin={{ top: 0, right: 20, left: 6, bottom: 0 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="var(--line)" horizontal={false} />
                <XAxis
                  type="number"
                  tick={{ fill: "var(--ink-3)", fontSize: 11 }}
                  tickFormatter={(v) => fmtCompact(Number(v))}
                />
                <YAxis
                  type="category"
                  dataKey="outlet_id"
                  width={56}
                  tick={{ fill: "var(--ink-2)", fontSize: 11, fontFamily: "var(--font-mono)" }}
                />
                <Tooltip
                  formatter={(value) => [fmtNum(Number(value)), "Total sales"]}
                  labelFormatter={(label) => {
                    const row = outlets.find((o) => o.outlet_id === label);
                    return row ? `${label} · ${row.outlet_type}` : String(label);
                  }}
                />
                <Bar
                  dataKey="total_sales"
                  radius={[0, 3, 3, 0]}
                  barSize={18}
                  cursor="pointer"
                  onClick={(entry) => {
                    const oid = (entry?.payload as { outlet_id?: string } | undefined)?.outlet_id;
                    if (oid) onSelectStore(oid);
                  }}
                >
                  {outlets.map((o) => (
                    <Cell
                      key={o.outlet_id}
                      fill={o.outlet_type === "Grocery Store" ? COLORS.clay : COLORS.pine}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="panel">
          <div className="panel-head">
            <div>
              <h2>Sales by MRP Price Tier</h2>
              <p>Distribution across four distinct pricing bands.</p>
            </div>
          </div>
          <div style={{ width: "100%", height: 215 }}>
            <ResponsiveContainer>
              <BarChart data={mrp_bins} margin={{ top: 4, right: 8, left: -16, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--line)" vertical={false} />
                <XAxis
                  dataKey="start"
                  tick={{ fill: "var(--ink-3)", fontSize: 10.5 }}
                  interval={6}
                />
                <YAxis
                  tick={{ fill: "var(--ink-3)", fontSize: 10.5 }}
                  tickFormatter={(v) => fmtCompact(Number(v))}
                />
                <Tooltip
                  formatter={(v) => [fmtCompact(Number(v)), "Sales"]}
                  labelFormatter={(l) => `MRP ${l}–${Number(l) + 5}`}
                />
                <Bar dataKey="total_sales" radius={[2, 2, 0, 0]}>
                  {mrp_bins.map((b, i) => (
                    <Cell key={i} fill={COLORS.band[b.band]} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="table-wrap" style={{ marginTop: "0.75rem" }}>
            <table className="clean-table">
              <thead>
                <tr>
                  <th>Tier</th>
                  <th className="num">MRP</th>
                  <th className="num">Avg Sales</th>
                  <th className="num">Share</th>
                </tr>
              </thead>
              <tbody>
                {price_bands.map((b) => (
                  <tr key={b.band}>
                    <td style={{ fontWeight: 500 }}>{b.band}</td>
                    <td className="num mono muted">
                      {b.min_mrp.toFixed(0)}–{b.max_mrp.toFixed(0)}
                    </td>
                    <td className="num mono">{fmtNum(b.mean_sales)}</td>
                    <td className="num mono">{b.sales_share_pct.toFixed(1)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      <div className="panel">
        <div className="panel-head">
          <div>
            <h2>Category Revenue Leaderboard</h2>
            <p>All 16 product categories ranked by cumulative outlet sales.</p>
          </div>
        </div>
        <div className="table-wrap">
          <table className="clean-table">
            <thead>
              <tr>
                <th>Category</th>
                <th>Group</th>
                <th className="num">SKUs</th>
                <th className="num">Avg MRP</th>
                <th className="num">Avg Sales</th>
                <th className="num">Total Sales</th>
                <th className="num">Share</th>
              </tr>
            </thead>
            <tbody>
              {categories.map((c) => (
                <tr key={c.product_type}>
                  <td style={{ fontWeight: 500 }}>{c.product_type}</td>
                  <td className="muted">{c.item_category}</td>
                  <td className="num mono">{c.unique_skus}</td>
                  <td className="num mono">{c.mean_mrp.toFixed(1)}</td>
                  <td className="num mono">{fmtNum(c.mean_sales)}</td>
                  <td className="num mono">{fmtNum(c.total_sales)}</td>
                  <td className="num">
                    <div className="share-bar-cell">
                      <span className="mini-track">
                        <span
                          className="mini-fill"
                          style={{ width: `${(c.total_sales / maxCatSales) * 100}%` }}
                        />
                      </span>
                      <span className="mono" style={{ minWidth: 38 }}>
                        {c.sales_share_pct.toFixed(1)}%
                      </span>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
