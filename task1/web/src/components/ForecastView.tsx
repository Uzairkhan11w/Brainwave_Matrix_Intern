import { useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts";
import { COLORS, fmtCompact, fmtNum, predictSales } from "../lib/salesEngine";
import type { AnalyticsBundle } from "../lib/types";

interface Props {
  bundle: AnalyticsBundle;
}

export function ForecastView({ bundle }: Props) {
  const { model, modeling, analytics } = bundle;
  const outlets = model.outlet_levels;
  const types = model.type_levels;

  const [outletId, setOutletId] = useState("OUT027");
  const [productType, setProductType] = useState("Fruits and Vegetables");
  const [fatContent, setFatContent] = useState("Low Fat");
  const [mrp, setMrp] = useState(145);
  const [weight, setWeight] = useState(12.5);
  const [visibility, setVisibility] = useState(0.06);

  const isNonConsumable =
    productType === "Household" || productType === "Health and Hygiene" || productType === "Others";
  const effectiveFat = isNonConsumable ? "Non-Edible" : fatContent;

  const result = useMemo(
    () =>
      predictSales(model, {
        outletId,
        productType,
        fatContent: effectiveFat,
        mrp,
        weight,
        visibility,
      }),
    [model, outletId, productType, effectiveFat, mrp, weight, visibility]
  );

  const meta = model.outlet_meta[outletId];
  const minRmse = Math.min(...modeling.benchmarks.map((b) => b.rmse));

  return (
    <div className="stack fade">
      <div className="page-head">
        <div>
          <h1>Sales Forecast</h1>
          <p>
            Estimate expected SKU sales per outlet using the trained{" "}
            <span className="mono">{model.model_name}</span> model running directly in your browser.
          </p>
        </div>
        <span className="mono muted" style={{ fontSize: "0.78rem" }}>
          {modeling.cv_strategy} · R² {model.cv_metrics.r2.toFixed(3)}
        </span>
      </div>

      <div className="grid-side-main">
        <div className="panel stack-sm">
          <div className="panel-head" style={{ marginBottom: 0 }}>
            <div>
              <h2>Product &amp; Store Inputs</h2>
              <p>Adjust any field to update the estimate immediately.</p>
            </div>
          </div>

          <div className="field">
            <label htmlFor="fc-outlet">Store</label>
            <select
              id="fc-outlet"
              className="select"
              value={outletId}
              onChange={(e) => {
                const id = e.target.value;
                setOutletId(id);
                const mv = model.outlet_meta[id]?.mean_visibility;
                if (mv) setVisibility(Number(mv.toFixed(3)));
              }}
            >
              {outlets.map((id) => (
                <option key={id} value={id}>
                  {id} — {model.outlet_meta[id]?.outlet_type} ({model.outlet_meta[id]?.location_type})
                </option>
              ))}
            </select>
          </div>

          <div className="grid-2" style={{ gap: "0.75rem" }}>
            <div className="field">
              <label htmlFor="fc-type">Category</label>
              <select
                id="fc-type"
                className="select"
                value={productType}
                onChange={(e) => setProductType(e.target.value)}
              >
                {types.map((t) => (
                  <option key={t}>{t}</option>
                ))}
              </select>
            </div>
            <div className="field">
              <label htmlFor="fc-fat">Fat Content</label>
              <select
                id="fc-fat"
                className="select"
                value={effectiveFat}
                disabled={isNonConsumable}
                onChange={(e) => setFatContent(e.target.value)}
              >
                {isNonConsumable ? (
                  <option value="Non-Edible">Non-Edible</option>
                ) : (
                  <>
                    <option value="Low Fat">Low Fat</option>
                    <option value="Regular">Regular</option>
                  </>
                )}
              </select>
            </div>
          </div>

          <div className="field">
            <label htmlFor="fc-mrp">
              Item MRP <span className="mono" style={{ float: "right" }}>{mrp}</span>
            </label>
            <input id="fc-mrp" type="range" min={32} max={266} step={1} value={mrp} onChange={(e) => setMrp(Number(e.target.value))} />
          </div>
          <div className="field">
            <label htmlFor="fc-vis">
              Shelf Visibility <span className="mono" style={{ float: "right" }}>{(visibility * 100).toFixed(1)}%</span>
            </label>
            <input id="fc-vis" type="range" min={0.005} max={0.30} step={0.005} value={visibility} onChange={(e) => setVisibility(Number(e.target.value))} />
          </div>
          <div className="field">
            <label htmlFor="fc-wt">
              Weight <span className="mono" style={{ float: "right" }}>{weight.toFixed(1)}</span>
            </label>
            <input id="fc-wt" type="range" min={4.5} max={21.5} step={0.5} value={weight} onChange={(e) => setWeight(Number(e.target.value))} />
          </div>
        </div>

        <div className="panel stack-sm">
          <div className="estimate-box">
            <div className="kpi-label">Estimated Outlet Sales</div>
            <div className="estimate-val">{fmtNum(result.predicted)}</div>
            <div className="estimate-range">
              Typical 80% range:{" "}
              <span className="mono">{fmtNum(result.low80)} – {fmtNum(result.high80)}</span>
              {" · "}
              {result.deltaPct >= 0 ? "+" : ""}
              {result.deltaPct.toFixed(1)}% vs {outletId} average ({fmtNum(result.storeMean)})
            </div>
            <div className="muted" style={{ fontSize: "0.75rem", marginTop: 4 }}>
              {meta?.outlet_type} · {meta?.location_type} · {meta?.outlet_size} size · Opened {meta?.establishment_year}
            </div>
          </div>

          <div className="panel-head" style={{ marginBottom: 0, marginTop: 4 }}>
            <h2>Term Contributions</h2>
            <p>Relative effect of each input on the predicted total.</p>
          </div>
          <div style={{ width: "100%", height: 215 }}>
            <ResponsiveContainer>
              <BarChart
                data={result.factors}
                layout="vertical"
                margin={{ top: 0, right: 20, left: 6, bottom: 0 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="var(--line)" horizontal={false} />
                <XAxis
                  type="number"
                  tick={{ fill: "var(--ink-3)", fontSize: 10.5 }}
                  tickFormatter={(v) => fmtCompact(Number(v))}
                />
                <YAxis type="category" dataKey="label" width={160} tick={{ fill: "var(--ink-2)", fontSize: 10.5 }} />
                <ReferenceLine x={0} stroke="var(--ink-3)" />
                <Tooltip formatter={(v) => [`${Number(v) >= 0 ? "+" : ""}${fmtNum(Number(v))}`, "Contribution"]} />
                <Bar dataKey="value" radius={[0, 3, 3, 0]} barSize={16}>
                  {result.factors.map((f, i) => (
                    <Cell key={i} fill={f.value >= 0 ? COLORS.pine : COLORS.clay} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <div className="grid-2">
        <div className="panel">
          <div className="panel-head">
            <div>
              <h2>Model Comparison</h2>
              <p>Evaluated via {modeling.cv_strategy} on {fmtNum(analytics.kpis.rows)} records.</p>
            </div>
          </div>
          <div className="table-wrap">
            <table className="clean-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th className="num">RMSE</th>
                  <th className="num">MAE</th>
                  <th className="num">R²</th>
                </tr>
              </thead>
              <tbody>
                {modeling.benchmarks.map((b) => (
                  <tr key={b.model} className={b.rmse === minRmse ? "selected" : ""}>
                    <td style={{ fontWeight: b.rmse === minRmse ? 600 : 400 }}>{b.model}</td>
                    <td className="num mono">{b.rmse.toFixed(1)}</td>
                    <td className="num mono">{b.mae.toFixed(1)}</td>
                    <td className="num mono">{b.r2.toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="panel">
          <div className="panel-head">
            <div>
              <h2>Actual vs. Predicted Sales</h2>
              <p>Out-of-fold validation sample ({model.model_name}).</p>
            </div>
          </div>
          <div style={{ width: "100%", height: 235 }}>
            <ResponsiveContainer>
              <ScatterChart margin={{ top: 4, right: 12, left: -6, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--line)" />
                <XAxis type="number" dataKey="actual" name="Actual" tick={{ fill: "var(--ink-3)", fontSize: 10.5 }} tickFormatter={(v) => fmtCompact(Number(v))} />
                <YAxis type="number" dataKey="predicted" name="Predicted" tick={{ fill: "var(--ink-3)", fontSize: 10.5 }} tickFormatter={(v) => fmtCompact(Number(v))} />
                <ZAxis range={[20, 20]} />
                <Tooltip formatter={(v, n) => [fmtNum(Number(v)), n]} />
                <Scatter data={modeling.actual_vs_predicted}>
                  {modeling.actual_vs_predicted.map((d, i) => (
                    <Cell key={i} fill={d.outlet_type === "Grocery Store" ? COLORS.clay : COLORS.pine} fillOpacity={0.58} />
                  ))}
                </Scatter>
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <div className="panel">
        <div className="panel-head">
          <div>
            <h2>Top Sales Drivers (SHAP)</h2>
            <p>Mean absolute contribution to predicted sales across held-out validation records (XGBoost).</p>
          </div>
        </div>
        <div style={{ width: "100%", height: 280 }}>
          <ResponsiveContainer>
            <BarChart
              data={modeling.shap_top.slice(0, 10).map((s) => ({
                feature: s.feature
                  .replace("OutletType_", "Format: ")
                  .replace("OutletID_", "Store: ")
                  .replace("MRPBand_", "Tier: ")
                  .replace("LocationType_", "City: ")
                  .replace("OutletSize_", "Size: ")
                  .replace("ProductType_", "Category: "),
                impact: s.mean_abs_shap,
              }))}
              layout="vertical"
              margin={{ top: 0, right: 20, left: 6, bottom: 0 }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke="var(--line)" horizontal={false} />
              <XAxis type="number" tick={{ fill: "var(--ink-3)", fontSize: 11 }} />
              <YAxis type="category" dataKey="feature" width={165} tick={{ fill: "var(--ink-2)", fontSize: 11 }} />
              <Tooltip formatter={(v) => [fmtNum(Number(v)), "Mean |SHAP|"]} />
              <Bar dataKey="impact" fill={COLORS.pine} radius={[0, 3, 3, 0]} barSize={16} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}
