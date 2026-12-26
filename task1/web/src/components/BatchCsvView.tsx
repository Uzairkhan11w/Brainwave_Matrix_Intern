import { useMemo, useRef, useState } from "react";
import Papa from "papaparse";
import { Download, Upload } from "lucide-react";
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
import { COLORS, downloadCsv, fmtCompact, fmtNum, predictSales } from "../lib/salesEngine";
import type { AnalyticsBundle } from "../lib/types";

interface Props {
  bundle: AnalyticsBundle;
}

interface ScoredRow {
  pid: string;
  oid: string;
  otype: string;
  type: string;
  fat: string;
  weight: number;
  mrp: number;
  vis: number;
  predicted: number;
  low80: number;
  high80: number;
}

const FAT_MAP: Record<string, string> = {
  "low fat": "Low Fat",
  lf: "Low Fat",
  regular: "Regular",
  reg: "Regular",
};

const ALIAS: Record<string, string> = {
  item_identifier: "ProductID",
  productid: "ProductID",
  item_weight: "Weight",
  weight: "Weight",
  item_fat_content: "FatContent",
  fatcontent: "FatContent",
  item_visibility: "ProductVisibility",
  productvisibility: "ProductVisibility",
  item_type: "ProductType",
  producttype: "ProductType",
  item_mrp: "MRP",
  mrp: "MRP",
  outlet_identifier: "OutletID",
  outletid: "OutletID",
  outlet_type: "OutletType",
  outlettype: "OutletType",
};

export function BatchCsvView({ bundle }: Props) {
  const { model } = bundle;
  const inputRef = useRef<HTMLInputElement>(null);
  const [drag, setDrag] = useState(false);
  const [fileName, setFileName] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [rows, setRows] = useState<ScoredRow[]>([]);
  const [loadingSample, setLoadingSample] = useState(false);
  const [query, setQuery] = useState("");

  const processRecords = (name: string, inputRows: Record<string, unknown>[]) => {
    setError(null);
    if (!inputRows.length) {
      setError("The uploaded file contains no rows.");
      return;
    }
    const rawCols = Object.keys(inputRows[0]);
    const normRows = inputRows.slice(0, 15000).map((r) => {
      const o: Record<string, string> = {};
      for (const c of rawCols) {
        const key = ALIAS[c.trim().toLowerCase()] ?? c.trim();
        o[key] = r[c] == null ? "" : String(r[c]).trim();
      }
      return o;
    });

    const pidWeight = new Map<string, number>();
    for (const r of normRows) {
      const w = Number(r.Weight);
      if (r.ProductID && Number.isFinite(w) && w > 0 && !pidWeight.has(r.ProductID)) {
        pidWeight.set(r.ProductID, w);
      }
    }

    const scored: ScoredRow[] = normRows.map((r) => {
      const pid = r.ProductID || "SKU";
      const oid = r.OutletID && model.outlet_meta[r.OutletID] ? r.OutletID : "OUT049";
      const otype = model.outlet_meta[oid]?.outlet_type ?? r.OutletType ?? "Supermarket Type1";
      const type = r.ProductType || "Snack Foods";
      const isNc = pid.slice(0, 2).toUpperCase() === "NC" || type === "Household" || type === "Health and Hygiene" || type === "Others";
      const fatRaw = (r.FatContent || "Low Fat").toLowerCase();
      const fat = isNc ? "Non-Edible" : (FAT_MAP[fatRaw] ?? "Low Fat");
      const rawW = Number(r.Weight);
      const weight = Number.isFinite(rawW) && rawW > 0 ? rawW : (pidWeight.get(pid) ?? 12.5);
      const rawMrp = Number(r.MRP);
      const mrp = Number.isFinite(rawMrp) && rawMrp > 0 ? rawMrp : 140;
      const rawVis = Number(r.ProductVisibility);
      const vis = Number.isFinite(rawVis) && rawVis > 0 ? rawVis : (model.outlet_meta[oid]?.mean_visibility ?? 0.065);

      const est = predictSales(model, { outletId: oid, productType: type, fatContent: fat, mrp, weight, visibility: vis });
      return {
        pid,
        oid,
        otype,
        type,
        fat,
        weight: Number(weight.toFixed(2)),
        mrp: Number(mrp.toFixed(2)),
        vis: Number(vis.toFixed(4)),
        predicted: Number(est.predicted.toFixed(2)),
        low80: Number(est.low80.toFixed(2)),
        high80: Number(est.high80.toFixed(2)),
      };
    });

    setFileName(name);
    setRows(scored);
  };

  const processCsvText = (name: string, text: string) => {
    const parsed = Papa.parse<Record<string, string>>(text, {
      header: true,
      skipEmptyLines: true,
    });
    processRecords(name, parsed.data);
  };

  const handleFile = (file: File) => {
    const reader = new FileReader();
    reader.onload = () => processCsvText(file.name, String(reader.result ?? ""));
    reader.readAsText(file);
  };

  const loadSampleHoldout = () => {
    setLoadingSample(true);
    setError(null);
    fetch("/data/holdout.json")
      .then((r) => {
        if (!r.ok) throw new Error(`Could not load holdout sample (${r.status})`);
        return r.json() as Promise<{ file: string; fields: string[]; rows: (string | number)[][] }>;
      })
      .then((payload) => {
        const objs = payload.rows.map((vals) => {
          const obj: Record<string, unknown> = {};
          payload.fields.forEach((f, idx) => {
            obj[f] = vals[idx];
          });
          return obj;
        });
        processRecords(payload.file || "test.csv", objs);
      })
      .catch((e: unknown) => setError(e instanceof Error ? e.message : "Failed to load sample."))
      .finally(() => setLoadingSample(false));
  };

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return rows;
    return rows.filter((r) => r.pid.toLowerCase().includes(q) || r.oid.toLowerCase().includes(q) || r.type.toLowerCase().includes(q));
  }, [rows, query]);

  const byStore = useMemo(() => {
    const m = new Map<string, { oid: string; total: number; otype: string }>();
    for (const r of rows) {
      const cur = m.get(r.oid) ?? { oid: r.oid, total: 0, otype: r.otype };
      cur.total += r.predicted;
      m.set(r.oid, cur);
    }
    return [...m.values()].sort((a, b) => b.total - a.total);
  }, [rows]);

  const totalPred = useMemo(() => rows.reduce((s, r) => s + r.predicted, 0), [rows]);

  const exportPredictions = () => {
    downloadCsv(
      "sales_predictions.csv",
      ["ProductID", "OutletID", "ProductType", "FatContent", "Weight", "MRP", "ProductVisibility", "PredictedSales", "RangeLow80", "RangeHigh80"],
      rows.map((r) => [r.pid, r.oid, r.type, r.fat, r.weight, r.mrp, r.vis, r.predicted, r.low80, r.high80])
    );
  };

  return (
    <div className="stack fade">
      <div className="page-head">
        <div>
          <h1>Batch CSV Forecast</h1>
          <p>
            Score a retail catalog CSV locally in the browser and download predicted sales for each
            product-store pair. No data leaves your device.
          </p>
        </div>
        <div style={{ display: "flex", gap: "0.5rem" }}>
          <button id="load-sample-btn" className="btn" onClick={loadSampleHoldout} disabled={loadingSample}>
            {loadingSample ? "Scoring…" : "Score holdout set (5,681 rows)"}
          </button>
          {rows.length > 0 ? (
            <button className="btn btn-primary" onClick={exportPredictions}>
              <Download size={14} /> Download CSV
            </button>
          ) : null}
        </div>
      </div>

      <input
        ref={inputRef}
        type="file"
        accept=".csv,text/csv"
        style={{ display: "none" }}
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) handleFile(f);
        }}
      />
      <div
        className={`dropzone ${drag ? "drag" : ""}`}
        onClick={() => inputRef.current?.click()}
        onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDrag(false);
          const f = e.dataTransfer.files?.[0];
          if (f) handleFile(f);
        }}
      >
        <Upload size={20} style={{ color: "var(--ink-3)", marginBottom: 8 }} />
        <div style={{ fontWeight: 500 }}>Drop a CSV file here or click to browse</div>
        <div className="muted" style={{ fontSize: "0.78rem", marginTop: 4 }}>
          Accepts standard retail CSV columns (Item_* or Product*), up to 15,000 rows
        </div>
      </div>

      {error ? <div style={{ color: "var(--clay)", fontSize: "0.84rem" }}>{error}</div> : null}

      {rows.length > 0 ? (
        <>
          <section className="kpi-strip">
            <div className="kpi">
              <div className="kpi-label">File</div>
              <div className="kpi-val" style={{ fontSize: "1.1rem" }}>{fileName}</div>
              <div className="kpi-sub">Processed locally</div>
            </div>
            <div className="kpi">
              <div className="kpi-label">Rows Scored</div>
              <div className="kpi-val">{fmtNum(rows.length)}</div>
              <div className="kpi-sub">{byStore.length} outlets</div>
            </div>
            <div className="kpi">
              <div className="kpi-label">Forecast Total</div>
              <div className="kpi-val pine">{fmtCompact(totalPred)}</div>
              <div className="kpi-sub">Projected sales sum</div>
            </div>
            <div className="kpi">
              <div className="kpi-label">Forecast Mean</div>
              <div className="kpi-val">{fmtNum(totalPred / rows.length)}</div>
              <div className="kpi-sub">Per SKU-outlet row</div>
            </div>
          </section>

          <div className="grid-main-side">
            <div className="panel">
              <div className="panel-head">
                <div>
                  <h2>Predicted Sales Preview</h2>
                  <p>First 40 matching rows from {fileName}.</p>
                </div>
                <input
                  className="input"
                  style={{ width: 180 }}
                  placeholder="Filter SKU or store"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                />
              </div>
              <div className="table-wrap">
                <table className="clean-table">
                  <thead>
                    <tr>
                      <th>SKU</th>
                      <th>Store</th>
                      <th>Category</th>
                      <th className="num">MRP</th>
                      <th className="num">Predicted</th>
                      <th className="num">80% Range</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filtered.slice(0, 40).map((r, i) => (
                      <tr key={`${r.pid}-${r.oid}-${i}`}>
                        <td className="mono" style={{ fontWeight: 500 }}>{r.pid}</td>
                        <td className="mono">{r.oid}</td>
                        <td>{r.type}</td>
                        <td className="num mono">{r.mrp.toFixed(1)}</td>
                        <td className="num mono" style={{ fontWeight: 600, color: "var(--pine)" }}>{fmtNum(r.predicted)}</td>
                        <td className="num mono muted">{fmtNum(r.low80)}–{fmtNum(r.high80)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="panel">
              <div className="panel-head">
                <div>
                  <h2>Projected Total by Store</h2>
                  <p>Aggregated forecasts across the uploaded batch.</p>
                </div>
              </div>
              <div style={{ width: "100%", height: 300 }}>
                <ResponsiveContainer>
                  <BarChart data={byStore} layout="vertical" margin={{ top: 0, right: 20, left: 6, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="var(--line)" horizontal={false} />
                    <XAxis type="number" tick={{ fill: "var(--ink-3)", fontSize: 11 }} tickFormatter={(v) => fmtCompact(Number(v))} />
                    <YAxis type="category" dataKey="oid" width={54} tick={{ fill: "var(--ink-2)", fontSize: 11, fontFamily: "var(--font-mono)" }} />
                    <Tooltip formatter={(v) => [fmtNum(Number(v)), "Projected sales"]} />
                    <Bar dataKey="total" radius={[0, 3, 3, 0]} barSize={18}>
                      {byStore.map((s) => (
                        <Cell key={s.oid} fill={s.otype === "Grocery Store" ? COLORS.clay : COLORS.pine} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        </>
      ) : null}
    </div>
  );
}
