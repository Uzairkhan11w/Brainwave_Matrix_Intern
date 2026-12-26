import { useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { BANDS, COLORS, fmtNum } from "../lib/salesEngine";
import type { AnalyticsBundle, CatalogRow } from "../lib/types";

interface Props {
  bundle: AnalyticsBundle;
  catalog: CatalogRow[];
  initialStore?: string;
}

type SortKey = "outlet_id" | "total_sales" | "mean_sales" | "sku_count" | "mean_mrp" | "mean_visibility" | "establishment_year";

export function StoresView({ bundle, catalog, initialStore }: Props) {
  const outlets = bundle.analytics.outlets;
  const [storeA, setStoreA] = useState(initialStore ?? "OUT027");
  const [storeB, setStoreB] = useState("OUT019");
  const [sortKey, setSortKey] = useState<SortKey>("total_sales");
  const [sortDir, setSortDir] = useState<"asc" | "desc">("desc");
  const [selectedSku, setSelectedSku] = useState("FDA15");

  const sortedOutlets = useMemo(() => {
    const arr = [...outlets];
    arr.sort((a, b) => {
      const av = a[sortKey];
      const bv = b[sortKey];
      const cmp = typeof av === "number" && typeof bv === "number" ? av - bv : String(av).localeCompare(String(bv));
      return sortDir === "asc" ? cmp : -cmp;
    });
    return arr;
  }, [outlets, sortKey, sortDir]);

  const infoA = outlets.find((o) => o.outlet_id === storeA) ?? outlets[0];
  const infoB = outlets.find((o) => o.outlet_id === storeB) ?? outlets[1];

  const bandCompare = useMemo(
    () =>
      BANDS.map((band) => ({
        band,
        [storeA]: infoA.band_avg_sales[band] ?? 0,
        [storeB]: infoB.band_avg_sales[band] ?? 0,
      })),
    [infoA, infoB, storeA, storeB]
  );

  const sharedSkus = useMemo(() => {
    const setA = new Set(catalog.filter((r) => r.oid === storeA).map((r) => r.pid));
    const setB = new Set(catalog.filter((r) => r.oid === storeB).map((r) => r.pid));
    let n = 0;
    for (const id of setA) if (setB.has(id)) n += 1;
    return n;
  }, [catalog, storeA, storeB]);

  const skuOptions = useMemo(() => {
    const counts = new Map<string, number>();
    for (const r of catalog) counts.set(r.pid, (counts.get(r.pid) ?? 0) + 1);
    return [...counts.entries()]
      .filter(([, c]) => c >= 7)
      .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
      .slice(0, 60)
      .map(([pid, c]) => ({ pid, c }));
  }, [catalog]);

  const skuRows = useMemo(
    () => catalog.filter((r) => r.pid === selectedSku).sort((a, b) => b.sales - a.sales),
    [catalog, selectedSku]
  );

  const toggleSort = (k: SortKey) => {
    if (sortKey === k) setSortDir((d) => (d === "asc" ? "desc" : "asc"));
    else {
      setSortKey(k);
      setSortDir("desc");
    }
  };

  return (
    <div className="stack fade">
      <div className="page-head">
        <div>
          <h1>Store Performance</h1>
          <p>Compare sales velocity, shelf allocation, and price-tier performance across all 10 outlets.</p>
        </div>
      </div>

      <div className="panel">
        <div className="panel-head">
          <div>
            <h2>All Outlets</h2>
            <p>Click a column header to sort, or click a row to load it into the comparison below.</p>
          </div>
        </div>
        <div className="table-wrap">
          <table className="clean-table">
            <thead>
              <tr>
                <th onClick={() => toggleSort("outlet_id")}>Store</th>
                <th>Format</th>
                <th>Tier / Size</th>
                <th className="num" onClick={() => toggleSort("establishment_year")}>Opened</th>
                <th className="num" onClick={() => toggleSort("sku_count")}>SKUs</th>
                <th className="num" onClick={() => toggleSort("mean_mrp")}>Avg MRP</th>
                <th className="num" onClick={() => toggleSort("mean_visibility")}>Shelf Share</th>
                <th className="num" onClick={() => toggleSort("mean_sales")}>Avg Sales</th>
                <th className="num" onClick={() => toggleSort("total_sales")}>Total Sales</th>
              </tr>
            </thead>
            <tbody>
              {sortedOutlets.map((o) => {
                const isSel = o.outlet_id === storeA || o.outlet_id === storeB;
                return (
                  <tr
                    key={o.outlet_id}
                    className={`clickable ${isSel ? "selected" : ""}`}
                    onClick={() => {
                      if (o.outlet_id !== storeA && o.outlet_id !== storeB) {
                        setStoreB(storeA);
                        setStoreA(o.outlet_id);
                      }
                    }}
                  >
                    <td className="mono" style={{ fontWeight: 600 }}>{o.outlet_id}</td>
                    <td>{o.outlet_type}</td>
                    <td className="muted">{o.location_type} · {o.outlet_size}</td>
                    <td className="num mono">{o.establishment_year}</td>
                    <td className="num mono">{o.sku_count}</td>
                    <td className="num mono">{o.mean_mrp.toFixed(1)}</td>
                    <td className="num mono">{(o.mean_visibility * 100).toFixed(2)}%</td>
                    <td className="num mono">{fmtNum(o.mean_sales)}</td>
                    <td className="num mono" style={{ fontWeight: 500 }}>{fmtNum(o.total_sales)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      <div className="grid-2">
        <div className="panel stack-sm">
          <div className="panel-head" style={{ marginBottom: 0 }}>
            <div>
              <h2>Side-by-Side Comparison</h2>
              <p>{sharedSkus} products carried in both stores.</p>
            </div>
            <div style={{ display: "flex", gap: "0.4rem", alignItems: "center" }}>
              <select
                id="store-a-select"
                className="select mono"
                style={{ width: 100 }}
                value={storeA}
                onChange={(e) => setStoreA(e.target.value)}
              >
                {outlets.map((o) => (
                  <option key={o.outlet_id} value={o.outlet_id}>{o.outlet_id}</option>
                ))}
              </select>
              <span className="muted" style={{ fontSize: "0.78rem" }}>vs</span>
              <select
                id="store-b-select"
                className="select mono"
                style={{ width: 100 }}
                value={storeB}
                onChange={(e) => setStoreB(e.target.value)}
              >
                {outlets.map((o) => (
                  <option key={o.outlet_id} value={o.outlet_id}>{o.outlet_id}</option>
                ))}
              </select>
            </div>
          </div>

          <div style={{ width: "100%", height: 220 }}>
            <ResponsiveContainer>
              <BarChart data={bandCompare} margin={{ top: 8, right: 8, left: -10, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--line)" vertical={false} />
                <XAxis dataKey="band" tick={{ fill: "var(--ink-3)", fontSize: 11 }} />
                <YAxis tick={{ fill: "var(--ink-3)", fontSize: 11 }} />
                <Tooltip formatter={(v) => [fmtNum(Number(v)), "Avg sales"]} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Bar dataKey={storeA} fill={COLORS.pine} radius={[2, 2, 0, 0]} />
                <Bar dataKey={storeB} fill={COLORS.clay} radius={[2, 2, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="muted" style={{ fontSize: "0.76rem" }}>
            Average sales per SKU broken down by MRP pricing tier.
          </div>
        </div>

        <div className="panel stack-sm">
          <div className="panel-head" style={{ marginBottom: 0 }}>
            <div>
              <h2>Product Sales Across Stores</h2>
              <p>
                {skuRows[0]?.type ?? ""} · MRP{" "}
                {skuRows.length
                  ? `${Math.min(...skuRows.map((r) => r.mrp)).toFixed(0)}–${Math.max(...skuRows.map((r) => r.mrp)).toFixed(0)}`
                  : "—"}
              </p>
            </div>
            <select
              id="sku-lookup"
              className="select mono"
              style={{ width: 168 }}
              value={selectedSku}
              onChange={(e) => setSelectedSku(e.target.value)}
            >
              {skuOptions.map((s) => (
                <option key={s.pid} value={s.pid}>
                  {s.pid} ({s.c} stores)
                </option>
              ))}
            </select>
          </div>

          <div style={{ width: "100%", height: 220 }}>
            <ResponsiveContainer>
              <BarChart data={skuRows} margin={{ top: 8, right: 8, left: -10, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--line)" vertical={false} />
                <XAxis dataKey="oid" tick={{ fill: "var(--ink-3)", fontSize: 10.5 }} />
                <YAxis tick={{ fill: "var(--ink-3)", fontSize: 10.5 }} />
                <Tooltip formatter={(v) => [fmtNum(Number(v)), "Sales"]} />
                <Bar dataKey="sales" radius={[2, 2, 0, 0]}>
                  {skuRows.map((r) => (
                    <Cell
                      key={r.oid}
                      fill={r.otype === "Grocery Store" ? COLORS.clay : COLORS.pine}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="muted" style={{ fontSize: "0.76rem" }}>
            Observed sales of the same SKU across every store carrying it.
          </div>
        </div>
      </div>
    </div>
  );
}
