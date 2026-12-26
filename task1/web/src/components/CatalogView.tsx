import { useMemo, useState } from "react";
import { Download } from "lucide-react";
import {
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts";
import { BANDS, COLORS, downloadCsv, fmtCompact, fmtNum } from "../lib/salesEngine";
import type { AnalyticsBundle, CatalogRow } from "../lib/types";

interface Props {
  bundle: AnalyticsBundle;
  catalog: CatalogRow[];
}

type SortKey = "pid" | "type" | "oid" | "mrp" | "vis" | "weight" | "sales";

export function CatalogView({ bundle, catalog }: Props) {
  const [search, setSearch] = useState("");
  const [outlet, setOutlet] = useState("All");
  const [format, setFormat] = useState("All");
  const [category, setCategory] = useState("All");
  const [band, setBand] = useState("All");
  const [fat, setFat] = useState("All");
  const [sortKey, setSortKey] = useState<SortKey>("sales");
  const [sortDir, setSortDir] = useState<"asc" | "desc">("desc");
  const [page, setPage] = useState(0);

  const outletIds = useMemo(() => ["All", ...bundle.analytics.outlets.map((o) => o.outlet_id).sort()], [bundle]);
  const categories = useMemo(() => ["All", ...bundle.analytics.categories.map((c) => c.product_type).sort()], [bundle]);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return catalog.filter((r) => {
      if (outlet !== "All" && r.oid !== outlet) return false;
      if (format !== "All" && r.otype !== format) return false;
      if (category !== "All" && r.type !== category) return false;
      if (band !== "All" && r.band !== band) return false;
      if (fat !== "All" && r.fat !== fat) return false;
      if (q && !r.pid.toLowerCase().includes(q) && !r.type.toLowerCase().includes(q) && !r.oid.toLowerCase().includes(q)) {
        return false;
      }
      return true;
    });
  }, [catalog, search, outlet, format, category, band, fat]);

  const sorted = useMemo(() => {
    const arr = [...filtered];
    arr.sort((a, b) => {
      const av = a[sortKey];
      const bv = b[sortKey];
      const cmp = typeof av === "number" && typeof bv === "number" ? av - bv : String(av).localeCompare(String(bv));
      return sortDir === "asc" ? cmp : -cmp;
    });
    return arr;
  }, [filtered, sortKey, sortDir]);

  const pageSize = 20;
  const pageCount = Math.max(1, Math.ceil(sorted.length / pageSize));
  const safePage = Math.min(page, pageCount - 1);
  const pageRows = sorted.slice(safePage * pageSize, (safePage + 1) * pageSize);

  const totalSales = useMemo(() => filtered.reduce((s, r) => s + r.sales, 0), [filtered]);
  const meanSales = filtered.length ? totalSales / filtered.length : 0;

  const scatterData = useMemo(() => {
    const stride = Math.max(1, Math.floor(filtered.length / 300));
    return filtered.filter((_, i) => i % stride === 0).slice(0, 300);
  }, [filtered]);

  const toggleSort = (k: SortKey) => {
    if (sortKey === k) setSortDir((d) => (d === "asc" ? "desc" : "asc"));
    else {
      setSortKey(k);
      setSortDir("desc");
    }
  };

  const reset = () => {
    setSearch("");
    setOutlet("All");
    setFormat("All");
    setCategory("All");
    setBand("All");
    setFat("All");
    setPage(0);
  };

  const handleExport = () => {
    downloadCsv(
      "retail_catalog_filtered.csv",
      ["ProductID", "ProductType", "ItemCategory", "FatContent", "Weight", "MRP", "MRPBand", "ProductVisibility", "OutletID", "OutletType", "LocationType", "OutletSize", "OutletSales"],
      sorted.map((r) => [r.pid, r.type, r.cat, r.fat, r.weight, r.mrp, r.band, r.vis, r.oid, r.otype, r.tier, r.size, r.sales])
    );
  };

  return (
    <div className="stack fade">
      <div className="page-head">
        <div>
          <h1>Product Catalog</h1>
          <p>
            Filter and inspect {fmtNum(filtered.length)} of {fmtNum(catalog.length)} sales records
            ({fmtCompact(totalSales)} total sales · {fmtNum(meanSales)} avg).
          </p>
        </div>
        <div style={{ display: "flex", gap: "0.5rem" }}>
          <button className="btn" onClick={reset}>Reset</button>
          <button className="btn btn-primary" onClick={handleExport} disabled={!sorted.length}>
            <Download size={14} /> Export CSV
          </button>
        </div>
      </div>

      <div className="panel">
        <div className="controls">
          <div className="field">
            <label htmlFor="cat-search">Search</label>
            <input
              id="cat-search"
              className="input"
              placeholder="SKU, category, store"
              value={search}
              onChange={(e) => { setSearch(e.target.value); setPage(0); }}
            />
          </div>
          <div className="field">
            <label htmlFor="cat-outlet">Store</label>
            <select id="cat-outlet" className="select" value={outlet} onChange={(e) => { setOutlet(e.target.value); setPage(0); }}>
              {outletIds.map((o) => <option key={o}>{o}</option>)}
            </select>
          </div>
          <div className="field">
            <label htmlFor="cat-format">Format</label>
            <select id="cat-format" className="select" value={format} onChange={(e) => { setFormat(e.target.value); setPage(0); }}>
              {["All", "Supermarket Type3", "Supermarket Type1", "Supermarket Type2", "Grocery Store"].map((f) => <option key={f}>{f}</option>)}
            </select>
          </div>
          <div className="field">
            <label htmlFor="cat-type">Category</label>
            <select id="cat-type" className="select" value={category} onChange={(e) => { setCategory(e.target.value); setPage(0); }}>
              {categories.map((c) => <option key={c}>{c}</option>)}
            </select>
          </div>
          <div className="field">
            <label htmlFor="cat-band">Price Tier</label>
            <select id="cat-band" className="select" value={band} onChange={(e) => { setBand(e.target.value); setPage(0); }}>
              {["All", ...BANDS].map((b) => <option key={b}>{b}</option>)}
            </select>
          </div>
          <div className="field">
            <label htmlFor="cat-fat">Fat Content</label>
            <select id="cat-fat" className="select" value={fat} onChange={(e) => { setFat(e.target.value); setPage(0); }}>
              {["All", "Low Fat", "Regular", "Non-Edible"].map((f) => <option key={f}>{f}</option>)}
            </select>
          </div>
        </div>
      </div>

      <div className="panel">
        <div className="panel-head">
          <div>
            <h2>MRP vs. Outlet Sales</h2>
            <p>Sampled scatter of active filter slice showing format-level sales slopes.</p>
          </div>
          <div className="legend-inline">
            <span className="legend-swatch"><i style={{ background: COLORS.pine }} /> Supermarket</span>
            <span className="legend-swatch"><i style={{ background: COLORS.clay }} /> Grocery</span>
          </div>
        </div>
        <div style={{ width: "100%", height: 245 }}>
          <ResponsiveContainer>
            <ScatterChart margin={{ top: 4, right: 12, left: -6, bottom: 4 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="var(--line)" />
              <XAxis type="number" dataKey="mrp" name="MRP" domain={[25, 275]} tick={{ fill: "var(--ink-3)", fontSize: 11 }} />
              <YAxis type="number" dataKey="sales" name="Sales" tick={{ fill: "var(--ink-3)", fontSize: 11 }} tickFormatter={(v) => fmtCompact(Number(v))} />
              <ZAxis range={[22, 22]} />
              <Tooltip formatter={(v, n) => [fmtNum(Number(v)), n]} />
              <Scatter data={scatterData}>
                {scatterData.map((r, i) => (
                  <Cell key={i} fill={r.otype === "Grocery Store" ? COLORS.clay : COLORS.pine} fillOpacity={0.55} />
                ))}
              </Scatter>
            </ScatterChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="panel">
        <div className="panel-head">
          <div>
            <h2>Records</h2>
            <p>Showing {pageRows.length} of {fmtNum(sorted.length)} matching rows.</p>
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
            <button className="btn" disabled={safePage === 0} onClick={() => setPage((p) => p - 1)}>Prev</button>
            <span className="mono muted" style={{ fontSize: "0.78rem" }}>{safePage + 1} / {pageCount}</span>
            <button className="btn" disabled={safePage >= pageCount - 1} onClick={() => setPage((p) => p + 1)}>Next</button>
          </div>
        </div>
        <div className="table-wrap">
          <table className="clean-table">
            <thead>
              <tr>
                <th onClick={() => toggleSort("pid")}>SKU</th>
                <th onClick={() => toggleSort("type")}>Category</th>
                <th>Fat</th>
                <th onClick={() => toggleSort("oid")}>Store</th>
                <th className="num" onClick={() => toggleSort("weight")}>Weight</th>
                <th className="num" onClick={() => toggleSort("mrp")}>MRP</th>
                <th className="num" onClick={() => toggleSort("vis")}>Visibility</th>
                <th className="num" onClick={() => toggleSort("sales")}>Sales</th>
              </tr>
            </thead>
            <tbody>
              {pageRows.map((r, i) => (
                <tr key={`${r.pid}-${r.oid}-${i}`}>
                  <td className="mono" style={{ fontWeight: 500 }}>{r.pid}</td>
                  <td>{r.type}</td>
                  <td className="muted">{r.fat}</td>
                  <td className="mono">{r.oid}</td>
                  <td className="num mono">{r.weight.toFixed(2)}</td>
                  <td className="num mono">{r.mrp.toFixed(2)}</td>
                  <td className="num mono">{(r.vis * 100).toFixed(2)}%</td>
                  <td className="num mono" style={{ fontWeight: 500 }}>{fmtNum(r.sales)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
