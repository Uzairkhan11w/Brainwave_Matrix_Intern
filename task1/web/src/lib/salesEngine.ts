import type { CatalogRow, PortableSalesModel } from "./types";

export function hydrateCatalog(raw: Array<(string | number)[]>): CatalogRow[] {
  return raw.map((r) => ({
    pid: String(r[0]),
    weight: Number(r[1]),
    fat: String(r[2]),
    vis: Number(r[3]),
    type: String(r[4]),
    cat: String(r[5]),
    mrp: Number(r[6]),
    band: String(r[7]),
    oid: String(r[8]),
    year: Number(r[9]),
    size: String(r[10]),
    tier: String(r[11]),
    otype: String(r[12]),
    sales: Number(r[13]),
  }));
}

export interface ForecastInput {
  outletId: string;
  productType: string;
  fatContent: string;
  mrp: number;
  weight: number;
  visibility: number;
}

export interface ForecastResult {
  predicted: number;
  low80: number;
  high80: number;
  storeMean: number;
  deltaPct: number;
  factors: Array<{ label: string; value: number }>;
}

export function predictSales(model: PortableSalesModel, input: ForecastInput): ForecastResult {
  const c = model.coefficients;
  let score = model.intercept;

  const visContrib = (c["ProductVisibility"] ?? 0) * input.visibility;
  const wtContrib = (c["Weight"] ?? 0) * input.weight;
  const outletBias = c[`OutletID=${input.outletId}`] ?? 0;
  const outletMrpSlope = (c[`MRP*${input.outletId}`] ?? 0) * input.mrp;
  const typeContrib = c[`ProductType=${input.productType}`] ?? 0;
  const fatContrib = c[`FatContent=${input.fatContent}`] ?? 0;

  score += visContrib + wtContrib + outletBias + outletMrpSlope + typeContrib + fatContrib;
  const predicted = Math.max(0, score);

  // Calibrated 80% interval (~1.28 * outlet residual std).
  const std = model.outlet_residual_std[input.outletId] ?? 1000;
  const low80 = Math.max(0, predicted - 1.28 * std);
  const high80 = predicted + 1.28 * std;
  const storeMean = model.outlet_mean_sales[input.outletId] ?? 2181;
  const deltaPct = storeMean > 0 ? ((predicted - storeMean) / storeMean) * 100 : 0;

  const factors = [
    { label: `Price (${input.mrp.toFixed(0)}) × ${input.outletId}`, value: outletMrpSlope },
    { label: `Store baseline (${input.outletId})`, value: outletBias },
    { label: `Category (${input.productType})`, value: typeContrib },
    { label: `Shelf visibility (${(input.visibility * 100).toFixed(1)}%)`, value: visContrib },
    { label: `Fat content (${input.fatContent})`, value: fatContrib },
    { label: `Weight (${input.weight.toFixed(1)})`, value: wtContrib },
  ].sort((a, b) => Math.abs(b.value) - Math.abs(a.value));

  return { predicted, low80, high80, storeMean, deltaPct, factors };
}

export function fmtNum(n: number): string {
  return Math.round(n).toLocaleString("en-US");
}

export function fmtCompact(n: number): string {
  if (Math.abs(n) >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
  if (Math.abs(n) >= 1_000) return `${(n / 1_000).toFixed(1)}K`;
  return n.toFixed(0);
}

export function downloadCsv(filename: string, headers: string[], rows: (string | number)[][]): void {
  const esc = (v: string | number) => {
    const s = String(v);
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  const csv = [headers.map(esc).join(","), ...rows.map((r) => r.map(esc).join(","))].join("\n");
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

export const BANDS = ["Budget", "Mid", "Premium", "Luxury"] as const;

export const COLORS = {
  pine: "#155E4B",
  pineSoft: "#2F856D",
  clay: "#B4532A",
  slate: "#64748B",
  band: {
    Budget: "#94A3B8",
    Mid: "#2F856D",
    Premium: "#155E4B",
    Luxury: "#B4532A",
  } as Record<string, string>,
};
