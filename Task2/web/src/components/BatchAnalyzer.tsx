import { useMemo, useRef, useState } from "react";
import Papa from "papaparse";
import {
  Bar,
  BarChart,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { BrowserSentimentEngine } from "../lib/sentimentEngine";
import { CLASS_ORDER, type ModelPrediction, type SentimentLabel } from "../lib/types";

interface BatchAnalyzerProps {
  engine: BrowserSentimentEngine;
}

interface BatchRow {
  id: number;
  text: string;
  pred: ModelPrediction;
}

const CHART_COLORS: Record<SentimentLabel, string> = {
  Anti: "#b91c1c",
  Neutral: "#52525b",
  Pro: "#15803d",
  News: "#1d4ed8",
};

const SAMPLE_BATCH = [
  "Solar and wind capacity just hit another all-time record this quarter.",
  "Global warming is a massive hoax invented to control energy prices.",
  "Why is it freezing in April? So much for global warming LOL",
  "Reuters: EU lawmakers approve new 2040 emissions reduction framework https://example.com/eu",
  "My biology class is watching a documentary on ocean acidification tomorrow.",
  "Anyone claiming climate change is a hoax is ignoring decades of thermometer data.",
  "Severe coastal flooding forces evacuations after record sea surface temperatures https://example.com/news",
  "Climate change scam pushed by elites flying private jets.",
  "Switching from coal to clean renewables creates jobs and cuts air pollution.",
  "Reading the latest IPCC summary for my economics paper.",
  "Hot summer weather means climate change is maybe just July?",
  "NOAA reports global ocean heat content reached a new annual peak https://example.com/noaa",
];

function detectTextColumn(rows: Record<string, unknown>[]): string | null {
  if (!rows.length) return null;
  const keys = Object.keys(rows[0]);
  const preferred = ["message", "text", "tweet", "content", "body", "comment"];
  for (const p of preferred) {
    const match = keys.find((k) => k.toLowerCase() === p);
    if (match) return match;
  }
  return keys.find((k) => typeof rows[0][k] === "string") ?? keys[0] ?? null;
}

export function BatchAnalyzer({ engine }: BatchAnalyzerProps) {
  const [rows, setRows] = useState<BatchRow[]>([]);
  const [sourceName, setSourceName] = useState("");
  const [filterClass, setFilterClass] = useState("All");
  const [search, setSearch] = useState("");
  const [dragOver, setDragOver] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement | null>(null);

  const runTexts = (texts: string[], label: string) => {
    const clean = texts.map((t) => t.trim()).filter(Boolean).slice(0, 5000);
    if (!clean.length) {
      setError("No non-empty text rows found.");
      return;
    }
    setError(null);
    setRows(clean.map((text, idx) => ({ id: idx + 1, text, pred: engine.predict(text) })));
    setSourceName(label);
    setFilterClass("All");
  };

  const handleFile = (file: File) => {
    const lower = file.name.toLowerCase();
    if (!lower.endsWith(".csv") && !lower.endsWith(".txt")) {
      setError("Upload a .csv or .txt file.");
      return;
    }
    if (lower.endsWith(".txt")) {
      file.text().then((txt) => runTexts(txt.split(/\r?\n/), file.name));
      return;
    }
    Papa.parse<Record<string, unknown>>(file, {
      header: true,
      skipEmptyLines: true,
      complete: (res) => {
        const col = detectTextColumn(res.data);
        if (!col) {
          setError("Could not detect a text column in this CSV.");
          return;
        }
        runTexts(
          res.data.map((r) => String(r[col] ?? "")),
          `${file.name} (${col})`
        );
      },
      error: (err) => setError(`CSV parse error: ${err.message}`),
    });
  };

  const summary = useMemo(() => {
    const counts: Record<SentimentLabel, number> = { Anti: 0, Neutral: 0, Pro: 0, News: 0 };
    let reviewCount = 0;
    for (const r of rows) {
      counts[r.pred.label] += 1;
      if (r.pred.needsReview) reviewCount += 1;
    }
    return {
      reviewCount,
      chartData: CLASS_ORDER.map((c) => ({ name: c, count: counts[c] })),
    };
  }, [rows]);

  const filteredRows = useMemo(() => {
    const q = search.trim().toLowerCase();
    return rows.filter((r) => {
      if (filterClass === "Review" && !r.pred.needsReview) return false;
      if (filterClass !== "All" && filterClass !== "Review" && r.pred.label !== filterClass) {
        return false;
      }
      if (q && !r.text.toLowerCase().includes(q)) return false;
      return true;
    });
  }, [rows, filterClass, search]);

  const exportCsv = () => {
    const csv = Papa.unparse(
      rows.map((r) => ({
        row_id: r.id,
        text: r.text,
        predicted_label: r.pred.label,
        confidence: r.pred.confidence.toFixed(4),
        needs_review: r.pred.needsReview,
        prob_anti: r.pred.probabilities.Anti.toFixed(4),
        prob_neutral: r.pred.probabilities.Neutral.toFixed(4),
        prob_pro: r.pred.probabilities.Pro.toFixed(4),
        prob_news: r.pred.probabilities.News.toFixed(4),
      }))
    );
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "climate_sentiment_predictions.csv";
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div>
      <h1 className="page-title">Batch CSV analyzer</h1>
      <p className="page-lead">
        Score up to 5,000 rows from a CSV or text file directly in the browser. Files are not
        uploaded anywhere.
      </p>

      <section className="section">
        <div
          id="csv-dropzone"
          className={`dropzone ${dragOver ? "dragover" : ""}`}
          onDragOver={(e) => {
            e.preventDefault();
            setDragOver(true);
          }}
          onDragLeave={() => setDragOver(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragOver(false);
            const file = e.dataTransfer.files?.[0];
            if (file) handleFile(file);
          }}
          onClick={() => fileRef.current?.click()}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") fileRef.current?.click();
          }}
        >
          <input
            ref={fileRef}
            type="file"
            accept=".csv,.txt"
            hidden
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) handleFile(file);
            }}
          />
          <div style={{ fontWeight: 600, fontSize: 15 }}>
            Drop a CSV or TXT file here, or click to select
          </div>
          <div style={{ color: "var(--ink-muted)", fontSize: 13, marginTop: 4 }}>
            Detects columns named <code>message</code>, <code>text</code>, or <code>tweet</code>.
          </div>
          <div style={{ marginTop: 16 }}>
            <button
              id="load-sample-batch-btn"
              type="button"
              className="btn-secondary"
              onClick={(e) => {
                e.stopPropagation();
                runTexts(SAMPLE_BATCH, "12 sample tweets");
              }}
            >
              Load 12 sample tweets
            </button>
          </div>
        </div>
        {error && <p style={{ color: "var(--anti)", fontSize: 13, marginTop: 10 }}>{error}</p>}
      </section>

      {rows.length > 0 && (
        <>
          <section className="section">
            <div className="section-header">
              <div>
                <h2 className="section-title">Summary</h2>
                <p className="section-desc">
                  {rows.length.toLocaleString()} rows from {sourceName}, {summary.reviewCount}{" "}
                  flagged for review
                </p>
              </div>
              <button id="export-csv-btn" type="button" className="btn-primary" onClick={exportCsv}>
                Download CSV
              </button>
            </div>

            <div style={{ width: "100%", height: 210 }}>
              <ResponsiveContainer>
                <BarChart data={summary.chartData} layout="vertical" margin={{ left: 8, right: 20 }}>
                  <XAxis type="number" tick={{ fill: "var(--ink-muted)", fontSize: 12 }} />
                  <YAxis
                    type="category"
                    dataKey="name"
                    width={68}
                    tick={{ fill: "var(--ink)", fontSize: 13, fontWeight: 500 }}
                  />
                  <Tooltip
                    formatter={(val) => [`${val} rows`, "Count"]}
                    labelStyle={{ color: "var(--ink)" }}
                    itemStyle={{ color: "var(--ink-secondary)" }}
                    contentStyle={{
                      backgroundColor: "var(--bg)",
                      border: "1px solid var(--border-strong)",
                      borderRadius: 6,
                    }}
                  />
                  <Bar dataKey="count" radius={[0, 3, 3, 0]}>
                    {summary.chartData.map((entry) => (
                      <Cell key={entry.name} fill={CHART_COLORS[entry.name as SentimentLabel]} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </section>

          <section className="section">
            <div className="section-header">
              <div className="segmented" role="tablist" aria-label="Filter predictions">
                {["All", ...CLASS_ORDER, "Review"].map((key) => (
                  <button
                    key={key}
                    type="button"
                    className={`seg-btn ${filterClass === key ? "active" : ""}`}
                    onClick={() => setFilterClass(key)}
                  >
                    {key}
                    {key === "Review" ? ` (${summary.reviewCount})` : ""}
                  </button>
                ))}
              </div>
              <input
                type="search"
                className="search-input"
                placeholder="Search rows..."
                value={search}
                onChange={(e) => setSearch(e.target.value)}
              />
            </div>

            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>#</th>
                    <th>Text</th>
                    <th>Label</th>
                    <th className="num">Confidence</th>
                    <th>Top term</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredRows.slice(0, 150).map((r) => (
                    <tr key={r.id}>
                      <td className="mono" style={{ color: "var(--ink-muted)" }}>{r.id}</td>
                      <td style={{ maxWidth: 480 }}>{r.text}</td>
                      <td>
                        <span className={`label-tag label-${r.pred.label}`}>{r.pred.label}</span>
                        {r.pred.needsReview && (
                          <div style={{ fontSize: 11, color: "var(--warn)", marginTop: 3 }}>
                            Review
                          </div>
                        )}
                      </td>
                      <td className="num mono">{(r.pred.confidence * 100).toFixed(1)}%</td>
                      <td className="mono" style={{ fontSize: 12, color: "var(--ink-secondary)" }}>
                        {r.pred.topContributions[0]?.token ?? "-"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {filteredRows.length > 150 && (
                <p style={{ fontSize: 12.5, color: "var(--ink-muted)", marginTop: 10 }}>
                  Showing first 150 of {filteredRows.length} rows. Use Download CSV for all results.
                </p>
              )}
            </div>
          </section>
        </>
      )}
    </div>
  );
}
