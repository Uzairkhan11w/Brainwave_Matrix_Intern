import { useMemo, useState } from "react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { CLASS_ORDER, type AnalyticsBundle, type SentimentLabel } from "../lib/types";

interface DatasetExplorerProps {
  analytics: AnalyticsBundle;
}

const CHART_COLORS: Record<SentimentLabel, string> = {
  Anti: "#b91c1c",
  Neutral: "#52525b",
  Pro: "#15803d",
  News: "#1d4ed8",
};

export function DatasetExplorer({ analytics }: DatasetExplorerProps) {
  const [trendMode, setTrendMode] = useState<"pct" | "count">("pct");
  const [activeEvent, setActiveEvent] = useState<string>(analytics.events[2]?.month ?? "2016-11");
  const [termClass, setTermClass] = useState<SentimentLabel>("Anti");

  const trendData = useMemo(
    () =>
      analytics.monthly_trends.map((m) => ({
        month: m.month,
        total: m.total,
        Pro: trendMode === "pct" ? m.pcts.Pro : m.counts.Pro,
        News: trendMode === "pct" ? m.pcts.News : m.counts.News,
        Neutral: trendMode === "pct" ? m.pcts.Neutral : m.counts.Neutral,
        Anti: trendMode === "pct" ? m.pcts.Anti : m.counts.Anti,
      })),
    [analytics.monthly_trends, trendMode]
  );

  const hashtagData = useMemo(
    () =>
      analytics.hashtags.slice(0, 14).map((h) => ({
        tag: h.tag,
        Pro: h.breakdown.Pro,
        News: h.breakdown.News,
        Neutral: h.breakdown.Neutral,
        Anti: h.breakdown.Anti,
      })),
    [analytics.hashtags]
  );

  const selectedEvent = analytics.events.find((e) => e.month === activeEvent);
  const terms = analytics.distinctive_terms[termClass] ?? [];
  const audit = analytics.audit;
  const keywordList = ["hoax", "scam", "fake science", "sustainable", "renewable", "emissions"];

  return (
    <div>
      <h1 className="page-title">Dataset explorer</h1>
      <p className="page-lead">
        Descriptive statistics, monthly trends, hashtags, and class-distinctive terms computed from{" "}
        {audit.raw_rows.toLocaleString()} climate change tweets posted between April 2015 and
        February 2018.
      </p>

      <section className="section">
        <div className="section-header">
          <div>
            <h2 className="section-title">Monthly sentiment and volume</h2>
            <p className="section-desc">
              Switch between percentage share per month and stacked tweet counts.
            </p>
          </div>
          <div className="segmented" role="tablist" aria-label="Trend display mode">
            <button
              id="trend-pct-btn"
              type="button"
              className={`seg-btn ${trendMode === "pct" ? "active" : ""}`}
              onClick={() => setTrendMode("pct")}
            >
              Share (%)
            </button>
            <button
              id="trend-count-btn"
              type="button"
              className={`seg-btn ${trendMode === "count" ? "active" : ""}`}
              onClick={() => setTrendMode("count")}
            >
              Counts
            </button>
          </div>
        </div>

        <div style={{ width: "100%", height: 290 }}>
          <ResponsiveContainer>
            {trendMode === "pct" ? (
              <LineChart data={trendData} margin={{ top: 8, right: 16, left: -6, bottom: 0 }}>
                <CartesianGrid stroke="var(--border)" strokeDasharray="3 3" vertical={false} />
                <XAxis dataKey="month" tick={{ fill: "var(--ink-muted)", fontSize: 11 }} minTickGap={28} />
                <YAxis
                  domain={[0, 80]}
                  tickFormatter={(v) => `${v}%`}
                  tick={{ fill: "var(--ink-muted)", fontSize: 11 }}
                />
                <Tooltip
                  formatter={(v) => `${Number(v).toFixed(1)}%`}
                  labelStyle={{ color: "var(--ink)" }}
                  itemStyle={{ color: "var(--ink-secondary)" }}
                  contentStyle={{
                    backgroundColor: "var(--bg)",
                    border: "1px solid var(--border-strong)",
                    borderRadius: 6,
                  }}
                />
                {activeEvent && (
                  <ReferenceLine x={activeEvent} stroke="var(--ink-muted)" strokeDasharray="4 4" />
                )}
                {(["Pro", "News", "Neutral", "Anti"] as SentimentLabel[]).map((cls) => (
                  <Line
                    key={cls}
                    type="monotone"
                    dataKey={cls}
                    stroke={CHART_COLORS[cls]}
                    strokeWidth={2}
                    dot={false}
                    activeDot={{ r: 4 }}
                  />
                ))}
              </LineChart>
            ) : (
              <AreaChart data={trendData} margin={{ top: 8, right: 16, left: 6, bottom: 0 }}>
                <CartesianGrid stroke="var(--border)" strokeDasharray="3 3" vertical={false} />
                <XAxis dataKey="month" tick={{ fill: "var(--ink-muted)", fontSize: 11 }} minTickGap={28} />
                <YAxis tick={{ fill: "var(--ink-muted)", fontSize: 11 }} width={46} />
                <Tooltip
                  labelStyle={{ color: "var(--ink)" }}
                  itemStyle={{ color: "var(--ink-secondary)" }}
                  contentStyle={{
                    backgroundColor: "var(--bg)",
                    border: "1px solid var(--border-strong)",
                    borderRadius: 6,
                  }}
                />
                {activeEvent && (
                  <ReferenceLine x={activeEvent} stroke="var(--ink-muted)" strokeDasharray="4 4" />
                )}
                {(["Pro", "News", "Neutral", "Anti"] as SentimentLabel[]).map((cls) => (
                  <Area
                    key={cls}
                    type="monotone"
                    dataKey={cls}
                    stackId="1"
                    stroke={CHART_COLORS[cls]}
                    fill={CHART_COLORS[cls]}
                    fillOpacity={0.28}
                  />
                ))}
              </AreaChart>
            )}
          </ResponsiveContainer>
        </div>

        <div style={{ width: "100%", height: 118, marginTop: 10 }}>
          <ResponsiveContainer>
            <BarChart data={trendData} margin={{ top: 4, right: 16, left: 6, bottom: 0 }}>
              <XAxis dataKey="month" tick={{ fill: "var(--ink-muted)", fontSize: 10 }} minTickGap={34} />
              <YAxis tick={{ fill: "var(--ink-muted)", fontSize: 10 }} width={46} />
              <Tooltip
                formatter={(v) => [`${Number(v).toLocaleString()} tweets`, "Volume"]}
                labelStyle={{ color: "var(--ink)" }}
                itemStyle={{ color: "var(--ink-secondary)" }}
                contentStyle={{
                  backgroundColor: "var(--bg)",
                  border: "1px solid var(--border-strong)",
                  borderRadius: 6,
                }}
              />
              {activeEvent && (
                <ReferenceLine x={activeEvent} stroke="var(--ink-muted)" strokeDasharray="4 4" />
              )}
              <Bar dataKey="total" fill="var(--ink-muted)" opacity={0.55} radius={[2, 2, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="event-row" aria-label="Timeline events">
          {analytics.events.map((ev) => (
            <button
              key={ev.month}
              type="button"
              className={`event-btn ${activeEvent === ev.month ? "active" : ""}`}
              onClick={() => setActiveEvent(ev.month)}
            >
              {ev.month} {ev.label}
            </button>
          ))}
        </div>
        {selectedEvent && (
          <div className="event-detail">
            <strong>
              {selectedEvent.label} ({selectedEvent.month}):
            </strong>{" "}
            {selectedEvent.detail}
          </div>
        )}
      </section>

      <section className="section">
        <div className="section-header">
          <div>
            <h2 className="section-title">Corpus summary</h2>
            <p className="section-desc">Key counts from the preprocessing pipeline.</p>
          </div>
        </div>
        <div className="kv-grid">
          <div className="kv-item">
            <div className="kv-val">{audit.raw_rows.toLocaleString()}</div>
            <div className="kv-label">Total raw tweets</div>
          </div>
          <div className="kv-item">
            <div className="kv-val">{audit.dedup_rows.toLocaleString()}</div>
            <div className="kv-label">Unique core tweets after deduplication</div>
          </div>
          <div className="kv-item">
            <div className="kv-val">{audit.data_quality_issues.retweet_pct}%</div>
            <div className="kv-label">Retweets (RT prefix normalized)</div>
          </div>
          <div className="kv-item">
            <div className="kv-val">{(audit.url_rate_by_class.News * 100).toFixed(1)}%</div>
            <div className="kv-label">News tweets containing a URL</div>
          </div>
          <div className="kv-item">
            <div className="kv-val">{audit.conflicting_core_groups}</div>
            <div className="kv-label">Duplicate groups with mixed labels</div>
          </div>
          <div className="kv-item">
            <div className="kv-val">{audit.data_quality_issues.estimated_non_english_pct}%</div>
            <div className="kv-label">Estimated non-English share</div>
          </div>
        </div>
      </section>

      <section className="section">
        <div className="grid-2">
          <div>
            <div className="section-header">
              <div>
                <h2 className="section-title">Top hashtags</h2>
                <p className="section-desc">Lowercased counts stacked by class.</p>
              </div>
            </div>
            <div style={{ width: "100%", height: 390 }}>
              <ResponsiveContainer>
                <BarChart data={hashtagData} layout="vertical" margin={{ left: 16, right: 12 }}>
                  <XAxis type="number" tick={{ fill: "var(--ink-muted)", fontSize: 11 }} />
                  <YAxis
                    type="category"
                    dataKey="tag"
                    width={122}
                    tick={{ fill: "var(--ink)", fontSize: 11.5 }}
                  />
                  <Tooltip
                    labelStyle={{ color: "var(--ink)" }}
                    itemStyle={{ color: "var(--ink-secondary)" }}
                    contentStyle={{
                      backgroundColor: "var(--bg)",
                      border: "1px solid var(--border-strong)",
                      borderRadius: 6,
                    }}
                  />
                  {CLASS_ORDER.map((cls) => (
                    <Bar key={cls} dataKey={cls} stackId="h" fill={CHART_COLORS[cls]} />
                  ))}
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div>
            <div className="section-header">
              <div>
                <h2 className="section-title">Distinctive terms</h2>
                <p className="section-desc">Weighted log-odds z-score per sentiment class.</p>
              </div>
            </div>
            <div className="segmented" style={{ marginBottom: 14 }} role="tablist" aria-label="Select class">
              {CLASS_ORDER.map((cls) => (
                <button
                  key={cls}
                  type="button"
                  className={`seg-btn ${termClass === cls ? "active" : ""}`}
                  onClick={() => setTermClass(cls)}
                >
                  {cls}
                </button>
              ))}
            </div>
            <div style={{ width: "100%", height: 340 }}>
              <ResponsiveContainer>
                <BarChart
                  data={terms.slice(0, 12)}
                  layout="vertical"
                  margin={{ left: 8, right: 16 }}
                >
                  <XAxis type="number" tick={{ fill: "var(--ink-muted)", fontSize: 11 }} />
                  <YAxis
                    type="category"
                    dataKey="term"
                    width={92}
                    tick={{ fill: "var(--ink)", fontSize: 12 }}
                  />
                  <Tooltip
                    formatter={(v) => [`z = ${v}`, "Log-odds"]}
                    labelStyle={{ color: "var(--ink)" }}
                    itemStyle={{ color: "var(--ink-secondary)" }}
                    contentStyle={{
                      backgroundColor: "var(--bg)",
                      border: "1px solid var(--border-strong)",
                      borderRadius: 6,
                    }}
                  />
                  <Bar dataKey="z_score" fill={CHART_COLORS[termClass]} radius={[0, 3, 3, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      </section>

      <section className="section">
        <div className="section-header">
          <div>
            <h2 className="section-title">Keyword distribution by class</h2>
            <p className="section-desc">
              Share of tweets containing common climate keywords across the four classes.
            </p>
          </div>
        </div>
        <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
          {keywordList.map((term) => {
            const entry = audit.lexical_reality_check[term];
            if (!entry || entry.total === 0) return null;
            return (
              <div key={term}>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: 13.5 }}>
                  <span style={{ fontWeight: 500 }}>{term}</span>
                  <span className="mono" style={{ color: "var(--ink-muted)", fontSize: 12 }}>
                    n={entry.total.toLocaleString()}, Pro{" "}
                    {((entry.counts.Pro / entry.total) * 100).toFixed(1)}%, Anti{" "}
                    {((entry.counts.Anti / entry.total) * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="dist-bar">
                  {CLASS_ORDER.map((cls) => {
                    const w = (entry.counts[cls] / entry.total) * 100;
                    if (w <= 0) return null;
                    return (
                      <div
                        key={cls}
                        title={`${cls}: ${entry.counts[cls]} (${w.toFixed(1)}%)`}
                        style={{ width: `${w}%`, backgroundColor: CHART_COLORS[cls] }}
                      />
                    );
                  })}
                </div>
              </div>
            );
          })}
          <div className="legend-row">
            {CLASS_ORDER.map((cls) => (
              <span key={cls}>
                <span className="legend-swatch" style={{ background: CHART_COLORS[cls] }} />
                {cls}
              </span>
            ))}
          </div>
        </div>
      </section>
    </div>
  );
}
