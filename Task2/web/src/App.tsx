import { useEffect, useState } from "react";
import { Moon, Sun } from "lucide-react";
import { BatchAnalyzer } from "./components/BatchAnalyzer";
import { DatasetExplorer } from "./components/DatasetExplorer";
import { LiveStudio } from "./components/LiveStudio";
import { ModelLab } from "./components/ModelLab";
import { loadSentimentEngine, type BrowserSentimentEngine } from "./lib/sentimentEngine";
import type { AnalyticsBundle } from "./lib/types";

type TabId = "analyzer" | "batch" | "dataset" | "benchmarks";

const TABS: Array<{ id: TabId; label: string }> = [
  { id: "analyzer", label: "Analyzer" },
  { id: "batch", label: "Batch CSV" },
  { id: "dataset", label: "Dataset" },
  { id: "benchmarks", label: "Benchmarks" },
];

export function App() {
  const [tab, setTab] = useState<TabId>(() => {
    const h = window.location.hash.replace("#", "") as TabId;
    return TABS.some((t) => t.id === h) ? h : "analyzer";
  });
  const [theme, setTheme] = useState<"light" | "dark">(() => {
    return localStorage.getItem("climate-sentiment-theme") === "dark" ? "dark" : "light";
  });
  const [engine, setEngine] = useState<BrowserSentimentEngine | null>(null);
  const [analytics, setAnalytics] = useState<AnalyticsBundle | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("climate-sentiment-theme", theme);
  }, [theme]);

  useEffect(() => {
    let active = true;
    Promise.all([
      loadSentimentEngine("/data/linear_tfidf.json"),
      fetch("/data/analytics.json").then((r) => {
        if (!r.ok) throw new Error(`Failed to load analytics (${r.status})`);
        return r.json() as Promise<AnalyticsBundle>;
      }),
    ])
      .then(([loadedEngine, loadedAnalytics]) => {
        if (!active) return;
        setEngine(loadedEngine);
        setAnalytics(loadedAnalytics);
      })
      .catch((err) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : String(err));
      });
    return () => {
      active = false;
    };
  }, []);

  const switchTab = (next: TabId) => {
    setTab(next);
    window.history.replaceState(null, "", `#${next}`);
    window.scrollTo({ top: 0 });
  };

  return (
    <>
      <header className="site-header">
        <div className="header-inner">
          <button type="button" className="brand" onClick={() => switchTab("analyzer")}>
            Climate Sentiment
          </button>

          <nav className="nav-tabs" aria-label="Navigation">
            {TABS.map(({ id, label }) => (
              <button
                key={id}
                id={`nav-${id}`}
                type="button"
                className={`nav-tab ${tab === id ? "active" : ""}`}
                onClick={() => switchTab(id)}
              >
                {label}
              </button>
            ))}
          </nav>

          <button
            id="theme-toggle-btn"
            type="button"
            className="theme-btn"
            aria-label={`Switch to ${theme === "light" ? "dark" : "light"} mode`}
            onClick={() => setTheme((t) => (t === "light" ? "dark" : "light"))}
          >
            {theme === "light" ? <Moon size={14} /> : <Sun size={14} />}
            <span>{theme === "light" ? "Dark" : "Light"}</span>
          </button>
        </div>
      </header>

      <main className="page-container">
        {error ? (
          <div className="result-box">
            <h2 className="section-title">Failed to load model files</h2>
            <p className="section-desc">{error}</p>
          </div>
        ) : !engine || !analytics ? (
          <p className="page-lead">Loading model weights and dataset statistics...</p>
        ) : tab === "analyzer" ? (
          <LiveStudio engine={engine} analytics={analytics} />
        ) : tab === "batch" ? (
          <BatchAnalyzer engine={engine} />
        ) : tab === "dataset" ? (
          <DatasetExplorer analytics={analytics} />
        ) : (
          <ModelLab analytics={analytics} />
        )}
      </main>

      <footer className="site-footer">
        <div className="footer-inner">
          <span>Climate Change Tweet Sentiment Analysis by Uzair Javid Khan</span>
          <span className="mono">Static build for Cloudflare Pages</span>
        </div>
      </footer>
    </>
  );
}

export default App;
