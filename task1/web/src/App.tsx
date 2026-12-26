import { useEffect, useState } from "react";
import { Moon, Sun } from "lucide-react";
import { BatchCsvView } from "./components/BatchCsvView";
import { CatalogView } from "./components/CatalogView";
import { ForecastView } from "./components/ForecastView";
import { OverviewView } from "./components/OverviewView";
import { StoresView } from "./components/StoresView";
import { hydrateCatalog } from "./lib/salesEngine";
import type { AnalyticsBundle, CatalogRow, TabId } from "./lib/types";

const NAV_TABS: Array<{ id: TabId; label: string }> = [
  { id: "overview", label: "Overview" },
  { id: "stores", label: "Stores" },
  { id: "catalog", label: "Catalog" },
  { id: "forecast", label: "Forecast" },
  { id: "batch", label: "Batch CSV" },
];

export function App() {
  const [tab, setTab] = useState<TabId>("overview");
  const [selectedStore, setSelectedStore] = useState<string | undefined>(undefined);
  const [theme, setTheme] = useState<"light" | "dark">("light");
  const [bundle, setBundle] = useState<AnalyticsBundle | null>(null);
  const [catalog, setCatalog] = useState<CatalogRow[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);

  useEffect(() => {
    let alive = true;
    Promise.all([
      fetch("/data/analytics.json").then((r) => {
        if (!r.ok) throw new Error(`Failed to load analytics (${r.status})`);
        return r.json() as Promise<AnalyticsBundle>;
      }),
      fetch("/data/catalog.json").then((r) => {
        if (!r.ok) throw new Error(`Failed to load catalog (${r.status})`);
        return r.json() as Promise<{ rows: Array<(string | number)[]> }>;
      }),
    ])
      .then(([b, c]) => {
        if (!alive) return;
        setBundle(b);
        setCatalog(hydrateCatalog(c.rows));
      })
      .catch((err: unknown) => {
        if (!alive) return;
        setError(err instanceof Error ? err.message : "Failed to load data.");
      });
    return () => {
      alive = false;
    };
  }, []);

  const switchTab = (next: TabId) => {
    setTab(next);
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  const openStore = (outletId: string) => {
    setSelectedStore(outletId);
    switchTab("stores");
  };

  if (error) {
    return (
      <div className="loading">
        <div>{error}</div>
      </div>
    );
  }

  if (!bundle) {
    return (
      <div className="loading">
        <div>Loading sales data…</div>
      </div>
    );
  }

  return (
    <div className="shell">
      <header className="header">
        <div className="header-inner">
          <button className="brand-btn" onClick={() => switchTab("overview")}>
            <span className="brand-dot" />
            <span className="brand-title">Retail Sales &amp; Shelf Analytics</span>
          </button>

          <nav className="tabs" aria-label="Views">
            {NAV_TABS.map((t) => (
              <button
                key={t.id}
                id={`tab-${t.id}`}
                className={`tab ${tab === t.id ? "active" : ""}`}
                onClick={() => switchTab(t.id)}
              >
                {t.label}
              </button>
            ))}
          </nav>

          <button
            id="theme-toggle"
            className="theme-btn"
            aria-label="Toggle color theme"
            onClick={() => setTheme((t) => (t === "light" ? "dark" : "light"))}
          >
            {theme === "light" ? <Moon size={14} /> : <Sun size={14} />}
          </button>
        </div>
      </header>

      <main className="container">
        {tab === "overview" ? <OverviewView bundle={bundle} onSelectStore={openStore} /> : null}
        {tab === "stores" ? <StoresView bundle={bundle} catalog={catalog} initialStore={selectedStore} /> : null}
        {tab === "catalog" ? <CatalogView bundle={bundle} catalog={catalog} /> : null}
        {tab === "forecast" ? <ForecastView bundle={bundle} /> : null}
        {tab === "batch" ? <BatchCsvView bundle={bundle} /> : null}
      </main>

      <footer className="footer">
        <div className="footer-inner">
          <span>Retail Sales &amp; Shelf Analytics · Brainwave Matrix Solutions</span>
          <span className="mono">
            {bundle.analytics.kpis.rows.toLocaleString()} training rows ·{" "}
            {bundle.data.test?.rows.toLocaleString() ?? 0} holdout rows
          </span>
        </div>
      </footer>
    </div>
  );
}

export default App;
