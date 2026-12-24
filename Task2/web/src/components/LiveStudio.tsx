import { useEffect, useMemo, useState } from "react";
import { ChevronDown, ChevronUp } from "lucide-react";
import type { BrowserSentimentEngine } from "../lib/sentimentEngine";
import { normalizeDisplayWord } from "../lib/textNormalize";
import {
  DEFAULT_HF_MODEL_ID,
  loadTransformerEngine,
  type BrowserTransformerEngine,
  type DownloadProgress,
} from "../lib/transformerEngine";
import {
  CLASS_ORDER,
  type AnalyticsBundle,
  type ModelPrediction,
  type SentimentLabel,
} from "../lib/types";

interface LiveStudioProps {
  engine: BrowserSentimentEngine;
  analytics: AnalyticsBundle;
}

const DEFAULT_TEXT =
  "Imagine still calling climate change a hoax when record heatwaves and solar milestones happen every year.";

function classVar(label: SentimentLabel): string {
  return `var(--${label.toLowerCase()})`;
}

export function LiveStudio({ engine, analytics }: LiveStudioProps) {
  const [text, setText] = useState(DEFAULT_TEXT);
  const [showNormalized, setShowNormalized] = useState(false);
  const [mode, setMode] = useState<"classic" | "roberta">("classic");

  const [robertaEngine, setRobertaEngine] = useState<BrowserTransformerEngine | null>(null);
  const [robertaLoading, setRobertaLoading] = useState(false);
  const [robertaError, setRobertaError] = useState<string | null>(null);
  const [robertaProgress, setRobertaProgress] = useState<DownloadProgress | null>(null);
  const [robertaResult, setRobertaResult] = useState<ModelPrediction | null>(null);
  const [robertaRunning, setRobertaRunning] = useState(false);

  const classicResult = useMemo(() => engine.predict(text), [engine, text]);
  const webModel = analytics.metrics.models.logreg_word_char_calibrated;
  const robertaMeta = analytics.metrics.models.twitter_roberta_base;

  // Debounced RoBERTa inference when loaded & selected
  useEffect(() => {
    if (mode !== "roberta" || !robertaEngine) return;
    let cancelled = false;
    setRobertaRunning(true);
    const timer = window.setTimeout(() => {
      robertaEngine
        .predict(text)
        .then((pred) => {
          if (!cancelled) {
            setRobertaResult(pred);
            setRobertaRunning(false);
          }
        })
        .catch((err) => {
          if (!cancelled) {
            setRobertaError(err instanceof Error ? err.message : String(err));
            setRobertaRunning(false);
          }
        });
    }, 180);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [mode, robertaEngine, text]);

  const handleLoadRoberta = () => {
    if (robertaEngine || robertaLoading) return;
    setRobertaLoading(true);
    setRobertaError(null);
    loadTransformerEngine((p) => setRobertaProgress(p))
      .then((loaded) => {
        setRobertaEngine(loaded);
        setRobertaLoading(false);
        setRobertaProgress(null);
      })
      .catch((err) => {
        setRobertaError(err instanceof Error ? err.message : String(err));
        setRobertaLoading(false);
      });
  };

  const activeResult = mode === "roberta" && robertaResult ? robertaResult : classicResult;

  const maxAbsContrib = useMemo(() => {
    const vals = Object.values(classicResult.tokenContributionMap).map(Math.abs);
    return vals.length ? Math.max(...vals, 0.05) : 0.05;
  }, [classicResult.tokenContributionMap]);

  const highlightedSpans = useMemo(() => {
    if (!text.trim()) return [];
    return text.split(/(\s+)/).map((part, idx) => {
      if (/^\s+$/.test(part)) return { key: idx, text: part, score: 0, isWord: false };
      const normParts = normalizeDisplayWord(part);
      let score = 0;
      for (const np of normParts) {
        score += classicResult.tokenContributionMap[np] ?? 0;
      }
      return { key: idx, text: part, score, isWord: true };
    });
  }, [text, classicResult.tokenContributionMap]);

  return (
    <div>
      <h1 className="page-title">Climate change tweet sentiment</h1>
      <p className="page-lead">
        Classify text into Anti, Neutral, Pro, or News locally in your browser. Start instantly with
        calibrated TF-IDF, or load the fine-tuned Twitter-RoBERTa ONNX model on demand.
      </p>

      <div className="analyzer-grid">
        <div>
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 12, marginBottom: 14, flexWrap: "wrap" }}>
            <div className="segmented" role="tablist" aria-label="Model selection">
              <button
                id="model-classic-btn"
                type="button"
                role="tab"
                aria-selected={mode === "classic"}
                className={`seg-btn ${mode === "classic" ? "active" : ""}`}
                onClick={() => setMode("classic")}
              >
                Fast TF-IDF (71.4%)
              </button>
              <button
                id="model-roberta-btn"
                type="button"
                role="tab"
                aria-selected={mode === "roberta"}
                className={`seg-btn ${mode === "roberta" ? "active" : ""}`}
                onClick={() => setMode("roberta")}
              >
                RoBERTa (77.4%)
              </button>
            </div>
            {mode === "roberta" && robertaEngine && (
              <span className="mono" style={{ fontSize: 12, color: "var(--ink-muted)" }}>
                {robertaRunning ? "Scoring..." : `Loaded from ${robertaEngine.modelId}`}
              </span>
            )}
          </div>

          {mode === "roberta" && !robertaEngine && (
            <div
              style={{
                border: "1px solid var(--border-strong)",
                borderRadius: 6,
                background: "var(--bg-muted)",
                padding: "14px 16px",
                marginBottom: 14,
                fontSize: 13.5,
              }}
            >
              <div style={{ fontWeight: 600, marginBottom: 4 }}>
                Optional browser download (119.7 MB, cached locally)
              </div>
              <p style={{ margin: "0 0 12px", color: "var(--ink-secondary)" }}>
                Downloads quantized INT8 weights from{" "}
                <code>{DEFAULT_HF_MODEL_ID}</code> on Hugging Face and caches them in your browser
                for future visits.
              </p>
              {robertaLoading ? (
                <div>
                  <div className="prob-track" style={{ height: 8, marginBottom: 6 }}>
                    <div
                      className="prob-fill"
                      style={{
                        width: `${Math.max(robertaProgress?.progress ?? 4, 4)}%`,
                        backgroundColor: "var(--news)",
                      }}
                    />
                  </div>
                  <div className="mono" style={{ fontSize: 11.5, color: "var(--ink-muted)" }}>
                    {robertaProgress?.file
                      ? `${robertaProgress.file} (${Math.round(robertaProgress.progress)}%)`
                      : "Initializing ONNX Runtime..."}
                  </div>
                </div>
              ) : (
                <button
                  id="load-roberta-btn"
                  type="button"
                  className="btn-primary"
                  onClick={handleLoadRoberta}
                >
                  Load RoBERTa model
                </button>
              )}
              {robertaError && (
                <p style={{ color: "var(--anti)", fontSize: 12.5, margin: "10px 0 0" }}>
                  Could not load model: {robertaError}
                </p>
              )}
            </div>
          )}

          <label htmlFor="tweet-input" className="field-label">
            Input text
          </label>
          <textarea
            id="tweet-input"
            className="tweet-textarea"
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder="Paste a tweet or headline about climate change..."
            maxLength={500}
          />
          <div className="composer-meta">
            <span className="mono">
              {text.length}/500 characters, {activeResult.inferenceMs.toFixed(1)} ms
            </span>
            <button
              id="clear-tweet-btn"
              type="button"
              className="link-btn"
              onClick={() => setText("")}
            >
              Clear
            </button>
          </div>

          <div className="sample-strip" aria-label="Example inputs">
            {analytics.sample_prompts.map((sample) => (
              <button
                key={sample.tag}
                type="button"
                className="sample-btn"
                onClick={() => setText(sample.text)}
              >
                {sample.tag}
              </button>
            ))}
          </div>

          <div className="attribution-block">
            <div className="sub-label">
              <span>Word contributions (TF-IDF linear attribution)</span>
              <span style={{ fontWeight: 400, color: "var(--ink-muted)" }}>
                Tinted words push toward {classicResult.label}; dotted underlines pull away
              </span>
            </div>
            <div className="highlighted-text">
              {text.trim() ? (
                highlightedSpans.map((sp) => {
                  if (!sp.isWord || Math.abs(sp.score) < 0.04) {
                    return <span key={sp.key}>{sp.text}</span>;
                  }
                  const strength = Math.min(Math.abs(sp.score) / maxAbsContrib, 1);
                  const alpha = Math.round((0.12 + strength * 0.3) * 100);
                  const base = sp.score > 0 ? classVar(classicResult.label) : "var(--neutral)";
                  return (
                    <span
                      key={sp.key}
                      className="token-hl"
                      title={`${sp.score >= 0 ? "+" : ""}${sp.score.toFixed(3)} contribution`}
                      style={{
                        backgroundColor: `color-mix(in srgb, ${base} ${alpha}%, transparent)`,
                        textDecoration: sp.score < -0.1 ? "underline dotted var(--ink-muted)" : undefined,
                      }}
                    >
                      {sp.text}
                    </span>
                  );
                })
              ) : (
                <span style={{ color: "var(--ink-muted)" }}>
                  Enter text above to inspect token contributions.
                </span>
              )}
            </div>
          </div>
        </div>

        <aside className="result-box" aria-live="polite" aria-label="Prediction output">
          <div style={{ fontSize: 12, color: "var(--ink-muted)", marginBottom: 8 }} className="mono">
            {mode === "roberta" && robertaResult ? "Twitter-RoBERTa (ONNX INT8)" : "Fast TF-IDF (LogReg)"}
          </div>
          <div className="result-head">
            <span className={`label-tag label-${activeResult.label}`}>{activeResult.label}</span>
            <span className="confidence-num">{(activeResult.confidence * 100).toFixed(1)}%</span>
          </div>

          <p className="section-desc">
            {analytics.class_meta.find((c) => c.name === activeResult.label)?.description}
          </p>

          {activeResult.needsReview && (
            <div className="review-note">
              Low confidence or overlapping classes (entropy{" "}
              {(activeResult.entropyNormalized * 100).toFixed(0)}%). Review manually if needed.
            </div>
          )}

          <div className="prob-list">
            {CLASS_ORDER.map((cls) => {
              const p = activeResult.probabilities[cls];
              const isWinner = cls === activeResult.label;
              return (
                <div key={cls}>
                  <div className="prob-head">
                    <span style={{ fontWeight: isWinner ? 600 : 400 }}>{cls}</span>
                    <span className="mono" style={{ color: isWinner ? "var(--ink)" : "var(--ink-muted)" }}>
                      {(p * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="prob-track">
                    <div
                      className="prob-fill"
                      style={{
                        width: `${Math.max(p * 100, 0.8)}%`,
                        backgroundColor: classVar(cls),
                        opacity: isWinner ? 1 : 0.55,
                      }}
                    />
                  </div>
                </div>
              );
            })}
          </div>

          {mode === "roberta" && robertaResult && (
            <div
              style={{
                paddingTop: 12,
                marginTop: 4,
                borderTop: "1px solid var(--border)",
                fontSize: 12.5,
                color: "var(--ink-secondary)",
                display: "flex",
                justifyContent: "space-between",
              }}
            >
              <span>Fast TF-IDF comparison</span>
              <span className="mono">
                {classicResult.label} ({(classicResult.confidence * 100).toFixed(1)}%)
              </span>
            </div>
          )}

          {mode === "classic" && classicResult.topContributions.length > 0 && (
            <div>
              <div className="sub-label" style={{ marginBottom: 4 }}>
                Top terms
              </div>
              <div className="driver-list">
                {classicResult.topContributions.slice(0, 7).map((item) => (
                  <span key={item.token} className="driver-item">
                    {item.token} {item.contribution >= 0 ? "+" : ""}
                    {item.contribution.toFixed(2)}
                  </span>
                ))}
              </div>
            </div>
          )}

          <div className="norm-toggle">
            <button
              id="toggle-normalized-btn"
              type="button"
              className="link-btn"
              onClick={() => setShowNormalized((v) => !v)}
            >
              {showNormalized ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
              {showNormalized ? "Hide normalized text" : "Show normalized text"}
            </button>
            {showNormalized && (
              <div className="norm-box">
                <div>{activeResult.normalizedText || "(empty)"}</div>
                <div style={{ marginTop: 6, color: "var(--ink-muted)" }}>
                  {mode === "roberta" && robertaEngine
                    ? `model=${robertaEngine.modelId}, T=${robertaEngine.temperature.toFixed(3)}`
                    : `word(1,2) + char_wb(3,5) TF-IDF, T=${engine.temperature.toFixed(3)}, ECE=${webModel.ece.toFixed(4)}`}
                </div>
              </div>
            )}
          </div>
        </aside>
      </div>

      <div className="metrics-row">
        <div>
          <div className="metric-val">{analytics.audit.raw_rows.toLocaleString()}</div>
          <div className="metric-lbl">Tweets in corpus (2015 to 2018)</div>
        </div>
        <div>
          <div className="metric-val">{analytics.audit.dedup_rows.toLocaleString()}</div>
          <div className="metric-lbl">Unique core tweets used for evaluation</div>
        </div>
        <div>
          <div className="metric-val">
            {((robertaMeta?.accuracy ?? webModel.accuracy) * 100).toFixed(1)}%
          </div>
          <div className="metric-lbl">
            Best accuracy (RoBERTa macro-F1 {((robertaMeta?.macro_f1 ?? webModel.macro_f1) * 100).toFixed(1)}%)
          </div>
        </div>
        <div>
          <div className="metric-val">{analytics.metrics.portable_export.gzip_kb} KB</div>
          <div className="metric-lbl">Fast browser model size (gzipped)</div>
        </div>
      </div>
    </div>
  );
}
