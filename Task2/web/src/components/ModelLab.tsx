import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { CLASS_ORDER, type AnalyticsBundle } from "../lib/types";

interface ModelLabProps {
  analytics: AnalyticsBundle;
}

const MODEL_LIST: Array<{ key: string; short: string; label: string; highlight?: boolean }> = [
  { key: "twitter_roberta_base", short: "RoBERTa", label: "Twitter-RoBERTa (Fine-tuned GPU)", highlight: true },
  { key: "ensemble_classic_blend", short: "Ensemble", label: "Soft-Vote Ensemble" },
  { key: "calibrated_linear_svc", short: "LinearSVC", label: "Calibrated LinearSVC" },
  { key: "logreg_word_char_calibrated", short: "LogReg", label: "Calibrated Logistic Regression (Fast Web Model)" },
  { key: "lgbm_tuned_word_char", short: "LightGBM", label: "LightGBM (word+char TF-IDF)" },
  { key: "xgb_tuned_word_char", short: "XGBoost", label: "XGBoost (word+char TF-IDF)" },
  { key: "logreg_chronological_drift", short: "Chrono", label: "Logistic Regression (Chronological Holdout)" },
];

export function ModelLab({ analytics }: ModelLabProps) {
  const models = analytics.metrics.models;
  const webModel = models.logreg_word_char_calibrated;
  const bestModel = models.twitter_roberta_base ?? webModel;
  const bestLabel = models.twitter_roberta_base ? "Twitter-RoBERTa" : "Calibrated Logistic Regression";

  const chartData = MODEL_LIST.filter((m) => models[m.key]).map((m) => ({
    name: m.short,
    Accuracy: Number((models[m.key].accuracy * 100).toFixed(1)),
    "Macro-F1": Number((models[m.key].macro_f1 * 100).toFixed(1)),
  }));

  const cm = bestModel.confusion_matrix;

  return (
    <div>
      <h1 className="page-title">Model benchmarks</h1>
      <p className="page-lead">
        Evaluation metrics computed on deduplicated tweets ({analytics.audit.dedup_rows.toLocaleString()}{" "}
        unique core texts) with temperature scaling applied on an inner validation split.
      </p>

      <section className="section">
        <div className="section-header">
          <div>
            <h2 className="section-title">Accuracy and macro-F1</h2>
            <p className="section-desc">
              Comparison across fine-tuned Twitter-RoBERTa, linear classifiers, gradient boosted
              trees, ensemble, and chronological holdout.
            </p>
          </div>
        </div>
        <div style={{ width: "100%", height: 290 }}>
          <ResponsiveContainer>
            <BarChart data={chartData} margin={{ top: 8, right: 16, left: -8, bottom: 0 }}>
              <CartesianGrid stroke="var(--border)" strokeDasharray="3 3" vertical={false} />
              <XAxis dataKey="name" tick={{ fill: "var(--ink)", fontSize: 12 }} />
              <YAxis
                domain={[45, 85]}
                ticks={[45, 55, 65, 75, 85]}
                tickFormatter={(v) => `${v}%`}
                tick={{ fill: "var(--ink-muted)", fontSize: 11 }}
              />
              <Tooltip
                formatter={(v) => `${v}%`}
                labelStyle={{ color: "var(--ink)" }}
                itemStyle={{ color: "var(--ink-secondary)" }}
                contentStyle={{
                  backgroundColor: "var(--bg)",
                  border: "1px solid var(--border-strong)",
                  borderRadius: 6,
                }}
              />
              <Legend
                wrapperStyle={{ fontSize: 12.5 }}
                formatter={(val) => <span style={{ color: "var(--ink-secondary)" }}>{val}</span>}
              />
              <Bar dataKey="Accuracy" fill="var(--news)" radius={[3, 3, 0, 0]} />
              <Bar dataKey="Macro-F1" fill="var(--pro)" radius={[3, 3, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>

      <section className="section">
        <div className="section-header">
          <div>
            <h2 className="section-title">Metrics table</h2>
            <p className="section-desc">
              ECE measures probability calibration (lower is better). Fast browser LogReg uses{" "}
              <code>T={webModel.temperature?.toFixed(3)}</code> (ECE{" "}
              <code>{webModel.ece.toFixed(4)}</code>); Twitter-RoBERTa uses{" "}
              <code>T={bestModel.temperature?.toFixed(3)}</code>.
            </p>
          </div>
        </div>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Model</th>
                <th>Split</th>
                <th className="num">Accuracy</th>
                <th className="num">Balanced Acc</th>
                <th className="num">Macro-F1</th>
                <th className="num">Weighted-F1</th>
                <th className="num">ECE</th>
              </tr>
            </thead>
            <tbody>
              {MODEL_LIST.filter((m) => models[m.key]).map((m) => {
                const ev = models[m.key];
                return (
                  <tr key={m.key} className={m.highlight ? "row-selected" : undefined}>
                    <td style={{ fontWeight: m.highlight ? 600 : 400 }}>{m.label}</td>
                    <td className="mono" style={{ fontSize: 12, color: "var(--ink-secondary)" }}>
                      {ev.split}
                    </td>
                    <td className="num mono">{(ev.accuracy * 100).toFixed(2)}%</td>
                    <td className="num mono">{(ev.balanced_accuracy * 100).toFixed(2)}%</td>
                    <td className="num mono" style={{ fontWeight: m.highlight ? 600 : 400 }}>
                      {(ev.macro_f1 * 100).toFixed(2)}%
                    </td>
                    <td className="num mono">{(ev.weighted_f1 * 100).toFixed(2)}%</td>
                    <td className="num mono">{ev.ece.toFixed(4)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      <section className="section">
        <div className="grid-2">
          <div>
            <div className="section-header">
              <div>
                <h2 className="section-title">Per-class metrics</h2>
                <p className="section-desc">{bestLabel} on held-out test split.</p>
              </div>
            </div>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Class</th>
                    <th className="num">Precision</th>
                    <th className="num">Recall</th>
                    <th className="num">F1</th>
                    <th className="num">Support</th>
                  </tr>
                </thead>
                <tbody>
                  {CLASS_ORDER.map((cls) => {
                    const pc = bestModel.per_class[cls];
                    return (
                      <tr key={cls}>
                        <td>
                          <span className={`label-tag label-${cls}`}>{cls}</span>
                        </td>
                        <td className="num mono">{(pc.precision * 100).toFixed(1)}%</td>
                        <td className="num mono">{(pc.recall * 100).toFixed(1)}%</td>
                        <td className="num mono">{(pc.f1 * 100).toFixed(1)}%</td>
                        <td className="num mono">{pc.support.toLocaleString()}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          <div>
            <div className="section-header">
              <div>
                <h2 className="section-title">Confusion matrix</h2>
                <p className="section-desc">Rows are true labels; columns are predictions.</p>
              </div>
            </div>
            <div className="cm-grid">
              <div className="cm-head" />
              {CLASS_ORDER.map((c) => (
                <div key={c} className="cm-head">{c}</div>
              ))}
              {CLASS_ORDER.map((rowName, i) => {
                const rowSum = Math.max(cm[i].reduce((a, b) => a + b, 0), 1);
                return (
                  <div key={rowName} style={{ display: "contents" }}>
                    <div className="cm-row-label">{rowName}</div>
                    {CLASS_ORDER.map((colName, j) => {
                      const cnt = cm[i][j];
                      const pct = (cnt / rowSum) * 100;
                      const alpha = Math.round(Math.min(pct, 100) * 0.45);
                      const tint = i === j ? "var(--pro)" : "var(--anti)";
                      return (
                        <div
                          key={colName}
                          className="cm-cell"
                          style={{
                            backgroundColor:
                              pct > 1
                                ? `color-mix(in srgb, ${tint} ${alpha}%, var(--bg))`
                                : "var(--bg)",
                          }}
                        >
                          <div className="cm-pct">{pct.toFixed(1)}%</div>
                          <div className="cm-cnt">{cnt}</div>
                        </div>
                      );
                    })}
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      </section>

      {webModel.slices && (
        <section className="section">
          <div className="section-header">
            <div>
              <h2 className="section-title">Slice evaluation</h2>
              <p className="section-desc">
                Performance broken down by text characteristics in the test set.
              </p>
            </div>
          </div>
          <div className="kv-grid">
            {Object.entries(webModel.slices).map(([sliceName, s]) => (
              <div key={sliceName} className="kv-item">
                <div className="kv-val">{(s.macro_f1 * 100).toFixed(1)}% F1</div>
                <div className="kv-label">
                  {sliceName.replaceAll("_", " ")} (n={s.n}, acc {(s.accuracy * 100).toFixed(1)}%)
                </div>
              </div>
            ))}
          </div>
        </section>
      )}

      <section className="section">
        <div className="grid-2">
          <div>
            <div className="section-header">
              <div>
                <h2 className="section-title">Sample misclassifications</h2>
                <p className="section-desc">High-confidence errors from the held-out test split.</p>
              </div>
            </div>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Text</th>
                    <th>True / Pred</th>
                  </tr>
                </thead>
                <tbody>
                  {analytics.metrics.error_examples.slice(0, 6).map((ex, i) => (
                    <tr key={i}>
                      <td style={{ fontSize: 13 }}>{ex.text}</td>
                      <td className="mono" style={{ fontSize: 11.5, whiteSpace: "nowrap" }}>
                        {ex.true_label} / {ex.pred_label}
                        <div style={{ color: "var(--ink-muted)" }}>
                          {(ex.confidence * 100).toFixed(0)}%
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div>
            <div className="section-header">
              <div>
                <h2 className="section-title">Annotator disagreements</h2>
                <p className="section-desc">Repeated tweets assigned multiple labels.</p>
              </div>
            </div>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Text</th>
                    <th>Votes</th>
                  </tr>
                </thead>
                <tbody>
                  {analytics.audit.top_conflicts.slice(0, 6).map((cf, i) => (
                    <tr key={i}>
                      <td style={{ fontSize: 13 }}>{cf.sample_text}</td>
                      <td className="mono" style={{ fontSize: 11.5, whiteSpace: "nowrap" }}>
                        {Object.entries(cf.label_counts)
                          .map(([k, v]) => `${k}: ${v}`)
                          .join(", ")}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
