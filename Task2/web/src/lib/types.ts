export type SentimentLabel = "Anti" | "Neutral" | "Pro" | "News";

export interface ModelPrediction {
  label: SentimentLabel;
  labelIndex: number;
  rawSentiment: number;
  confidence: number;
  probabilities: Record<SentimentLabel, number>;
  entropyNormalized: number;
  needsReview: boolean;
  normalizedText: string;
  topContributions: Array<{ token: string; contribution: number }>;
  tokenContributionMap: Record<string, number>;
  inferenceMs: number;
}

export interface PortableLinearModelJson {
  schema_version: number;
  class_names: SentimentLabel[];
  class_raw_codes: number[];
  class_descriptions: Record<SentimentLabel, string>;
  temperature: number;
  word: {
    ngram_range: [number, number];
    sublinear_tf: boolean;
    terms: string[];
    idf_f32_b64: string;
  };
  char_wb: {
    ngram_range: [number, number];
    sublinear_tf: boolean;
    terms: string[];
    idf_f32_b64: string;
  } | null;
  coef_shape: [number, number];
  coef_f32_b64: string;
  intercept: number[];
  metadata: Record<string, string | number>;
}

export interface ClassMetrics {
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

export interface ModelEval {
  accuracy: number;
  balanced_accuracy: number;
  macro_f1: number;
  weighted_f1: number;
  log_loss: number;
  ece: number;
  ece_before_temperature_scaling?: number;
  temperature?: number;
  split: string;
  train_seconds?: number;
  note?: string;
  best_iteration?: number;
  test_date_range?: { min: string; max: string };
  per_class: Record<SentimentLabel, ClassMetrics>;
  confusion_matrix: number[][];
  slices?: Record<string, { n: number; accuracy: number; macro_f1: number }>;
}

export interface AnalyticsBundle {
  audit: {
    raw_csv_sha256: string;
    raw_rows: number;
    dedup_rows: number;
    duplicates_collapsed: number;
    duplicate_pct: number;
    exact_raw_duplicates: number;
    conflicting_core_groups: number;
    date_range: { min_utc: string; max_utc: string };
    data_quality_issues: {
      retweets: number;
      retweet_pct: number;
      with_urls: number;
      url_pct: number;
      with_mojibake: number;
      mojibake_pct: number;
      with_corrupt_apostrophe_q: number;
      with_html_entities: number;
      estimated_non_english_pct: number;
      non_english_sample_checked: number;
    };
    split_leakage_audit: {
      random_split_test_size: number;
      random_split_leaked_rows: number;
      random_split_leakage_pct: number;
      group_split_test_size: number;
      group_split_leaked_rows: number;
      group_split_leakage_pct: number;
    };
    raw_class_counts: Record<SentimentLabel, number>;
    dedup_class_counts: Record<SentimentLabel, number>;
    imbalance_ratio_pro_to_anti_raw: number;
    imbalance_ratio_pro_to_anti_dedup: number;
    retweet_rate_by_class: Record<SentimentLabel, number>;
    url_rate_by_class: Record<SentimentLabel, number>;
    lexical_reality_check: Record<string, { total: number; counts: Record<SentimentLabel, number> }>;
    top_conflicts: Array<{
      core_text: string;
      n_tweets: number;
      label_counts: Record<string, number>;
      sample_text: string;
    }>;
  };
  monthly_trends: Array<{
    month: string;
    total: number;
    counts: Record<SentimentLabel, number>;
    pcts: Record<SentimentLabel, number>;
  }>;
  events: Array<{ month: string; label: string; detail: string }>;
  hashtags: Array<{
    tag: string;
    count: number;
    breakdown: Record<SentimentLabel, number>;
    dominant: SentimentLabel;
  }>;
  distinctive_terms: Record<
    SentimentLabel,
    Array<{
      term: string;
      z_score: number;
      class_count: number;
      corpus_count: number;
      class_share: number;
    }>
  >;
  metrics: {
    models: Record<string, ModelEval>;
    error_examples: Array<{
      text: string;
      true_label: SentimentLabel;
      pred_label: SentimentLabel;
      confidence: number;
      date: string;
    }>;
    portable_export: {
      path: string;
      raw_kb: number;
      gzip_kb: number;
      n_word_features: number;
      n_char_features: number;
    };
  };
  class_meta: Array<{ name: SentimentLabel; color: string; description: string }>;
  sample_prompts: Array<{ tag: string; text: string }>;
}

export const CLASS_ORDER: SentimentLabel[] = ["Anti", "Neutral", "Pro", "News"];

export const CLASS_COLORS_LIGHT: Record<SentimentLabel, string> = {
  Anti: "#C24A32",
  Neutral: "#7A7263",
  Pro: "#1E5C45",
  News: "#2B5B84",
};
