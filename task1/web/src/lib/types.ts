export interface OutletSummary {
  outlet_id: string;
  outlet_type: string;
  location_type: string;
  outlet_size: string;
  establishment_year: number;
  outlet_age: number;
  sku_count: number;
  coverage_pct: number;
  total_sales: number;
  sales_share_pct: number;
  mean_sales: number;
  median_sales: number;
  mean_mrp: number;
  mean_visibility: number;
  zero_vis_count: number;
  band_sales: Record<string, number>;
  band_avg_sales: Record<string, number>;
  band_counts: Record<string, number>;
}

export interface FormatSummary {
  outlet_type: string;
  store_count: number;
  row_count: number;
  total_sales: number;
  sales_share_pct: number;
  mean_sales: number;
  median_sales: number;
  mean_visibility: number;
}

export interface CategorySummary {
  product_type: string;
  item_category: string;
  row_count: number;
  unique_skus: number;
  total_sales: number;
  sales_share_pct: number;
  mean_sales: number;
  median_sales: number;
  mean_mrp: number;
  mean_weight: number;
  mean_visibility: number;
}

export interface PriceBandSummary {
  band: string;
  row_count: number;
  row_share_pct: number;
  min_mrp: number;
  max_mrp: number;
  mean_mrp: number;
  total_sales: number;
  sales_share_pct: number;
  mean_sales: number;
}

export interface MrpBin {
  start: number;
  end: number;
  band: string;
  count: number;
  avg_sales: number;
  total_sales: number;
}

export interface ModelBenchmark {
  model: string;
  rmse: number;
  mae: number;
  medae: number;
  r2: number;
  fold_rmse_std?: number;
}

export interface PortableSalesModel {
  model_name: string;
  intercept: number;
  outlet_levels: string[];
  type_levels: string[];
  fat_levels: string[];
  coefficients: Record<string, number>;
  outlet_residual_std: Record<string, number>;
  outlet_mean_sales: Record<string, number>;
  cv_metrics: ModelBenchmark;
  outlet_meta: Record<
    string,
    {
      outlet_type: string;
      location_type: string;
      outlet_size: string;
      mean_visibility: number;
      establishment_year: number;
    }
  >;
}

export interface AnalyticsBundle {
  data: {
    reference_year: number;
    combined_rows: number;
    combined_weight_recovered: number;
    train: { rows: number; unique_skus: number; unique_outlets: number };
    test: { rows: number; unique_skus: number; unique_outlets: number } | null;
  };
  analytics: {
    kpis: {
      rows: number;
      unique_skus: number;
      unique_outlets: number;
      total_sales: number;
      mean_sales: number;
      median_sales: number;
      mean_mrp: number;
      mrp_min: number;
      mrp_max: number;
      mrp_sales_corr: number;
    };
    outlets: OutletSummary[];
    formats: FormatSummary[];
    categories: CategorySummary[];
    price_bands: PriceBandSummary[];
    mrp_bins: MrpBin[];
    correlations: {
      columns: string[];
      pearson: Record<string, Record<string, number>>;
    };
    fat_summary: Array<{
      item_category: string;
      fat_content: string;
      count: number;
      mean_sales: number;
      total_sales: number;
    }>;
  };
  modeling: {
    cv_strategy: string;
    best_model: string;
    benchmarks: ModelBenchmark[];
    shap_top: Array<{ feature: string; mean_abs_shap: number }>;
    actual_vs_predicted: Array<{
      actual: number;
      predicted: number;
      outlet_id: string;
      outlet_type: string;
      mrp: number;
    }>;
    outlet_residual_std: Record<string, number>;
  };
  model: PortableSalesModel;
}

export interface CatalogRow {
  pid: string;
  weight: number;
  fat: string;
  vis: number;
  type: string;
  cat: string;
  mrp: number;
  band: string;
  oid: string;
  year: number;
  size: string;
  tier: string;
  otype: string;
  sales: number;
}

export type TabId = "overview" | "stores" | "catalog" | "forecast" | "batch";
