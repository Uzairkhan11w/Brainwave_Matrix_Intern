import { normalizeForTransformer } from "./textNormalize";
import { CLASS_ORDER, type ModelPrediction, type SentimentLabel } from "./types";

export const DEFAULT_HF_MODEL_ID =
  (import.meta.env.VITE_HF_MODEL_ID as string | undefined) || "uzrkhn/climate-sentiment-roberta";

export const DEFAULT_ROBERTA_TEMPERATURE = 1.7644;

export interface DownloadProgress {
  file: string;
  progress: number;
  status: string;
}

type TokenizerLike = {
  (text: string, options?: { truncation?: boolean; max_length?: number }): Promise<Record<string, unknown>>;
};

type ModelLike = {
  (inputs: Record<string, unknown>): Promise<{ logits: { data: Float32Array | number[] } }>;
};

export class BrowserTransformerEngine {
  private tokenizer: TokenizerLike;
  private model: ModelLike;
  readonly modelId: string;
  readonly temperature: number;

  constructor(
    tokenizer: TokenizerLike,
    model: ModelLike,
    modelId: string,
    temperature = DEFAULT_ROBERTA_TEMPERATURE
  ) {
    this.tokenizer = tokenizer;
    this.model = model;
    this.modelId = modelId;
    this.temperature = temperature;
  }

  async predict(rawText: string): Promise<ModelPrediction> {
    const start = performance.now();
    const normalized = normalizeForTransformer(rawText);
    if (!normalized) {
      return {
        label: "Neutral",
        labelIndex: 1,
        rawSentiment: 0,
        confidence: 0.25,
        probabilities: { Anti: 0.25, Neutral: 0.25, Pro: 0.25, News: 0.25 },
        entropyNormalized: 1,
        needsReview: true,
        normalizedText: "",
        topContributions: [],
        tokenContributionMap: {},
        inferenceMs: performance.now() - start,
      };
    }

    const inputs = await this.tokenizer(normalized, { truncation: true, max_length: 128 });
    const output = await this.model(inputs);
    const rawLogits = Array.from(output.logits.data).slice(0, CLASS_ORDER.length);

    const temp = Math.max(this.temperature, 1e-6);
    const scaled = rawLogits.map((v) => v / temp);
    const maxScaled = Math.max(...scaled);
    const exps = scaled.map((v) => Math.exp(v - maxScaled));
    const sumExp = exps.reduce((a, b) => a + b, 0);

    const probabilities = {} as Record<SentimentLabel, number>;
    let predIdx = 0;
    let maxProb = -1;
    let entropy = 0;

    CLASS_ORDER.forEach((cls, i) => {
      const p = exps[i] / sumExp;
      probabilities[cls] = p;
      if (p > maxProb) {
        maxProb = p;
        predIdx = i;
      }
      entropy -= p * Math.log(Math.max(p, 1e-12));
    });

    const entropyNorm = entropy / Math.log(CLASS_ORDER.length);
    const rawMap = [-1, 0, 1, 2];

    return {
      label: CLASS_ORDER[predIdx],
      labelIndex: predIdx,
      rawSentiment: rawMap[predIdx],
      confidence: maxProb,
      probabilities,
      entropyNormalized: entropyNorm,
      needsReview: maxProb < 0.55 || entropyNorm > 0.8,
      normalizedText: normalized,
      topContributions: [],
      tokenContributionMap: {},
      inferenceMs: performance.now() - start,
    };
  }
}

let cachedPromise: Promise<BrowserTransformerEngine> | null = null;

export function loadTransformerEngine(
  onProgress?: (p: DownloadProgress) => void,
  modelId = DEFAULT_HF_MODEL_ID
): Promise<BrowserTransformerEngine> {
  if (cachedPromise) return cachedPromise;

  cachedPromise = (async () => {
    const tf = await import("@huggingface/transformers");
    tf.env.allowLocalModels = false;
    if (tf.env.backends?.onnx?.wasm) {
      tf.env.backends.onnx.wasm.wasmPaths =
        "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.0-dev.20260914-8d85527a0/dist/";
      tf.env.backends.onnx.wasm.numThreads = 1;
    }

    const handleProgress = (info: Record<string, unknown>) => {
      if (!onProgress) return;
      const status = String(info.status ?? "loading");
      const file = String(info.file ?? "");
      const progress = typeof info.progress === "number" ? info.progress : status === "done" ? 100 : 0;
      onProgress({ file, progress, status });
    };

    const [tokenizer, model] = await Promise.all([
      tf.AutoTokenizer.from_pretrained(modelId, { progress_callback: handleProgress }),
      tf.AutoModelForSequenceClassification.from_pretrained(modelId, {
        dtype: "q8",
        device: "wasm",
        progress_callback: handleProgress,
      }),
    ]);

    let temperature = DEFAULT_ROBERTA_TEMPERATURE;
    try {
      const res = await fetch(`https://huggingface.co/${modelId}/resolve/main/eval_summary.json`);
      if (res.ok) {
        const meta = (await res.json()) as { temperature?: number };
        if (typeof meta.temperature === "number" && meta.temperature > 0) {
          temperature = meta.temperature;
        }
      }
    } catch {
      // Keep default verified temperature if metadata fetch is blocked
    }

    return new BrowserTransformerEngine(
      tokenizer as unknown as TokenizerLike,
      model as unknown as ModelLike,
      modelId,
      temperature
    );
  })().catch((err) => {
    cachedPromise = null;
    throw err;
  });

  return cachedPromise;
}
