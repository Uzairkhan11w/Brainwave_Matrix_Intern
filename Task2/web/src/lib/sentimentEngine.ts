import {
  extractCharWbNgrams,
  extractWordNgrams,
  normalizeForClassic,
} from "./textNormalize";
import type {
  ModelPrediction,
  PortableLinearModelJson,
  SentimentLabel,
} from "./types";

function decodeFloat32Base64(b64: string): Float32Array {
  const bin = atob(b64);
  const len = bin.length;
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i++) {
    bytes[i] = bin.charCodeAt(i);
  }
  return new Float32Array(bytes.buffer);
}

function buildSparseTfidf(
  ngrams: string[],
  index: Map<string, number>,
  idf: Float32Array,
  sublinear: boolean
): Map<number, number> {
  const counts = new Map<number, number>();
  for (const ng of ngrams) {
    const idx = index.get(ng);
    if (idx !== undefined) {
      counts.set(idx, (counts.get(idx) ?? 0) + 1);
    }
  }
  const vec = new Map<number, number>();
  if (counts.size === 0) return vec;

  let sqSum = 0;
  for (const [idx, cnt] of counts) {
    const tf = sublinear ? 1 + Math.log(cnt) : cnt;
    const val = tf * idf[idx];
    vec.set(idx, val);
    sqSum += val * val;
  }
  const norm = Math.sqrt(sqSum);
  if (norm > 0) {
    for (const [idx, val] of vec) {
      vec.set(idx, val / norm);
    }
  }
  return vec;
}

export class BrowserSentimentEngine {
  readonly classNames: SentimentLabel[];
  readonly classRawCodes: number[];
  readonly temperature: number;
  readonly wordRange: [number, number];
  readonly wordSublinear: boolean;
  readonly wordIndex: Map<string, number>;
  readonly wordIdf: Float32Array;
  readonly charRange: [number, number] | null;
  readonly charSublinear: boolean;
  readonly charIndex: Map<string, number> | null;
  readonly charIdf: Float32Array | null;
  readonly coef: Float32Array;
  readonly nClasses: number;
  readonly nFeatures: number;
  readonly intercept: number[];
  readonly metadata: Record<string, string | number>;

  constructor(data: PortableLinearModelJson) {
    this.classNames = data.class_names;
    this.classRawCodes = data.class_raw_codes;
    this.temperature = data.temperature || 1.0;
    this.wordRange = data.word.ngram_range;
    this.wordSublinear = data.word.sublinear_tf;
    this.wordIndex = new Map();
    data.word.terms.forEach((t, i) => this.wordIndex.set(t, i));
    this.wordIdf = decodeFloat32Base64(data.word.idf_f32_b64);

    if (data.char_wb) {
      this.charRange = data.char_wb.ngram_range;
      this.charSublinear = data.char_wb.sublinear_tf;
      this.charIndex = new Map();
      data.char_wb.terms.forEach((t, i) => this.charIndex!.set(t, i));
      this.charIdf = decodeFloat32Base64(data.char_wb.idf_f32_b64);
    } else {
      this.charRange = null;
      this.charSublinear = true;
      this.charIndex = null;
      this.charIdf = null;
    }

    this.nClasses = data.coef_shape[0];
    this.nFeatures = data.coef_shape[1];
    this.coef = decodeFloat32Base64(data.coef_f32_b64);
    this.intercept = data.intercept;
    this.metadata = data.metadata;
  }

  predict(rawText: string): ModelPrediction {
    const start = performance.now();
    const normalized = normalizeForClassic(rawText);
    const wordNgrams = extractWordNgrams(normalized, this.wordRange[0], this.wordRange[1]);
    const wVec = buildSparseTfidf(wordNgrams, this.wordIndex, this.wordIdf, this.wordSublinear);

    const logits = new Float64Array(this.nClasses);
    for (let c = 0; c < this.nClasses; c++) {
      logits[c] = this.intercept[c];
    }

    const nWord = this.wordIdf.length;
    for (const [idx, val] of wVec) {
      for (let c = 0; c < this.nClasses; c++) {
        logits[c] += this.coef[c * this.nFeatures + idx] * val;
      }
    }

    if (this.charRange && this.charIndex && this.charIdf) {
      const charNgrams = extractCharWbNgrams(normalized, this.charRange[0], this.charRange[1]);
      const cVec = buildSparseTfidf(charNgrams, this.charIndex, this.charIdf, this.charSublinear);
      for (const [idx, val] of cVec) {
        const col = nWord + idx;
        for (let c = 0; c < this.nClasses; c++) {
          logits[c] += this.coef[c * this.nFeatures + col] * val;
        }
      }
    }

    const temp = Math.max(this.temperature, 1e-6);
    let maxScaled = -Infinity;
    const scaled = new Float64Array(this.nClasses);
    for (let c = 0; c < this.nClasses; c++) {
      const s = logits[c] / temp;
      scaled[c] = s;
      if (s > maxScaled) maxScaled = s;
    }

    let sumExp = 0;
    const exps = new Float64Array(this.nClasses);
    for (let c = 0; c < this.nClasses; c++) {
      const e = Math.exp(scaled[c] - maxScaled);
      exps[c] = e;
      sumExp += e;
    }

    const probs = {} as Record<SentimentLabel, number>;
    let predIdx = 0;
    let maxProb = -1;
    let entropy = 0;

    for (let c = 0; c < this.nClasses; c++) {
      const p = exps[c] / sumExp;
      probs[this.classNames[c]] = p;
      if (p > maxProb) {
        maxProb = p;
        predIdx = c;
      }
      const clamped = Math.max(p, 1e-12);
      entropy -= p * Math.log(clamped);
    }

    const entropyNorm = entropy / Math.log(this.nClasses);
    const label = this.classNames[predIdx];

    // Exact additive word-level contribution toward the predicted class
    const tokens = normalized ? normalized.split(" ") : [];
    const tokenContribMap: Record<string, number> = {};
    if (tokens.length > 0 && wVec.size > 0) {
      const perPos = new Float64Array(tokens.length);
      for (let n = this.wordRange[0]; n <= this.wordRange[1]; n++) {
        for (let i = 0; i <= tokens.length - n; i++) {
          const ng = tokens.slice(i, i + n).join(" ");
          const idx = this.wordIndex.get(ng);
          if (idx !== undefined && wVec.has(idx)) {
            const val = wVec.get(idx)!;
            const contrib = (this.coef[predIdx * this.nFeatures + idx] * val) / temp;
            const share = contrib / n;
            for (let k = i; k < i + n; k++) {
              perPos[k] += share;
            }
          }
        }
      }
      const special = new Set(["__url__", "__user__", "__excl__", "__quest__"]);
      for (let i = 0; i < tokens.length; i++) {
        const tok = tokens[i];
        if (special.has(tok)) continue;
        tokenContribMap[tok] = (tokenContribMap[tok] ?? 0) + perPos[i];
      }
    }

    const topContributions = Object.entries(tokenContribMap)
      .filter(([, v]) => Math.abs(v) > 1e-4)
      .map(([token, contribution]) => ({ token, contribution }))
      .sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution))
      .slice(0, 10);

    return {
      label,
      labelIndex: predIdx,
      rawSentiment: this.classRawCodes[predIdx],
      confidence: maxProb,
      probabilities: probs,
      entropyNormalized: entropyNorm,
      needsReview: maxProb < 0.55 || entropyNorm > 0.8,
      normalizedText: normalized,
      topContributions,
      tokenContributionMap: tokenContribMap,
      inferenceMs: performance.now() - start,
    };
  }
}

export async function loadSentimentEngine(url = "/data/linear_tfidf.json"): Promise<BrowserSentimentEngine> {
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`Failed to load model from ${url} (${res.status})`);
  }
  const data = (await res.json()) as PortableLinearModelJson;
  return new BrowserSentimentEngine(data);
}
