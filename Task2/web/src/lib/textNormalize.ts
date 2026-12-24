/**
 * Mirrors `Task2/src/climate_sentiment/text.py` verbatim so browser predictions
 * match Python predictions without train-serve skew.
 */

const CONTRACTIONS: Record<string, string> = {
  "can't": "can not",
  cannot: "can not",
  "won't": "will not",
  "shan't": "shall not",
  "don't": "do not",
  "doesn't": "does not",
  "didn't": "did not",
  "isn't": "is not",
  "aren't": "are not",
  "wasn't": "was not",
  "weren't": "were not",
  "haven't": "have not",
  "hasn't": "has not",
  "hadn't": "had not",
  "wouldn't": "would not",
  "couldn't": "could not",
  "shouldn't": "should not",
  "mustn't": "must not",
  "ain't": "is not",
  "it's": "it is",
  "that's": "that is",
  "there's": "there is",
  "here's": "here is",
  "what's": "what is",
  "who's": "who is",
  "he's": "he is",
  "she's": "she is",
  "we're": "we are",
  "they're": "they are",
  "you're": "you are",
  "i'm": "i am",
  "we've": "we have",
  "they've": "they have",
  "you've": "you have",
  "i've": "i have",
  "we'll": "we will",
  "they'll": "they will",
  "you'll": "you will",
  "i'll": "i will",
  "let's": "let us",
  "y'all": "you all",
  im: "i am",
  dont: "do not",
  doesnt: "does not",
  didnt: "did not",
  isnt: "is not",
  arent: "are not",
  wasnt: "was not",
  werent: "were not",
  cant: "can not",
  wont: "will not",
  shouldnt: "should not",
  wouldnt: "would not",
  couldnt: "could not",
  havent: "have not",
  hasnt: "has not",
};

const CONTRACTION_KEYS = Object.keys(CONTRACTIONS).sort((a, b) => b.length - a.length);
const CONTRACTION_RE = new RegExp(
  `\\b(${CONTRACTION_KEYS.map((k) => k.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|")})\\b`,
  "gi"
);

const RT_PREFIX_RE = /^\s*RT\s+@\w+:?\s*/i;
const LEADING_RT_RE = /^\s*rt\s+/i;
const URL_RE = /(?:https?:\/\/\S+|www\.\S+|\bhtt[ps]*(?:…|\.{2,})|\bhttps?:?(?:…|\.{2,}))/gi;
const MENTION_RE = /(?<!\w)@[A-Za-z0-9_]+/g;
const HASHTAG_RE = /#([A-Za-z0-9_]+)/g;
const CAMEL_1_RE = /([a-z0-9])([A-Z])/g;
const CAMEL_2_RE = /([A-Z]+)([A-Z][a-z])/g;
const ELLIPSIS_RE = /(?:…|\.{3,})/g;
const MULTI_SPACE_RE = /\s+/g;
const CONTROL_RE = /[\u200b-\u200f\u202a-\u202e\ufeff]/g;
const NON_TOKEN_RE = /[^a-z0-9_ ]+/g;
const ELONGATED_RE = /([a-z])\1{2,}/g;
const CLASSIC_TOKEN_RE = /[a-z0-9_]{2,}/g;

function decodeHtmlEntities(input: string): string {
  return input
    .replace(/&amp;/gi, "&")
    .replace(/&lt;/gi, "<")
    .replace(/&gt;/gi, ">")
    .replace(/&quot;/gi, '"')
    .replace(/&#39;|&apos;/gi, "'")
    .replace(/&#(\d+);/g, (_, num) => {
      const code = Number.parseInt(num, 10);
      return Number.isFinite(code) ? String.fromCodePoint(code) : "";
    })
    .replace(/&#x([0-9a-f]+);/gi, (_, hex) => {
      const code = Number.parseInt(hex, 16);
      return Number.isFinite(code) ? String.fromCodePoint(code) : "";
    });
}

export function splitHashtag(tag: string): string {
  let s = tag.replace(/_/g, " ");
  s = s.replace(CAMEL_2_RE, "$1 $2");
  s = s.replace(CAMEL_1_RE, "$1 $2");
  return s.trim();
}

export function repairText(raw: string): string {
  let text = (raw ?? "").replace(/\$[qQ]\$/g, "'");
  text = decodeHtmlEntities(text);
  text = text.normalize("NFKC");
  text = text.replace(CONTROL_RE, "");
  text = text
    .replace(/\u2018/g, "'")
    .replace(/\u2019/g, "'")
    .replace(/\u201c/g, '"')
    .replace(/\u201d/g, '"')
    .replace(/\u2013/g, "-")
    .replace(/\u2014/g, "-");
  text = text.replace(/â€[\u0080-\u00ff\ue000-\uf8ff]?/g, '"');
  text = text.replace(/[\ue000-\uf8ff]/g, "");
  text = text.replace(/\ufffd/g, " ");
  return text.replace(MULTI_SPACE_RE, " ").trim();
}

export function normalizeForClassic(raw: string): string {
  let text = repairText(raw);
  text = text.replace(RT_PREFIX_RE, "");
  text = text.replace(LEADING_RT_RE, "");
  text = text.replace(URL_RE, " __url__ ");
  text = text.replace(MENTION_RE, " __user__ ");
  text = text.replace(HASHTAG_RE, (_, tag: string) => ` ${splitHashtag(tag)} `);
  text = text.replace(/&/g, " ");
  text = text.replace(ELLIPSIS_RE, " ");
  text = text.replace(/!+/g, " __excl__ ");
  text = text.replace(/\?+/g, " __quest__ ");
  text = text.replace(CONTRACTION_RE, (m) => CONTRACTIONS[m.toLowerCase()] ?? m);
  text = text.toLowerCase();
  text = text.normalize("NFKD").replace(/[\u0300-\u036f]/g, "");
  text = text.replace(/'/g, "");
  text = text.replace(NON_TOKEN_RE, " ");
  text = text.replace(ELONGATED_RE, "$1$1");
  const matches = text.match(CLASSIC_TOKEN_RE) ?? [];
  return matches.filter((tok) => tok !== "rt" && tok !== "amp").join(" ");
}

export function normalizeForTransformer(raw: string): string {
  let text = repairText(raw);
  text = text.replace(RT_PREFIX_RE, "");
  text = text.replace(URL_RE, "http");
  text = text.replace(MENTION_RE, "@user");
  return text.replace(MULTI_SPACE_RE, " ").trim();
}

export function extractWordNgrams(normalizedText: string, minN: number, maxN: number): string[] {
  const tokens = normalizedText ? normalizedText.split(" ") : [];
  const out: string[] = [];
  for (let n = minN; n <= maxN; n++) {
    for (let i = 0; i <= tokens.length - n; i++) {
      out.push(tokens.slice(i, i + n).join(" "));
    }
  }
  return out;
}

export function extractCharWbNgrams(normalizedText: string, minN: number, maxN: number): string[] {
  const tokens = normalizedText ? normalizedText.split(" ") : [];
  const out: string[] = [];
  for (const tok of tokens) {
    const padded = ` ${tok} `;
    const len = padded.length;
    for (let n = minN; n <= maxN; n++) {
      if (n > len) continue;
      for (let i = 0; i <= len - n; i++) {
        out.push(padded.slice(i, i + n));
      }
    }
  }
  return out;
}

export function normalizeDisplayWord(word: string): string[] {
  const cleaned = normalizeForClassic(word);
  return cleaned ? cleaned.split(" ").filter((t) => !t.startsWith("__")) : [];
}
