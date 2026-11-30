const WORD = /[A-Za-z][A-Za-z'-]*/g;
const NUMBER = /\d+(?:[.,]\d+)*%?/g;

function splitSentences(text: string): string[] {
  return text
    .split(/(?<=[.!?])\s+(?=[A-Z0-9(\[])/)
    .map((part) => part.trim())
    .filter(Boolean);
}

function syllables(word: string): number {
  const clean = word.toLowerCase().replace(/[^a-z]/g, "");
  if (!clean) return 0;
  if (clean.length <= 3) return 1;
  const trimmed = clean.replace(/(?:[^laeiouy]es|[^laeiouy]ed|[^laeiouy]e)$/, "").replace(/^y/, "");
  return Math.max(1, trimmed.match(/[aeiouy]+/g)?.length ?? 1);
}

export function readability(text: string): number | null {
  const sentences = splitSentences(text);
  const words = text.match(WORD) ?? [];
  if (!sentences.length || !words.length) return null;
  const syllableCount = words.reduce((total, word) => total + syllables(word), 0);
  const score = 206.835 - 1.015 * (words.length / sentences.length) - 84.6 * (syllableCount / words.length);
  return Math.max(0, Math.min(100, score));
}

function numbers(text: string): Map<string, string> {
  const found = new Map<string, string>();
  for (const raw of text.match(NUMBER) ?? []) {
    const key = raw.replace(/%$/, "").replace(/,(?=\d{3}\b)/g, "");
    if (!found.has(key)) found.set(key, raw);
  }
  return found;
}

export function addedNumbers(source: string, output: string): string[] {
  const before = numbers(source);
  return [...numbers(output)].filter(([key]) => !before.has(key)).map(([, raw]) => raw);
}

const JARGON_SUFFIX = /(?:itis|osis|emia|aemia|ectomy|ology|ological|ase|ism|aceous|genic|pathy|plasty|scopy|trophy|therapy|ants?)$/i;
const COMMON_LONG = new Set([
  "information",
  "additional",
  "especially",
  "everything",
  "important",
  "population",
  "particularly",
  "evaluated",
  "different",
  "everyone",
  "university",
  "identified",
  "available",
  "considered",
  "generally",
  "previously",
  "individual",
  "individuals",
  "education",
  "activity",
  "activities",
  "experienced",
  "comparisons",
  "comparison",
]);

export function isJargon(word: string): boolean {
  const clean = word.replace(/[^A-Za-z]/g, "");
  if (clean.length < 3) return false;
  if (/^[A-Z]{2,}s?$/.test(clean)) return true;
  if (COMMON_LONG.has(clean.toLowerCase())) return false;
  return syllables(clean) >= 4 || (clean.length >= 8 && JARGON_SUFFIX.test(clean));
}

export function formatNumber(value: number, digits = 0): string {
  return value.toLocaleString("sk-SK", { maximumFractionDigits: digits, minimumFractionDigits: digits });
}
