import { toDigits } from "./numbers";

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
  const before = numbers(toDigits(source));
  return [...numbers(toDigits(output))].filter(([key]) => !before.has(key)).map(([, raw]) => raw);
}

export function formatNumber(value: number, digits = 0): string {
  return value.toLocaleString("sk-SK", { maximumFractionDigits: digits, minimumFractionDigits: digits });
}
