import type { SentenceStatus, SimplifyResult } from "./api";
import { isJargon } from "./textStats";

export interface Segment {
  source: string;
  output: string;
  status: SentenceStatus;
}

export function paragraphs(source: string, result: SimplifyResult): Segment[][] {
  if (result.mode === "whole") {
    const status: SentenceStatus = !result.simplified ? "deleted" : result.simplified === source ? "unchanged" : "rewritten";
    return source
      .split(/\n\s*\n/)
      .filter((part) => part.trim())
      .map((part, index) => [{ source: part.trim(), output: index === 0 ? result.simplified : "", status }]);
  }
  const groups: Segment[][] = [[]];
  let cursor = 0;
  for (const item of result.sentences) {
    const at = source.indexOf(item.source, cursor);
    if (at >= 0) {
      if (groups[groups.length - 1].length && source.slice(cursor, at).includes("\n")) groups.push([]);
      cursor = at + item.source.length;
    }
    groups[groups.length - 1].push(item);
  }
  return groups.filter((group) => group.length);
}

function wordList(text: string): string[] {
  return (text.match(/[A-Za-z][A-Za-z'-]*/g) ?? []).map((word) => word.toLowerCase());
}

export function jargonStats(source: string, output: string) {
  const terms = [...new Set((source.match(/\S+/g) ?? []).filter(isJargon).map((token) => token.replace(/[^A-Za-z-]/g, "").toLowerCase()))];
  const remaining = new Set(wordList(output));
  const replaced = terms.filter((term) => !remaining.has(term));
  return { total: terms.length, replaced: replaced.length };
}

const FEMININE = ["", "Jedna", "Dve", "Tri", "Štyri"];
const MASCULINE = ["", "Jeden", "Dva", "Tri", "Štyri"];

export function deletedText(count: number): string {
  if (count === 0) return "Všetky vety z pôvodného textu sa preniesli do výstupu.";
  if (count === 1) return "Jedna veta z pôvodného textu nebola prenesená do výstupu.";
  if (count <= 4) return `${FEMININE[count]} vety z pôvodného textu neboli prenesené do výstupu.`;
  return `${count} viet z pôvodného textu nebolo prenesených do výstupu.`;
}

export function numbersText(added: string[]): string {
  const list = added.join(", ");
  if (added.length === 0) return "Výstup neobsahuje čísla, ktoré by neboli v pôvodnom texte.";
  if (added.length === 1) return `Číslo ${list} v pôvodnom texte nie je. Pravdepodobne ide o chybu modelu, overte ho.`;
  if (added.length <= 4) return `Čísla ${list} v pôvodnom texte nie sú. Pravdepodobne ide o chybu modelu, overte ich.`;
  return `${added.length} čísel vo výstupe v pôvodnom texte nie je. Pravdepodobne ide o chybu modelu, overte ich.`;
}

export function termsText(replaced: number, total: number): string {
  if (total === 0) return "V pôvodnom texte sa nenašli odborné výrazy.";
  if (replaced === 0) return "Odborné výrazy zostali vo výstupe bez zmeny.";
  if (replaced === 1) return "Jeden odborný výraz bol zjednodušený alebo nahradený bežnejším výrazom.";
  if (replaced <= 4) return `${MASCULINE[replaced]} odborné výrazy boli zjednodušené alebo nahradené bežnejším výrazom.`;
  return `${replaced} odborných výrazov bolo zjednodušených alebo nahradených bežnejším výrazom.`;
}

export function wordsLabel(count: number): string {
  if (count === 1) return "1 slovo";
  if (count >= 2 && count <= 4) return `${count} slová`;
  return `${count} slov`;
}
