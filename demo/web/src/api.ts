export type Mode = "sentences" | "whole";

export type SentenceStatus = "rewritten" | "unchanged" | "deleted";

export type Audience = "dieta" | "dospely" | "student";

export interface ModelInfo {
  id: string;
  model: string;
  task: "sentence" | "document";
  kind: "encoder-decoder" | "decoder-only";
}

export interface SentenceResult {
  source: string;
  output: string;
  status: SentenceStatus;
}

export interface SimplifyResult extends ModelInfo {
  simplified: string;
  sentences: SentenceResult[];
  seconds: number;
  mode: Mode;
}

export interface TermInfo {
  termin: string;
  vysvetlenie: string;
  zdroj: { nazov: string; url: string; jazyk: string } | null;
}

export interface Analysis {
  model: string;
  terminy: TermInfo[];
  priznaky: { priznak: string; dovod: string }[];
  statistika: { povodne: string; vysvetlenie: string }[];
  otazky: string[];
  pre_mna: { co_znamena: string; komu_dolezite: string; obavy: string };
}

export interface MetricsRow {
  label: string;
  folder: string;
  task: string;
  split: string;
  examples: number;
  sari: number | null;
  bleu: number | null;
  bertscore: number | null;
}

async function get<T>(url: string): Promise<T> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Server odpovedal kódom ${response.status}.`);
  return response.json();
}

async function post<T>(url: string, body: object): Promise<T> {
  const response = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(payload.error ?? `Server odpovedal kódom ${response.status}.`);
  return payload;
}

export const fetchModels = () => get<{ models: ModelInfo[] }>("/api/info").then((r) => r.models);

export const fetchResults = () => get<{ results: MetricsRow[] }>("/api/results").then((r) => r.results);

export const simplify = (text: string, mode: Mode, models: string[]) =>
  post<{ results: SimplifyResult[] }>("/api/simplify", { text, mode, models }).then((r) => r.results);

export const analyze = (text: string) => post<Analysis>("/api/analyze", { text });

export const audienceVersion = (text: string, audience: Audience) => post<{ model: string; text: string }>("/api/audience", { text, audience });
