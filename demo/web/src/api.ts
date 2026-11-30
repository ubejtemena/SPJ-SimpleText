export type Mode = "sentences" | "whole";

export type SentenceStatus = "rewritten" | "unchanged" | "deleted";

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

export async function fetchModels(): Promise<ModelInfo[]> {
  const response = await fetch("/api/info");
  if (!response.ok) throw new Error(`Server odpovedal kódom ${response.status}.`);
  return (await response.json()).models as ModelInfo[];
}

export async function fetchResults(): Promise<MetricsRow[]> {
  const response = await fetch("/api/results");
  if (!response.ok) throw new Error(`Server odpovedal kódom ${response.status}.`);
  return (await response.json()).results as MetricsRow[];
}

export async function simplify(text: string, mode: Mode, models: string[]): Promise<SimplifyResult[]> {
  const response = await fetch("/api/simplify", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, mode, models }),
  });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(payload.error ?? `Server odpovedal kódom ${response.status}.`);
  return payload.results as SimplifyResult[];
}
