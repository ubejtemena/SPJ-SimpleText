import json
import sys

import pandas as pd

from baseline import calculate_metrics

RUNS = {
    "bart_sentence_results_1": "bart_sentence_results_1/sentence_test_predictions.csv",
    "bart_sentence_results_2": "bart_sentence_results_2/sentence_test_predictions.csv",
    "gpt2_sentence_results": "gpt2_sentence_results/sentence_test_predictions.csv",
    "bart_large_sentence_results": "../bart-v2/sentence_results/sentence_test/predictions.csv",
    "llama_sentence": "../llama/results/sent3b_test_preds.csv",
    "bart_document_results": "bart_document_results/document_test_predictions.csv",
}

out = {}
for name, path in RUNS.items():
    df = pd.read_csv(path, keep_default_na=False)
    nonempty = df.reference.str.strip() != ""
    for subset, part in [("all", df), ("nonempty", df[nonempty]), ("empty", df[~nonempty])]:
        row = {"n": len(part), "empty_pred": int((part.prediction.str.strip() == "").sum()),
               "copied": int((part.prediction.str.strip() == part.source.str.strip()).sum())}
        if subset != "empty":
            row.update(calculate_metrics(part.source.tolist(), part.prediction.tolist(), part.reference.tolist(), ["sari", "bleu", "bertscore"], "cuda"))
        out[f"{name}/{subset}"] = row
json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "nonempty_metrics.json", "w", encoding="utf-8"), indent=2)
