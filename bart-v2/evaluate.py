"""Generate BART outputs and score a validation or test split."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
from pathlib import Path
from typing import Any

from common import (
    DEFAULT_MODEL,
    PROJECT_ROOT,
    TASK_LENGTHS,
    calculate_metrics,
    default_data_file,
    load_records,
    set_seed,
    sha256_file,
    write_predictions,
)
from baseline import load_transformers


METRIC_DISTRIBUTIONS = {
    "bleu": "sacrebleu",
    "bertscore": "bert-score",
    "lens": "lens-metric",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=tuple(TASK_LENGTHS), required=True)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--model-path", default=DEFAULT_MODEL)
    parser.add_argument("--data-file", type=Path)
    parser.add_argument(
        "--limit", type=int, default=0, help="Limit examples for smoke tests"
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-source-length", type=int)
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--metrics",
        nargs="+",
        choices=("sari", "bleu", "bertscore", "lens"),
        default=("sari", "bleu", "bertscore"),
    )
    parser.add_argument("--output-dir", type=Path)
    return parser


def prediction_statistics(
    records: list[dict[str, str]], predictions: list[str]
) -> dict[str, int]:
    empty_predictions = sum(not text.strip() for text in predictions)
    empty_references = sum(not row["reference"].strip() for row in records)
    return {
        "total": len(predictions),
        "empty_predictions": empty_predictions,
        "empty_references": empty_references,
        "correct_deletions": sum(
            not prediction.strip() and not row["reference"].strip()
            for row, prediction in zip(records, predictions)
        ),
        "wrong_deletions": sum(
            not prediction.strip() and bool(row["reference"].strip())
            for row, prediction in zip(records, predictions)
        ),
    }


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.limit < 0 or min(args.batch_size, args.num_beams) < 1:
        parser.error("limit must be non-negative; batch size and beams must be positive")
    default_source_length, default_target_length = TASK_LENGTHS[args.task]
    args.max_source_length = args.max_source_length or default_source_length
    args.max_new_tokens = args.max_new_tokens or default_target_length
    if min(args.max_source_length, args.max_new_tokens) < 1:
        parser.error("token lengths must be positive")

    data_path = args.data_file or default_data_file(args.task, args.split)
    records = load_records(args.task, args.split, data_path, args.limit)
    output_dir = args.output_dir or (
        PROJECT_ROOT / "bart-v2" / "results" / f"{args.task}_{args.split}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)

    (
        torch,
        _,
        AutoModelForSeq2SeqLM,
        AutoTokenizer,
        _,
        _,
        _,
    ) = load_transformers()
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()

    sources = [row["source"] for row in records]
    predictions: list[str] = []
    for start in range(0, len(sources), args.batch_size):
        batch = sources[start : start + args.batch_size]
        inputs = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_source_length,
        ).to(device)
        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                num_beams=args.num_beams,
                do_sample=False,
            )
        predictions.extend(
            text.strip()
            for text in tokenizer.batch_decode(generated, skip_special_tokens=True)
        )
        print(f"Generated {len(predictions)}/{len(records)}", flush=True)

    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    references = [row["reference"] for row in records]
    metrics = calculate_metrics(
        sources, predictions, references, args.metrics, device
    )
    predictions_path = output_dir / "predictions.csv"
    write_predictions(predictions_path, records, predictions)

    metric_versions: dict[str, str] = {}
    for metric in args.metrics:
        if metric in METRIC_DISTRIBUTIONS:
            metric_versions[metric] = importlib.metadata.version(
                METRIC_DISTRIBUTIONS[metric]
            )
    result: dict[str, Any] = {
        "task": args.task,
        "split": args.split,
        "model_path": args.model_path,
        "data_file": str(data_path),
        "data_sha256": sha256_file(data_path),
        "example_count": len(records),
        "metrics": metrics,
        "metric_versions": metric_versions,
        "prediction_statistics": prediction_statistics(records, predictions),
        "evaluation_settings": {
            "seed": args.seed,
            "batch_size": args.batch_size,
            "max_source_length": args.max_source_length,
            "max_new_tokens": args.max_new_tokens,
            "num_beams": args.num_beams,
        },
        "python_version": platform.python_version(),
        "predictions_file": str(predictions_path),
    }
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
