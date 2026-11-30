import argparse
import csv
import json
import sys
from pathlib import Path

import torch
from transformers import LogitsProcessor, LogitsProcessorList

from dataset import DELETE_TOKEN, LIMITS, answer_end_token_id, load_records, prompt_ids
from model import MODEL_NAME, load_model

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "baseline"))
from baseline import calculate_metrics, sha256_file


class DeletePenaltyProcessor(LogitsProcessor):
    def __init__(self, delete_ids, penalty, prompt_length):
        self.delete_ids = list(delete_ids)
        self.penalty = float(penalty)
        self.prompt_length = prompt_length

        if not self.delete_ids:
            raise ValueError("DELETE token sequence cannot be empty")

    def __call__(self, input_ids, scores):
        generated_length = input_ids.shape[1] - self.prompt_length

        if generated_length >= len(self.delete_ids):
            return scores

        if generated_length > 0:
            generated = input_ids[0, self.prompt_length:].tolist()

            if generated != self.delete_ids[:generated_length]:
                return scores

        next_token_id = self.delete_ids[generated_length]
        scores[:, next_token_id] -= self.penalty

        return scores


def save_predictions(path, rows, predictions):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["pair_id", "source", "reference", "prediction"]
        )
        writer.writeheader()

        for row, prediction in zip(rows, predictions):
            writer.writerow({**row, "prediction": prediction})


def calculate_prediction_statistics(rows, predictions):
    total = len(predictions)
    empty_predictions = sum(not prediction.strip() for prediction in predictions)
    empty_references = sum(not row["reference"].strip() for row in rows)

    wrong_deletions = sum(
        not prediction.strip() and bool(row["reference"].strip())
        for row, prediction in zip(rows, predictions)
    )

    correct_deletions = sum(
        not prediction.strip() and not row["reference"].strip()
        for row, prediction in zip(rows, predictions)
    )

    return {
        "total": total,
        "empty_predictions": empty_predictions,
        "empty_predictions_percent": round(100 * empty_predictions / total, 2),
        "empty_references": empty_references,
        "empty_references_percent": round(100 * empty_references / total, 2),
        "correct_deletions": correct_deletions,
        "wrong_deletions": wrong_deletions,
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--task", choices=list(LIMITS), required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--adapter")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-prompt-tokens", type=int)
    parser.add_argument("--max-new-tokens", type=int)

    parser.add_argument(
        "--metrics",
        nargs="+",
        choices=["sari", "bleu", "bertscore"],
        default=["sari", "bleu", "bertscore"]
    )

    parser.add_argument("--output-dir")
    parser.add_argument("--resume", action="store_true")

    parser.add_argument(
        "--delete-penalty",
        type=float,
        default=0.0,
        help="Subtract this value from DELETE token logits during generation"
    )

    args = parser.parse_args()

    if args.delete_penalty < 0:
        parser.error("--delete-penalty must be >= 0")

    if args.delete_penalty > 0 and args.task != "sentence":
        parser.error("--delete-penalty is supported only for sentence")

    input_limit, output_limit = LIMITS[args.task]

    args.max_prompt_tokens = args.max_prompt_tokens or input_limit
    args.max_new_tokens = args.max_new_tokens or output_limit

    if args.max_prompt_tokens < 1 or args.max_new_tokens < 1:
        parser.error("Token limits must be positive")

    mode = "finetuned" if args.adapter else "zeroshot"

    if args.output_dir:
        output = Path(args.output_dir)
    else:
        suffix = f"_penalty{args.delete_penalty:g}" if args.delete_penalty > 0 else ""
        output = Path(f"qwen/results/{args.task}/{mode}_v2_{args.split}{suffix}")

    output.mkdir(parents=True, exist_ok=True)

    rows = load_records(args.task, args.split, args.limit)

    path = output / "predictions.csv"
    predictions = []

    if args.resume and path.exists():
        with path.open(encoding="utf-8", newline="") as stream:
            saved = list(csv.DictReader(stream))

        if len(saved) > len(rows):
            raise ValueError("Saved predictions longer than requested dataset")

        for i, old in enumerate(saved):
            if any(
                old[key] != rows[i][key]
                for key in ["pair_id", "source", "reference"]
            ):
                raise ValueError(
                    "Saved predictions do not match current dataset; cannot resume"
                )

        config_path = output / "generation_config.json"

        if not config_path.exists():
            raise ValueError(
                "Cannot safely resume: generation_config.json is missing"
            )

        previous_config = json.loads(
            config_path.read_text(encoding="utf-8")
        )

        current_config = {
            "task": args.task,
            "split": args.split,
            "model": args.model,
            "adapter": args.adapter,
            "delete_penalty": args.delete_penalty,
            "max_prompt_tokens": args.max_prompt_tokens,
            "max_new_tokens": args.max_new_tokens,
        }

        if previous_config != current_config:
            raise ValueError(
                "Generation settings changed; cannot resume"
            )

        predictions = [row["prediction"] for row in saved]

        print(f"Resuming from {len(predictions)}/{len(rows)} predictions")

    else:
        current_config = {
            "task": args.task,
            "split": args.split,
            "model": args.model,
            "adapter": args.adapter,
            "delete_penalty": args.delete_penalty,
            "max_prompt_tokens": args.max_prompt_tokens,
            "max_new_tokens": args.max_new_tokens,
        }

        (output / "generation_config.json").write_text(
            json.dumps(current_config, indent=2),
            encoding="utf-8"
        )

    if len(predictions) < len(rows):
        model, tokenizer = load_model(args.model, adapter=args.adapter)
        model.eval()

        end_id = answer_end_token_id(tokenizer)

        delete_ids = tokenizer(
            DELETE_TOKEN,
            add_special_tokens=False
        )["input_ids"]

        print(f"Task: {args.task}")
        print(f"Mode: {mode}")
        print(f"Examples: {len(rows)}")
        print(f"DELETE penalty: {args.delete_penalty}")
        print(f"DELETE token IDs: {delete_ids}")

        for i in range(len(predictions), len(rows)):
            row = rows[i]

            ids = prompt_ids(
                tokenizer,
                row["source"],
                args.task,
                args.max_prompt_tokens
            )

            inputs = torch.tensor([ids], device="cuda")

            processors = LogitsProcessorList()

            if args.task == "sentence" and args.delete_penalty > 0:
                processors.append(
                    DeletePenaltyProcessor(
                        delete_ids=delete_ids,
                        penalty=args.delete_penalty,
                        prompt_length=len(ids)
                    )
                )

            with torch.inference_mode():
                generated = model.generate(
                    input_ids=inputs,
                    attention_mask=torch.ones_like(inputs),
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    logits_processor=processors,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=[tokenizer.eos_token_id, end_id],
                )

            response = tokenizer.decode(
                generated[0, len(ids):],
                skip_special_tokens=True
            ).strip()

            if response == DELETE_TOKEN:
                response = ""

            predictions.append(response)

            if (i + 1) % 20 == 0 or i + 1 == len(rows):
                save_predictions(path, rows, predictions)
                print(
                    f"{args.task}: {i + 1}/{len(rows)}",
                    flush=True
                )

        del model
        torch.cuda.empty_cache()

    statistics = calculate_prediction_statistics(rows, predictions)

    print("\n=== PREDICTION STATISTICS ===")
    print(json.dumps(statistics, indent=2))

    scores = calculate_metrics(
        [r["source"] for r in rows],
        predictions,
        [r["reference"] for r in rows],
        args.metrics,
        "cuda:0"
    )

    data_file = ROOT / "data" / {
        "sentence": "cochraneauto_sents",
        "document": "cochrane_docs"
    }[args.task]

    result = {
        "task": args.task,
        "split": args.split,
        "mode": mode,
        "model": args.model,
        "adapter": args.adapter,
        "count": len(rows),
        "data_sha256": sha256_file(
            Path(f"{data_file}_{args.split}.csv")
        ),
        "metrics": scores,
        "prediction_statistics": statistics,
        "settings": vars(args),
    }

    (output / "metrics.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8"
    )

    print("\n=== METRICS ===")
    print(json.dumps(scores, indent=2))

    print(f"\nResults: {output}")


if __name__ == "__main__":
    main()
