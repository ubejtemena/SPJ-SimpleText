from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from baseline import (
    calculate_metrics,
    default_data_file,
    read_records,
    set_seed,
    sha256_file,
    write_predictions,
)


DEFAULT_MODEL = "gpt2-medium"
PROMPT_PREFIX = "Complex: "
PROMPT_SUFFIX = "\nSimple:"


def load_transformers():
    try:
        import torch
        from torch.utils.data import Dataset
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            Trainer,
            TrainingArguments,
        )
    except ImportError as error:
        raise RuntimeError(
            "Training and model inference require dependencies in requirements.txt"
        ) from error
    return torch, Dataset, AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments


def prepare_tokenizer(tokenizer: Any) -> Any:
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def context_limit(model: Any, max_source_length: int, max_target_length: int, suffix_length: int) -> int:
    window = getattr(model.config, "n_positions", None) or getattr(
        model.config, "max_position_embeddings", None
    )
    if window is None:
        return max_source_length
    available = window - max_target_length - suffix_length - 2
    if max_source_length > available:
        print(f"Source limit {max_source_length} lowered to {available} to fit the {window}-token context")
        return available
    return max_source_length


def prompt_ids(source: str, tokenizer: Any, max_source_length: int) -> list[int]:
    ids = tokenizer(PROMPT_PREFIX + source, add_special_tokens=False)["input_ids"][:max_source_length]
    ids += tokenizer(PROMPT_SUFFIX, add_special_tokens=False)["input_ids"]
    bos = tokenizer.bos_token_id
    if bos is not None and bos != tokenizer.eos_token_id:
        ids = [bos] + ids
    return ids


def encode_record(record: dict[str, str], tokenizer: Any, max_source_length: int, max_target_length: int) -> dict[str, list[int]]:
    prompt = prompt_ids(record["source"], tokenizer, max_source_length)
    target = []
    if record["reference"]:
        target = tokenizer(" " + record["reference"], add_special_tokens=False)["input_ids"][:max_target_length]
    target = target + [tokenizer.eos_token_id]
    return {
        "input_ids": prompt + target,
        "attention_mask": [1] * (len(prompt) + len(target)),
        "labels": [-100] * len(prompt) + target,
    }


def make_collator(torch: Any, pad_id: int):
    def collate(batch: list[dict[str, list[int]]]) -> dict[str, Any]:
        width = max(len(item["input_ids"]) for item in batch)
        padded = {"input_ids": [], "attention_mask": [], "labels": []}
        for item in batch:
            gap = width - len(item["input_ids"])
            padded["input_ids"].append(item["input_ids"] + [pad_id] * gap)
            padded["attention_mask"].append(item["attention_mask"] + [0] * gap)
            padded["labels"].append(item["labels"] + [-100] * gap)
        return {key: torch.tensor(value) for key, value in padded.items()}

    return collate


def train(args: argparse.Namespace) -> None:
    torch, Dataset, AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments = load_transformers()
    set_seed(args.seed)
    train_path = args.train_file or default_data_file(args.task, "train")
    validation_path = args.validation_file or default_data_file(args.task, "val")
    train_records = read_records(train_path, args.task)
    validation_records = read_records(validation_path, args.task)
    if args.drop_empty_targets:
        train_records = [record for record in train_records if record["reference"]]
    if args.max_train_examples:
        train_records = train_records[: args.max_train_examples]
        validation_records = validation_records[: max(1, args.max_train_examples // 5)]
    tokenizer = prepare_tokenizer(AutoTokenizer.from_pretrained(args.model_name, revision=args.revision))
    model = AutoModelForCausalLM.from_pretrained(args.model_name, revision=args.revision)
    model.config.pad_token_id = tokenizer.pad_token_id
    if args.gradient_checkpointing:
        model.config.use_cache = False
    suffix_length = len(tokenizer(PROMPT_SUFFIX, add_special_tokens=False)["input_ids"])
    max_source_length = context_limit(model, args.max_source_length, args.max_target_length, suffix_length)

    class EncodedDataset(Dataset):
        def __init__(self, records):
            self.items = [
                encode_record(record, tokenizer, max_source_length, args.max_target_length)
                for record in records
            ]

        def __len__(self):
            return len(self.items)

        def __getitem__(self, index):
            return self.items[index]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        gradient_checkpointing=args.gradient_checkpointing,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=args.logging_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        seed=args.seed,
        data_seed=args.seed,
        fp16=args.fp16,
        report_to="none",
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=EncodedDataset(train_records),
        eval_dataset=EncodedDataset(validation_records),
        data_collator=make_collator(torch, tokenizer.pad_token_id),
    )
    trainer.train()
    model.config.use_cache = True
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    history = [entry for entry in trainer.state.log_history if "loss" in entry or "eval_loss" in entry]
    (output_dir / "log_history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    config = {
        "task": args.task,
        "model_name": args.model_name,
        "model_revision": args.revision or getattr(model.config, "_commit_hash", None),
        "prompt_format": PROMPT_PREFIX + "{source}" + PROMPT_SUFFIX + " {target}<eos>",
        "seed": args.seed,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "gradient_checkpointing": args.gradient_checkpointing,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "max_source_length": max_source_length,
        "max_target_length": args.max_target_length,
        "drop_empty_targets": args.drop_empty_targets,
        "train_examples": len(train_records),
        "validation_examples": len(validation_records),
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_eval_loss": trainer.state.best_metric,
        "fp16": args.fp16,
        "train_file": str(train_path),
        "train_sha256": sha256_file(train_path),
        "validation_file": str(validation_path),
        "validation_sha256": sha256_file(validation_path),
        "transformers_version": __import__("transformers").__version__,
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output_dir / "run_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(config, indent=2))


def generate(args: argparse.Namespace, sources: list[str]) -> tuple[list[str], str]:
    torch, _, AutoModelForCausalLM, AutoTokenizer, _, _ = load_transformers()
    set_seed(args.seed)
    tokenizer = prepare_tokenizer(AutoTokenizer.from_pretrained(args.model_path))
    model = AutoModelForCausalLM.from_pretrained(args.model_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    suffix_length = len(tokenizer(PROMPT_SUFFIX, add_special_tokens=False)["input_ids"])
    max_source_length = context_limit(model, args.max_source_length, args.max_target_length, suffix_length)
    pad_id = tokenizer.pad_token_id
    predictions = []
    for start in range(0, len(sources), args.batch_size):
        prompts = [prompt_ids(source, tokenizer, max_source_length) for source in sources[start : start + args.batch_size]]
        width = max(len(ids) for ids in prompts)
        input_ids = torch.tensor([[pad_id] * (width - len(ids)) + ids for ids in prompts], device=device)
        attention = torch.tensor([[0] * (width - len(ids)) + [1] * len(ids) for ids in prompts], device=device)
        with torch.no_grad():
            output = model.generate(
                input_ids=input_ids,
                attention_mask=attention,
                max_new_tokens=args.max_target_length,
                num_beams=args.num_beams,
                do_sample=False,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=pad_id,
            )
        for row in output[:, width:]:
            text = tokenizer.decode(row, skip_special_tokens=True)
            predictions.append(text.split("\n")[0].strip())
        print(f"generated {min(start + args.batch_size, len(sources))}/{len(sources)}", flush=True)
    return predictions, device


def evaluate(args: argparse.Namespace) -> None:
    records_path = args.data_file or default_data_file(args.task, args.split)
    records = read_records(records_path, args.task)
    if args.max_examples:
        records = records[: args.max_examples]
    sources = [record["source"] for record in records]
    references = [record["reference"] for record in records]
    predictions, device = generate(args, sources)
    metrics = calculate_metrics(sources, predictions, references, args.metrics, device)
    prediction_path = Path(args.predictions or f"results/gpt_{args.task}_{args.split}_predictions.csv")
    metrics_path = Path(args.metrics_output or f"results/gpt_{args.task}_{args.split}_metrics.json")
    write_predictions(prediction_path, records, predictions)
    empty_reference = sum(1 for reference in references if not reference)
    empty_prediction = sum(1 for prediction in predictions if not prediction)
    payload = {
        "task": args.task,
        "split": args.split,
        "model": args.model_path,
        "model_family": "decoder-only",
        "data_file": str(records_path),
        "data_sha256": sha256_file(records_path),
        "example_count": len(records),
        "metrics": metrics,
        "output_stats": {
            "empty_references": empty_reference,
            "empty_predictions": empty_prediction,
            "empty_prediction_for_empty_reference": sum(
                1 for prediction, reference in zip(predictions, references) if not prediction and not reference
            ),
            "copied_source": sum(
                1 for prediction, source in zip(predictions, sources) if prediction.strip() == source.strip()
            ),
            "mean_source_words": sum(len(source.split()) for source in sources) / len(sources),
            "mean_prediction_words": sum(len(prediction.split()) for prediction in predictions) / len(predictions),
        },
        "evaluation_settings": {
            "seed": args.seed,
            "batch_size": args.batch_size,
            "max_source_length": args.max_source_length,
            "max_target_length": args.max_target_length,
            "num_beams": args.num_beams,
            "prompt_format": PROMPT_PREFIX + "{source}" + PROMPT_SUFFIX,
        },
        "python_version": platform.python_version(),
        "predictions_file": str(prediction_path),
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Decoder-only GPT baselines for Cochrane text simplification.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Fine-tune a decoder-only GPT model")
    train_parser.add_argument("--task", choices=("sentence", "document"), required=True)
    train_parser.add_argument("--model-name", default=DEFAULT_MODEL)
    train_parser.add_argument("--revision", help="Optional immutable Hugging Face revision")
    train_parser.add_argument("--train-file", type=Path)
    train_parser.add_argument("--validation-file", type=Path)
    train_parser.add_argument("--output-dir", required=True)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--epochs", type=float, default=3.0)
    train_parser.add_argument("--learning-rate", type=float, default=5e-5)
    train_parser.add_argument("--batch-size", type=int, default=8)
    train_parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    train_parser.add_argument("--gradient-checkpointing", action="store_true")
    train_parser.add_argument("--weight-decay", type=float, default=0.01)
    train_parser.add_argument("--warmup-ratio", type=float, default=0.05)
    train_parser.add_argument("--max-source-length", type=int)
    train_parser.add_argument("--max-target-length", type=int)
    train_parser.add_argument("--logging-steps", type=int, default=100)
    train_parser.add_argument("--fp16", action="store_true")
    train_parser.add_argument("--drop-empty-targets", action="store_true",
                              help="Train only on pairs with a non-empty reference")
    train_parser.add_argument("--max-train-examples", type=int, help="Use only the first N examples (smoke test)")
    train_parser.set_defaults(func=train)

    eval_parser = subparsers.add_parser("evaluate", help="Generate outputs and calculate automatic metrics")
    eval_parser.add_argument("--task", choices=("sentence", "document"), required=True)
    eval_parser.add_argument("--split", choices=("val", "test"), required=True)
    eval_parser.add_argument("--model-path", required=True)
    eval_parser.add_argument("--data-file", type=Path)
    eval_parser.add_argument("--metrics", nargs="+", choices=("sari", "bleu", "bertscore", "lens"),
                             default=("sari", "bleu", "bertscore"))
    eval_parser.add_argument("--predictions", type=Path)
    eval_parser.add_argument("--metrics-output", type=Path)
    eval_parser.add_argument("--seed", type=int, default=42)
    eval_parser.add_argument("--batch-size", type=int, default=8)
    eval_parser.add_argument("--max-source-length", type=int)
    eval_parser.add_argument("--max-target-length", type=int)
    eval_parser.add_argument("--num-beams", type=int, default=4)
    eval_parser.add_argument("--max-examples", type=int, help="Use only the first N examples (smoke test)")
    eval_parser.set_defaults(func=evaluate)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.max_source_length = args.max_source_length or (512 if args.task == "sentence" else 1024)
    args.max_target_length = args.max_target_length or (128 if args.task == "sentence" else 256)
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be positive")
    args.func(args)


if __name__ == "__main__":
    main()
