"""Fine-tune BART-large with validation and controlled checkpoint selection."""

from __future__ import annotations

import argparse
import json
import numbers
import platform
import warnings
from datetime import datetime, timezone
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
)
from baseline import load_transformers


def normalize_generated_token_ids(
    sequences: Any, vocab_size: int, pad_token_id: int | None
) -> list[list[int]]:
    if pad_token_id is None:
        raise ValueError("Tokenizer must define a pad token to decode predictions")
    if hasattr(sequences, "tolist"):
        sequences = sequences.tolist()
    if not isinstance(sequences, (list, tuple)):
        raise TypeError("Generated predictions must be a batch of token-id sequences")

    normalized: list[list[int]] = []
    ignored_count = 0
    for row_index, sequence in enumerate(sequences):
        if hasattr(sequence, "tolist"):
            sequence = sequence.tolist()
        if not isinstance(sequence, (list, tuple)):
            raise TypeError(
                f"Generated prediction at row {row_index} is not a token-id sequence"
            )
        tokens: list[int] = []
        for token_index, token in enumerate(sequence):
            if not isinstance(token, numbers.Integral):
                raise TypeError(
                    "Generated prediction token at "
                    f"({row_index}, {token_index}) is not an integer: {token!r}"
                )
            token_id = int(token)
            if token_id == -100:
                token_id = pad_token_id
                ignored_count += 1
            elif token_id < 0 or token_id >= vocab_size:
                raise ValueError(
                    "Generated prediction token at "
                    f"({row_index}, {token_index}) is outside the tokenizer "
                    f"vocabulary: {token_id} (vocabulary size {vocab_size})"
                )
            tokens.append(token_id)
        normalized.append(tokens)

    if ignored_count:
        warnings.warn(
            f"Replaced {ignored_count} -100 padding values in generated predictions "
            "with the tokenizer pad token before decoding.",
            RuntimeWarning,
            stacklevel=2,
        )
    return normalized


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=tuple(TASK_LENGTHS), required=True)
    parser.add_argument("--model-name", default=DEFAULT_MODEL)
    parser.add_argument("--revision", help="Optional immutable Hugging Face revision")
    parser.add_argument("--train-file", type=Path)
    parser.add_argument("--validation-file", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--train-limit", type=int, default=0, help="Smoke tests only")
    parser.add_argument(
        "--validation-limit", type=int, default=0, help="Smoke tests only"
    )
    parser.add_argument("--epochs", type=float, default=6.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--max-source-length", type=int)
    parser.add_argument("--max-target-length", type=int)
    parser.add_argument("--generation-beams", type=int, default=4)
    parser.add_argument("--logging-steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument(
        "--checkpoint-metric",
        choices=("eval_loss", "sari"),
        default="eval_loss",
        help="Controlled comparison default; eval_loss matches BART-base",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.train_limit < 0 or args.validation_limit < 0:
        parser.error("record limits must be zero or positive")
    if args.max_steps == 0 or args.max_steps < -1:
        parser.error("--max-steps must be -1 or positive")
    if min(
        args.batch_size,
        args.eval_batch_size,
        args.gradient_accumulation_steps,
        args.generation_beams,
    ) < 1:
        parser.error(
            "batch sizes, gradient accumulation, and generation beams must be positive"
        )

    default_source_length, default_target_length = TASK_LENGTHS[args.task]
    args.max_source_length = args.max_source_length or default_source_length
    args.max_target_length = args.max_target_length or default_target_length
    if min(args.max_source_length, args.max_target_length) < 1:
        parser.error("token lengths must be positive")

    train_path = args.train_file or default_data_file(args.task, "train")
    validation_path = args.validation_file or default_data_file(args.task, "val")
    train_records = load_records(args.task, "train", train_path, args.train_limit)
    validation_records = load_records(
        args.task, "val", validation_path, args.validation_limit
    )
    set_seed(args.seed)

    (
        torch,
        Dataset,
        AutoModelForSeq2SeqLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
    ) = load_transformers()

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name, revision=args.revision
    )
    model = AutoModelForSeq2SeqLM.from_pretrained(
        args.model_name, revision=args.revision
    )

    def encode(records: list[dict[str, str]]) -> list[dict[str, Any]]:
        inputs = tokenizer(
            [row["source"] for row in records],
            max_length=args.max_source_length,
            truncation=True,
        )
        targets = tokenizer(
            text_target=[row["reference"] for row in records],
            max_length=args.max_target_length,
            truncation=True,
        )
        return [
            {"input_ids": inputs["input_ids"][i], "labels": targets["input_ids"][i]}
            for i in range(len(records))
        ]

    class EncodedDataset(Dataset):
        def __init__(self, records: list[dict[str, str]]) -> None:
            self.items = encode(records)

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, index: int) -> dict[str, Any]:
            return self.items[index]

    validation_sources = [row["source"] for row in validation_records]

    def compute_metrics(evaluation: Any) -> dict[str, float]:
        predictions = evaluation.predictions
        if isinstance(predictions, tuple):
            predictions = predictions[0]
        labels = evaluation.label_ids
        labels = [
            [token if token != -100 else tokenizer.pad_token_id for token in row]
            for row in labels
        ]
        predictions = normalize_generated_token_ids(
            predictions, len(tokenizer), tokenizer.pad_token_id
        )
        decoded_predictions = tokenizer.batch_decode(
            predictions, skip_special_tokens=True
        )
        decoded_references = tokenizer.batch_decode(labels, skip_special_tokens=True)
        return calculate_metrics(
            validation_sources,
            [text.strip() for text in decoded_predictions],
            [text.strip() for text in decoded_references],
            ["sari", "bleu"],
            "cpu",
        )

    output_dir = (
        args.output_dir or PROJECT_ROOT / "bart-v2" / "checkpoints" / args.task
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(str(output_dir))
    training_args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        weight_decay=args.weight_decay,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=args.logging_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model=args.checkpoint_metric,
        greater_is_better=args.checkpoint_metric == "sari",
        predict_with_generate=True,
        generation_max_length=args.max_target_length,
        generation_num_beams=args.generation_beams,
        gradient_checkpointing=True,
        fp16=args.fp16,
        seed=args.seed,
        data_seed=args.seed,
        report_to="none",
    )
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=EncodedDataset(train_records),
        eval_dataset=EncodedDataset(validation_records),
        tokenizer=tokenizer,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer,
            model=model,
            pad_to_multiple_of=8 if args.fp16 else None,
        ),
        compute_metrics=compute_metrics,
    )

    trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    config = {
        "task": args.task,
        "model_name": args.model_name,
        "model_revision": (
            args.revision
            or getattr(model.config, "_commit_hash", None)
            or getattr(tokenizer, "_commit_hash", None)
        ),
        "seed": args.seed,
        "epochs": args.epochs,
        "max_steps": args.max_steps,
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "weight_decay": args.weight_decay,
        "checkpoint_metric": args.checkpoint_metric,
        "max_source_length": args.max_source_length,
        "max_target_length": args.max_target_length,
        "generation_beams": args.generation_beams,
        "fp16": args.fp16,
        "train_file": str(train_path),
        "train_sha256": sha256_file(train_path),
        "train_count": len(train_records),
        "validation_file": str(validation_path),
        "validation_sha256": sha256_file(validation_path),
        "validation_count": len(validation_records),
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_validation_sari": trainer.state.best_metric,
        "transformers_version": __import__("transformers").__version__,
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(config, indent=2))


if __name__ == "__main__":
    main()
