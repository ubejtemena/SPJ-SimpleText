"""Reproducible Llama baselines for Cochrane text simplification."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import importlib.metadata
import inspect
import json
import platform
import random
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROOT = PROJECT_ROOT if (PROJECT_ROOT / "data").exists() else Path(__file__).resolve().parent
DEFAULT_MODEL = "meta-llama/Llama-3.2-1B-Instruct"

# Fixed so the chat template (which injects "today's date") stays reproducible.
CHAT_TEMPLATE_DATE = "1 Jan 2026"

SYSTEM_PROMPT = (
    "You are an expert at rewriting medical text from Cochrane reviews in plain "
    "language that a layperson can understand."
)
TASK_INSTRUCTIONS = {
    "sentence": (
        "Rewrite the following sentence in plain language. Keep the meaning and "
        "all key facts. Output only the simplified sentence."
    ),
    "document": (
        "Rewrite the following text in plain language. Keep the meaning and all "
        "key facts. Output only the simplified text."
    ),
}


def default_data_file(task: str, split: str) -> Path:
    if task == "sentence":
        return ROOT / "data" / f"cochraneauto_sents_{split}.csv"
    return ROOT / "data" / f"cochrane_docs_{split}.csv"


def read_records(path: Path, task: str) -> list[dict[str, str]]:
    records = []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"complex", "simple"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"{path} must contain columns: complex, simple")
        for line_number, row in enumerate(reader, start=2):
            source = (row.get("complex") or "").strip()
            if not source:
                raise ValueError(f"{path}:{line_number} has an empty complex input")
            if task == "sentence":
                try:
                    targets = ast.literal_eval(row["simple"])
                except (SyntaxError, ValueError) as error:
                    raise ValueError(
                        f"{path}:{line_number} has an invalid sentence target list"
                    ) from error
                if not isinstance(targets, list) or not all(
                    isinstance(target, str) for target in targets
                ):
                    raise ValueError(
                        f"{path}:{line_number} target must be a list of strings"
                    )
                target = " ".join(item.strip() for item in targets if item.strip())
            else:
                target = (row.get("simple") or "").strip()
            if not target:
                if task != "sentence":
                    raise ValueError(f"{path}:{line_number} has an empty reference")

            record = {
                "source": source,
                "reference": target,
                "pair_id": row.get("pair_id", ""),
            }
            for column in ("para_id", "sent_id"):
                if column in row:
                    record[column] = row[column]
            records.append(record)
    if not records:
        raise ValueError(f"{path} contains no records")
    return records


def _ngrams(tokens: list[str], order: int) -> Counter[tuple[str, ...]]:
    return Counter(tuple(tokens[index : index + order]) for index in range(len(tokens) - order + 1))


def _f1(precision: float, recall: float) -> float:
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def sari_score(source: str, prediction: str, reference: str, max_order: int = 4) -> float:
    """Return sentence-level SARI on the 0-100 scale (single reference)."""
    source_tokens = source.lower().split()
    prediction_tokens = prediction.lower().split()
    reference_tokens = reference.lower().split()
    component_scores = {"add": [], "keep": [], "delete": []}

    for order in range(1, max_order + 1):
        source_ngrams = _ngrams(source_tokens, order)
        prediction_ngrams = _ngrams(prediction_tokens, order)
        reference_ngrams = _ngrams(reference_tokens, order)
        source_set = set(source_ngrams)
        prediction_set = set(prediction_ngrams)
        reference_set = set(reference_ngrams)

        system_keep = prediction_set & source_set
        reference_keep = source_set & reference_set
        good_keep = system_keep & reference_keep
        keep_precision = len(good_keep) / len(system_keep) if system_keep else 0.0
        keep_recall = len(good_keep) / len(reference_keep) if reference_keep else 0.0
        component_scores["keep"].append(_f1(keep_precision, keep_recall))

        system_add = prediction_set - source_set
        reference_add = reference_set - source_set
        good_add = system_add & reference_add
        add_precision = len(good_add) / len(system_add) if system_add else 0.0
        add_recall = len(good_add) / len(reference_add) if reference_add else 0.0
        component_scores["add"].append(_f1(add_precision, add_recall))

        system_delete = source_set - prediction_set
        reference_delete = source_set - reference_set
        good_delete = system_delete & reference_delete
        delete_precision = (
            len(good_delete) / len(system_delete) if system_delete else 0.0
        )
        component_scores["delete"].append(delete_precision)

    return 100.0 * statistics.mean(
        statistics.mean(scores) for scores in component_scores.values()
    )


def calculate_metrics(
    sources: list[str],
    predictions: list[str],
    references: list[str],
    metrics: list[str],
    device: str,
) -> dict[str, float]:
    results: dict[str, float] = {}
    if "sari" in metrics:
        results["sari"] = statistics.mean(
            sari_score(source, prediction, reference)
            for source, prediction, reference in zip(sources, predictions, references)
        )
    if "bleu" in metrics:
        try:
            import sacrebleu
        except ImportError as error:
            raise RuntimeError("BLEU requires sacrebleu; install requirements.txt") from error
        results["bleu"] = float(
            sacrebleu.corpus_bleu(predictions, [references]).score
        )
    if "bertscore" in metrics:
        try:
            from bert_score import score as bert_score
        except ImportError as error:
            raise RuntimeError(
                "BERTScore requires bert-score; install requirements.txt"
            ) from error
        _, _, f1 = bert_score(
            predictions,
            references,
            lang="en",
            model_type="roberta-large",
            device=device,
            verbose=False,
        )
        results["bertscore_f1"] = float(f1.mean().item() * 100)
    if "lens" in metrics:
        try:
            from lens import LENS, download_model
        except ImportError as error:
            raise RuntimeError(
                "LENS requires lens-metric; install requirements-lens.txt"
            ) from error
        lens = LENS(download_model("davidheineman/lens"), rescale=True)
        devices = [0] if device.startswith("cuda") else None
        scores = lens.score(
            sources, predictions, [[reference] for reference in references],
            batch_size=8, devices=devices
        )
        results["lens"] = float(statistics.mean(scores))
    return results


def write_predictions(
    output_path: Path,
    records: list[dict[str, str]],
    predictions: list[str],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(
        [key for record in records for key in record] + ["prediction"]
    ))
    with output_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for record, prediction in zip(records, predictions):
            writer.writerow({**record, "prediction": prediction})


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np
        import torch
    except ImportError:
        return
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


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
    return (
        torch,
        Dataset,
        AutoModelForCausalLM,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )


def prepare_tokenizer(tokenizer: Any) -> Any:
    """Llama has no pad token by default; reuse EOS."""
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


# --------------------------------------------------------------------------
# Prompting (decoder-only models need the task spelled out in the input)
# --------------------------------------------------------------------------

def truncate_source(tokenizer: Any, text: str, max_length: int) -> str:
    """Truncate the *source text* (not the full prompt) so the instruction and
    generation header at the end of the prompt are never cut off."""
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(ids) <= max_length:
        return text
    return tokenizer.decode(ids[:max_length], skip_special_tokens=True)


def build_prompt(tokenizer: Any, source: str, task: str) -> str:
    instruction = f"{TASK_INSTRUCTIONS[task]}\n\n{source}"
    if getattr(tokenizer, "chat_template", None):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": instruction},
        ]
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            date_string=CHAT_TEMPLATE_DATE,
        )
    # Fallback for base models without a chat template.
    bos = tokenizer.bos_token or ""
    return f"{bos}{SYSTEM_PROMPT}\n\n{instruction}\n\nSimplified:\n"


def tokenize_records(
    records: list[dict[str, str]],
    tokenizer: Any,
    task: str,
    max_source_length: int,
    max_target_length: int,
) -> list[dict[str, Any]]:
    """Build `prompt + target + EOS` examples; loss only on the target part."""
    items = []
    for record in records:
        source = truncate_source(tokenizer, record["source"], max_source_length)
        prompt_ids = tokenizer(
            build_prompt(tokenizer, source, task), add_special_tokens=False
        )["input_ids"]
        target_ids = tokenizer(
            record["reference"],
            add_special_tokens=False,
            truncation=True,
            max_length=max_target_length - 1,
        )["input_ids"] + [tokenizer.eos_token_id]
        input_ids = prompt_ids + target_ids
        items.append(
            {
                "input_ids": input_ids,
                "attention_mask": [1] * len(input_ids),
                "labels": [-100] * len(prompt_ids) + target_ids,
            }
        )
    return items


def train(args: argparse.Namespace) -> None:
    (
        torch,
        Dataset,
        AutoModelForCausalLM,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    ) = load_transformers()
    set_seed(args.seed)
    train_path = args.train_file or default_data_file(args.task, "train")
    validation_path = args.validation_file or default_data_file(args.task, "val")
    train_records = read_records(train_path, args.task)
    validation_records = read_records(validation_path, args.task)
    tokenizer = prepare_tokenizer(
        AutoTokenizer.from_pretrained(args.model_name, revision=args.revision)
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        revision=args.revision,
        torch_dtype=torch.bfloat16 if args.bf16 else (torch.float16 if (args.fp16 and args.lora) else None),
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    if args.gradient_checkpointing:
        model.config.use_cache = False

    if args.lora:
        try:
            from peft import LoraConfig, get_peft_model
        except ImportError as error:
            raise RuntimeError("--lora requires peft (pip install peft)") from error
        if args.gradient_checkpointing:
            model.enable_input_require_grads()
        model = get_peft_model(
            model,
            LoraConfig(
                r=args.lora_r,
                lora_alpha=2 * args.lora_r,
                lora_dropout=0.05,
                target_modules=[
                    "q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj",
                ],
                task_type="CAUSAL_LM",
            ),
        )
        model.print_trainable_parameters()

    class EncodedDataset(Dataset):
        def __init__(self, records):
            self.items = tokenize_records(
                records,
                tokenizer,
                args.task,
                args.max_source_length,
                args.max_target_length,
            )

        def __len__(self):
            return len(self.items)

        def __getitem__(self, index):
            return self.items[index]

    def collate(features):
        width = max(len(f["input_ids"]) for f in features)
        pad_id = tokenizer.pad_token_id
        input_ids, attention_mask, labels = [], [], []
        for f in features:
            gap = width - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [pad_id] * gap)
            attention_mask.append(f["attention_mask"] + [0] * gap)
            labels.append(f["labels"] + [-100] * gap)
        return {
            "input_ids": torch.tensor(input_ids),
            "attention_mask": torch.tensor(attention_mask),
            "labels": torch.tensor(labels),
        }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # transformers renamed some arguments across versions; support both.
    args_params = inspect.signature(TrainingArguments.__init__).parameters
    eval_key = "eval_strategy" if "eval_strategy" in args_params else "evaluation_strategy"
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        weight_decay=args.weight_decay,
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
        bf16=args.bf16,
        use_liger_kernel=(args.task == "document"),
        gradient_checkpointing=args.gradient_checkpointing,
        remove_unused_columns=False,
        report_to="none",
        **{eval_key: "epoch"},
    )
    trainer_params = inspect.signature(Trainer.__init__).parameters
    tokenizer_key = "processing_class" if "processing_class" in trainer_params else "tokenizer"
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=EncodedDataset(train_records),
        eval_dataset=EncodedDataset(validation_records),
        data_collator=collate,
        **{tokenizer_key: tokenizer},
    )
    trainer.train()
    # With --lora this saves only the adapter; evaluate() handles that.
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
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "weight_decay": args.weight_decay,
        "max_source_length": args.max_source_length,
        "max_target_length": args.max_target_length,
        "logging_steps": args.logging_steps,
        "fp16": args.fp16,
        "bf16": args.bf16,
        "gradient_checkpointing": args.gradient_checkpointing,
        "lora": args.lora,
        "lora_r": args.lora_r if args.lora else None,
        "system_prompt": SYSTEM_PROMPT,
        "task_instruction": TASK_INSTRUCTIONS[args.task],
        "train_file": str(train_path),
        "train_sha256": sha256_file(train_path),
        "validation_file": str(validation_path),
        "validation_sha256": sha256_file(validation_path),
        "transformers_version": __import__("transformers").__version__,
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(config, indent=2))


def evaluate(args: argparse.Namespace) -> None:
    records_path = args.data_file or default_data_file(args.task, args.split)
    records = read_records(records_path, args.task)
    sources = [record["source"] for record in records]
    references = [record["reference"] for record in records]

    if args.model_path.lower() == "copy":
        predictions = sources.copy()
        device = "cpu"
    else:
        (
            torch,
            _,
            AutoModelForCausalLM,
            AutoTokenizer,
            _,
            _,
        ) = load_transformers()
        set_seed(args.seed)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        # Left padding is required for batched generation with decoder-only models.
        tokenizer = prepare_tokenizer(
            AutoTokenizer.from_pretrained(args.model_path, padding_side="left")
        )
        if (Path(args.model_path) / "adapter_config.json").exists():
            try:
                from peft import AutoPeftModelForCausalLM
            except ImportError as error:
                raise RuntimeError("LoRA checkpoint requires peft") from error
            model = AutoPeftModelForCausalLM.from_pretrained(
                args.model_path, torch_dtype=dtype
            ).merge_and_unload()
        else:
            # Works for fine-tuned dirs *and* plain hub ids (zero-shot Llama).
            model = AutoModelForCausalLM.from_pretrained(
                args.model_path, torch_dtype=dtype
            )
        model.config.pad_token_id = tokenizer.pad_token_id
        model.to(device)
        model.eval()
        predictions = []
        for start in range(0, len(sources), args.batch_size):
            batch = sources[start : start + args.batch_size]
            prompts = [
                build_prompt(
                    tokenizer,
                    truncate_source(tokenizer, source, args.max_source_length),
                    args.task,
                )
                for source in batch
            ]
            inputs = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            ).to(device)
            with torch.no_grad():
                output = model.generate(
                    **inputs,
                    max_new_tokens=args.max_target_length,
                    num_beams=args.num_beams,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    pad_token_id=tokenizer.pad_token_id,
                )
            # Drop the prompt; keep only newly generated tokens.
            generated = output[:, inputs["input_ids"].shape[1] :]
            predictions.extend(
                text.strip()
                for text in tokenizer.batch_decode(generated, skip_special_tokens=True)
            )

    metrics = calculate_metrics(
        sources, predictions, references, args.metrics, device
    )
    prediction_path = Path(
        args.predictions or f"results/{args.task}_{args.split}_predictions.csv"
    )
    metrics_path = Path(
        args.metrics_output or f"results/{args.task}_{args.split}_metrics.json"
    )
    write_predictions(prediction_path, records, predictions)
    metrics_payload = {
        "task": args.task,
        "split": args.split,
        "model": args.model_path,
        "data_file": str(records_path),
        "data_sha256": sha256_file(records_path),
        "example_count": len(records),
        "metrics": metrics,
        "metric_versions": {
            name: importlib.metadata.version(
                {"bleu": "sacrebleu", "bertscore": "bert-score", "lens": "lens-metric"}[name]
            )
            for name in args.metrics
            if name != "sari"
        },
        "sari_definition": (
            "local implementation; lowercase whitespace tokens; "
            "sentence-level mean; one reference; 1-4 gram orders"
            if "sari" in args.metrics
            else None
        ),
        "evaluation_settings": {
            "seed": args.seed,
            "batch_size": args.batch_size,
            "max_source_length": args.max_source_length,
            "max_target_length": args.max_target_length,
            "num_beams": args.num_beams,
        },
        "python_version": platform.python_version(),
        "predictions_file": str(prediction_path),
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(
        json.dumps(metrics_payload, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics_payload, indent=2))


def add_common_task_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--task", choices=("sentence", "document"), required=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Fine-tune a Llama baseline")
    add_common_task_arguments(train_parser)
    train_parser.add_argument("--model-name", default=DEFAULT_MODEL)
    train_parser.add_argument("--revision", help="Optional immutable Hugging Face revision")
    train_parser.add_argument("--train-file", type=Path)
    train_parser.add_argument("--validation-file", type=Path)
    train_parser.add_argument("--output-dir", required=True)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--epochs", type=float, default=3.0)
    train_parser.add_argument(
        "--learning-rate", type=float,
        help="default: 2e-4 with --lora, 1e-5 for full fine-tuning",
    )
    train_parser.add_argument("--batch-size", type=int, default=4)
    train_parser.add_argument("--grad-accum", type=int, default=1)
    train_parser.add_argument("--weight-decay", type=float, default=0.01)
    train_parser.add_argument("--max-source-length", type=int)
    train_parser.add_argument("--max-target-length", type=int)
    train_parser.add_argument("--logging-steps", type=int, default=100)
    train_parser.add_argument("--fp16", action="store_true")
    train_parser.add_argument("--bf16", action="store_true", help="recommended on Ampere+ GPUs")
    train_parser.add_argument("--gradient-checkpointing", action="store_true")
    train_parser.add_argument("--lora", action="store_true", help="LoRA instead of full fine-tuning (needs peft)")
    train_parser.add_argument("--lora-r", type=int, default=16)
    train_parser.set_defaults(func=train)

    eval_parser = subparsers.add_parser(
        "evaluate", help="Generate outputs and calculate automatic metrics"
    )
    add_common_task_arguments(eval_parser)
    eval_parser.add_argument("--split", choices=("val", "test"), required=True)
    eval_parser.add_argument(
        "--model-path", default="copy",
        help="Checkpoint dir (full or LoRA), a hub id for zero-shot, or 'copy'",
    )
    eval_parser.add_argument("--data-file", type=Path)
    eval_parser.add_argument(
        "--metrics", nargs="+",
        choices=("sari", "bleu", "bertscore", "lens"),
        default=("sari", "bleu", "bertscore"),
    )
    eval_parser.add_argument("--predictions", type=Path)
    eval_parser.add_argument("--metrics-output", type=Path)
    eval_parser.add_argument("--seed", type=int, default=42)
    eval_parser.add_argument("--batch-size", type=int, default=8)
    eval_parser.add_argument("--max-source-length", type=int)
    eval_parser.add_argument("--max-target-length", type=int)
    eval_parser.add_argument("--num-beams", type=int, default=4)
    eval_parser.set_defaults(func=evaluate)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command in ("train", "evaluate"):
        args.max_source_length = args.max_source_length or (
            512 if args.task == "sentence" else 1024
        )
        args.max_target_length = args.max_target_length or (
            128 if args.task == "sentence" else 256
        )
    if args.command == "train" and args.learning_rate is None:
        args.learning_rate = 2e-4 if args.lora else 1e-5
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be positive")
    args.func(args)


if __name__ == "__main__":
    main()
