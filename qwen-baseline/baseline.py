"""Reproducible Qwen3-4B baselines for Cochrane text simplification."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import importlib.metadata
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
DEFAULT_MODEL = "Qwen/Qwen3-4B"
MODULE_ROOT = Path(__file__).resolve().parent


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


SYSTEM_PROMPT = (
    "Simplify the following scientific medical text for a general audience. "
    "Preserve its meaning. Return only the simplified text."
)


def load_transformers():
    import torch
    from transformers import (
        AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
        Trainer, TrainingArguments,
    )
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    return (torch, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
            Trainer, TrainingArguments, LoraConfig, PeftModel,
            get_peft_model, prepare_model_for_kbit_training)


def load_model(model_name, revision=None, adapter=None, training=False, rank=8, alpha=16):
    (torch, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
     _, _, LoraConfig, PeftModel, get_peft_model,
     prepare_model_for_kbit_training) = load_transformers()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required. Use the existing WSL GPU environment.")
    tokenizer = AutoTokenizer.from_pretrained(adapter or model_name, revision=None if adapter else revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right" if training else "left"
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name, revision=revision, quantization_config=quantization,
        device_map={"": 0}, dtype=torch.float16, low_cpu_mem_usage=True,
    )
    resolved_revision = getattr(model.config, "_commit_hash", None) or revision
    model.config.use_cache = not training
    if training:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        model = get_peft_model(model, LoraConfig(
            r=rank, lora_alpha=alpha, lora_dropout=0.05, bias="none",
            task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            revision=resolved_revision,
        ))
        model.enable_input_require_grads()
        model.print_trainable_parameters()
    elif adapter:
        model = PeftModel.from_pretrained(model, adapter)
    return model, tokenizer, resolved_revision


def end_token_id(tokenizer):
    token = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if token is None or token == tokenizer.unk_token_id:
        raise ValueError("Expected the Qwen chat end token <|im_end|>.")
    return token


def prompt_ids(tokenizer, source, max_source_length):
    def render(text):
        return list(tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT},
             {"role": "user", "content": text}],
            tokenize=True, add_generation_prompt=True, enable_thinking=False,
        ))

    ids = render(source)
    if len(ids) <= max_source_length:
        return ids, False
    source_tokens = tokenizer.encode(source, add_special_tokens=False)
    # Truncate source text, never the chat template / assistant prefix.
    low, high = 0, len(source_tokens)
    best = render("")
    if len(best) >= max_source_length:
        raise ValueError("Source token budget is too small for the prompt.")
    while low <= high:
        mid = (low + high) // 2
        text = tokenizer.decode(source_tokens[:mid], skip_special_tokens=False)
        candidate = render(text)
        if len(candidate) <= max_source_length:
            best = candidate
            low = mid + 1
        else:
            high = mid - 1
    return best, True


def tokenize_records(records, tokenizer, max_source_length, max_target_length, include_targets=True):
    items = []
    report = {"source_truncated": 0, "target_truncated": 0, "empty_targets": 0}
    eos = end_token_id(tokenizer)
    for record in records:
        prompt, truncated = prompt_ids(tokenizer, record["source"], max_source_length)
        report["source_truncated"] += int(truncated)
        item = {"input_ids": prompt, "attention_mask": [1] * len(prompt)}
        if include_targets:
            body = tokenizer.encode(record["reference"], add_special_tokens=False)
            report["empty_targets"] += int(not record["reference"])
            report["target_truncated"] += int(len(body) + 1 > max_target_length)
            completion = body[:max_target_length - 1] + [eos]
            item["input_ids"] = prompt + completion
            item["attention_mask"] = [1] * len(item["input_ids"])
            item["labels"] = [-100] * len(prompt) + completion
        items.append(item)
    return items, report


class CompletionCollator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, items):
        import torch
        length = max(len(item["input_ids"]) for item in items)
        batch = {key: [] for key in ("input_ids", "attention_mask", "labels")}
        for item in items:
            padding = length - len(item["input_ids"])
            batch["input_ids"].append(item["input_ids"] + [self.pad_id] * padding)
            batch["attention_mask"].append(item["attention_mask"] + [0] * padding)
            batch["labels"].append(item["labels"] + [-100] * padding)
        return {key: torch.tensor(value, dtype=torch.long) for key, value in batch.items()}


def inference_batch(items, pad_id, device):
    import torch
    length = max(len(item["input_ids"]) for item in items)
    ids, masks = [], []
    for item in items:
        padding = length - len(item["input_ids"])
        ids.append([pad_id] * padding + item["input_ids"])
        masks.append([0] * padding + item["attention_mask"])
    return {"input_ids": torch.tensor(ids, device=device),
            "attention_mask": torch.tensor(masks, device=device)}


def decode_predictions(tokenizer, output, prompt_width):
    return [text.strip() for text in tokenizer.batch_decode(
        output[:, prompt_width:], skip_special_tokens=True
    )]


def sample_records(records, limit, seed):
    if limit <= 0 or limit >= len(records):
        return records
    indices = sorted(random.Random(seed).sample(range(len(records)), limit))
    return [records[i] for i in indices]


def train(args: argparse.Namespace) -> None:
    (torch, _, _, _, Trainer, TrainingArguments, *_) = load_transformers()
    from torch.utils.data import Dataset
    from transformers.trainer_utils import get_last_checkpoint
    set_seed(args.seed)
    train_path = args.train_file or default_data_file(args.task, "train")
    validation_path = args.validation_file or default_data_file(args.task, "val")
    train_records = read_records(train_path, args.task)
    validation_records = sample_records(read_records(validation_path, args.task), args.validation_limit, args.seed)
    train_ids = {row["pair_id"] for row in train_records if row["pair_id"]}
    val_ids = {row["pair_id"] for row in validation_records if row["pair_id"]}
    if train_ids & val_ids:
        raise ValueError("Train and validation pair_id overlap.")
    output_dir = Path(args.output_dir)
    training_dir = output_dir / "training"
    config_path = output_dir / "run_config.json"
    if args.resume:
        if not config_path.is_file() or not training_dir.is_dir():
            raise ValueError("No previous run to resume.")
        checkpoint = get_last_checkpoint(str(training_dir))
        if checkpoint is None:
            raise ValueError("No Trainer checkpoint to resume.")
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        if previous.get("status") == "completed":
            raise ValueError("Training already completed. Use evaluate instead.")
    else:
        if output_dir.exists() and any(output_dir.iterdir()):
            raise ValueError("Output directory is not empty. Choose a new directory or --resume.")
        checkpoint, previous = None, None
    config = {
        "task": args.task, "model_name": args.model_name,
        "requested_revision": args.revision, "seed": args.seed,
        "epochs": args.epochs, "learning_rate": args.learning_rate,
        "batch_size": args.batch_size, "gradient_accumulation_steps": args.gradient_accumulation,
        "effective_batch_size": args.batch_size * args.gradient_accumulation,
        "weight_decay": args.weight_decay, "max_source_length": args.max_source_length,
        "max_target_length": args.max_target_length, "logging_steps": args.logging_steps,
        "fp16": args.fp16, "lora_rank": args.rank, "lora_alpha": args.alpha,
        "max_steps": args.max_steps, "validation_limit": args.validation_limit,
        "train_file": str(train_path), "train_sha256": sha256_file(train_path),
        "validation_file": str(validation_path), "validation_sha256": sha256_file(validation_path),
        "train_count": len(train_records), "validation_count": len(validation_records),
        "system_prompt": SYSTEM_PROMPT,
        "transformers_version": __import__("transformers").__version__,
        "torch_version": str(torch.__version__), "python_version": platform.python_version(),
    }
    if previous and any(previous.get(k) != v for k, v in config.items()):
        raise ValueError("Resume settings or data differ from the original run.")
    revision = previous.get("model_revision") if previous else args.revision
    model, tokenizer, resolved_revision = load_model(
        args.model_name, revision=revision, training=True, rank=args.rank, alpha=args.alpha,
    )

    class EncodedDataset(Dataset):
        def __init__(self, records, name):
            self.items, report = tokenize_records(
                records, tokenizer, args.max_source_length, args.max_target_length, True
            )
            print(name, len(self.items), report, flush=True)
        def __len__(self):
            return len(self.items)
        def __getitem__(self, index):
            return self.items[index]

    train_dataset = EncodedDataset(train_records, "Train")
    validation_dataset = EncodedDataset(validation_records, "Validation")
    output_dir.mkdir(parents=True, exist_ok=True)
    config.update(model_revision=resolved_revision, status="training",
                  created_utc=datetime.now(timezone.utc).isoformat())
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    # The full experiment uses epoch evaluation as in BART. A pilot evaluates
    # and saves at its final optimizer step, even before the first full epoch.
    strategy = "steps" if args.max_steps > 0 else "epoch"
    pilot_settings = {"eval_steps": args.max_steps, "save_steps": args.max_steps} if args.max_steps > 0 else {}
    training_args = TrainingArguments(
        output_dir=str(training_dir), num_train_epochs=args.epochs,
        max_steps=args.max_steps, learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation,
        weight_decay=args.weight_decay, eval_strategy=strategy, save_strategy=strategy,
        logging_strategy="steps", logging_steps=args.logging_steps, save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        seed=args.seed, data_seed=args.seed, fp16=args.fp16, report_to="none",
        gradient_checkpointing=True, optim="adamw_torch", lr_scheduler_type="linear",
        prediction_loss_only=True, remove_unused_columns=False, **pilot_settings,
    )
    trainer = Trainer(
        model=model, args=training_args, train_dataset=train_dataset,
        eval_dataset=validation_dataset, processing_class=tokenizer,
        data_collator=CompletionCollator(tokenizer.pad_token_id),
    )
    # No custom loss: Transformers' standard causal language modeling CE.
    trainer.train(resume_from_checkpoint=checkpoint)
    if trainer.state.best_model_checkpoint is None:
        raise RuntimeError("No best validation checkpoint was recorded.")
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    trainer.state.save_to_json(str(output_dir / "trainer_state.json"))
    config.update(status="completed", best_checkpoint=trainer.state.best_model_checkpoint,
                  best_validation_loss=trainer.state.best_metric)
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(config, indent=2), flush=True)


def emission_statistics(sources, predictions, references):
    gold_empty = [not text.strip() for text in references]
    pred_empty = [not text.strip() for text in predictions]
    return {
        "gold_empty": sum(gold_empty), "predicted_empty": sum(pred_empty),
        "correct_deletions": sum(g and p for g, p in zip(gold_empty, pred_empty)),
        "wrong_omissions": sum(not g and p for g, p in zip(gold_empty, pred_empty)),
        "extra_emissions": sum(g and not p for g, p in zip(gold_empty, pred_empty)),
        "correct_nonempty": sum(not g and not p for g, p in zip(gold_empty, pred_empty)),
        "exact_source_copies": sum(s.strip() == p.strip() for s, p in zip(sources, predictions)),
    }


def evaluate(args: argparse.Namespace) -> None:
    records_path = args.data_file or default_data_file(args.task, args.split)
    if args.split == "test" and args.limit:
        raise ValueError("Final test evaluation must use the full test split.")
    records = sample_records(read_records(records_path, args.task), args.limit, args.seed)
    sources = [record["source"] for record in records]
    references = [record["reference"] for record in records]
    model_revision = None
    prompt_report = None
    if args.model_path.lower() == "copy":
        predictions = sources.copy()
        device = "cpu"
    else:
        import torch
        from transformers import GenerationConfig
        from peft import PeftConfig
        set_seed(args.seed)
        model_path = Path(args.model_path)
        adapter = None
        revision = args.revision
        if (model_path / "adapter_config.json").is_file():
            adapter = str(model_path)
            peft_config = PeftConfig.from_pretrained(adapter)
            model_name = peft_config.base_model_name_or_path
            revision = revision or peft_config.revision
            config_file = model_path / "run_config.json"
            if config_file.is_file():
                config = json.loads(config_file.read_text(encoding="utf-8"))
                if config.get("task") != args.task:
                    raise ValueError("Checkpoint belongs to another task.")
                if config.get("status") != "completed":
                    raise ValueError("Training is not marked completed.")
                if args.revision and config.get("model_revision") and args.revision != config["model_revision"]:
                    raise ValueError("Requested revision differs from the trained base revision.")
                revision = config.get("model_revision") or revision
                if args.max_source_length is None:
                    args.max_source_length = config["max_source_length"]
                if args.max_target_length is None:
                    args.max_target_length = config["max_target_length"]
        elif model_path.exists():
            raise ValueError("Expected a saved QLoRA adapter directory.")
        else:
            model_name = DEFAULT_MODEL if args.model_path == "zero-shot" else args.model_path
        apply_length_defaults(args)
        model, tokenizer, model_revision = load_model(model_name, revision, adapter=adapter)
        device = "cuda"
        model.eval()
        encoded, prompt_report = tokenize_records(
            records, tokenizer, args.max_source_length, args.max_target_length, False
        )
        print("Inference:", len(encoded), prompt_report, flush=True)
        eos = list(dict.fromkeys([end_token_id(tokenizer), tokenizer.eos_token_id]))
        eos = [token for token in eos if token is not None]
        generation = GenerationConfig(
            max_new_tokens=args.max_target_length, num_beams=args.num_beams,
            do_sample=False, eos_token_id=eos, pad_token_id=tokenizer.pad_token_id,
            use_cache=True,
        )
        predictions = []
        for start in range(0, len(encoded), args.batch_size):
            batch = encoded[start:start + args.batch_size]
            inputs = inference_batch(batch, tokenizer.pad_token_id, device)
            with torch.inference_mode():
                output = model.generate(
                    **inputs,
                    generation_config=generation,
                    do_sample=False,
                    temperature=1.0,
                    top_p=1.0,
                    top_k=50,
                )
            predictions.extend(decode_predictions(tokenizer, output, inputs["input_ids"].shape[1]))
            if len(predictions) % 20 == 0 or len(predictions) == len(records):
                print(f"Qwen inference: {len(predictions)}/{len(records)}", flush=True)
        del model, inputs, output
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    apply_length_defaults(args)
    prediction_path = Path(args.predictions or MODULE_ROOT / "results" / f"{args.task}_{args.split}_predictions.csv")
    metrics_path = Path(args.metrics_output or MODULE_ROOT / "results" / f"{args.task}_{args.split}_metrics.json")
    # Save generation results before loading the separate metric model.
    write_predictions(prediction_path, records, predictions)
    emission = emission_statistics(sources, predictions, references)
    print("Output statistics:", json.dumps(emission, indent=2), flush=True)
    metrics = calculate_metrics(sources, predictions, references, args.metrics, device)
    nonempty_indices = [i for i, reference in enumerate(references) if reference.strip()]
    nonempty_metrics = calculate_metrics(
        [sources[i] for i in nonempty_indices], [predictions[i] for i in nonempty_indices],
        [references[i] for i in nonempty_indices], args.metrics, device,
    ) if args.task == "sentence" and nonempty_indices else (metrics.copy() if nonempty_indices else {})
    metrics_payload = {
        "task": args.task,
        "split": args.split,
        "model": args.model_path,
        "data_file": str(records_path),
        "data_sha256": sha256_file(records_path),
        "example_count": len(records),
        "metrics": metrics,
        "reference_nonempty": {"count": len(nonempty_indices), "metrics": nonempty_metrics},
        "output_statistics": emission,
        "model_revision": model_revision,
        "prompt_report": prompt_report,
        "limit": args.limit,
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

    train_parser = subparsers.add_parser("train", help="Fine-tune a Qwen baseline")
    add_common_task_arguments(train_parser)
    train_parser.add_argument("--model-name", default=DEFAULT_MODEL)
    train_parser.add_argument("--revision", help="Optional immutable Hugging Face revision")
    train_parser.add_argument("--train-file", type=Path)
    train_parser.add_argument("--validation-file", type=Path)
    train_parser.add_argument("--output-dir", required=True)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--epochs", type=float, default=3.0)
    train_parser.add_argument("--learning-rate", type=float, default=5e-5)
    train_parser.add_argument("--batch-size", type=int, default=1)
    train_parser.add_argument("--gradient-accumulation", type=int, default=4)
    train_parser.add_argument("--rank", type=int, default=8)
    train_parser.add_argument("--alpha", type=int, default=16)
    train_parser.add_argument("--max-steps", type=int, default=-1)
    train_parser.add_argument("--validation-limit", type=int, default=0)
    train_parser.add_argument("--resume", action="store_true")
    train_parser.add_argument("--weight-decay", type=float, default=0.01)
    train_parser.add_argument("--max-source-length", type=int)
    train_parser.add_argument("--max-target-length", type=int)
    train_parser.add_argument("--logging-steps", type=int, default=100)
    train_parser.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True)
    train_parser.set_defaults(func=train)

    eval_parser = subparsers.add_parser(
        "evaluate", help="Generate outputs and calculate automatic metrics"
    )
    add_common_task_arguments(eval_parser)
    eval_parser.add_argument("--split", choices=("val", "test"), required=True)
    eval_parser.add_argument(
        "--model-path", default="copy", help="Adapter directory, zero-shot, model ID, or copy"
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
    eval_parser.add_argument("--batch-size", type=int, default=1)
    eval_parser.add_argument("--revision")
    eval_parser.add_argument("--limit", type=int, default=0)
    eval_parser.add_argument("--max-source-length", type=int)
    eval_parser.add_argument("--max-target-length", type=int)
    eval_parser.add_argument("--num-beams", type=int, default=4)
    eval_parser.set_defaults(func=evaluate)
    return parser


def apply_length_defaults(args):
    if args.max_source_length is None:
        args.max_source_length = 512 if args.task == "sentence" else 1024
    if args.max_target_length is None:
        args.max_target_length = 128 if args.task == "sentence" else 256
    if args.max_source_length < 64 or args.max_target_length < 2:
        raise ValueError("Invalid source/target token budget.")


def main() -> None:
    args = build_parser().parse_args()
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be positive")
    if args.command == "train":
        apply_length_defaults(args)
        if min(args.gradient_accumulation, args.rank, args.alpha) < 1 or args.epochs <= 0:
            raise SystemExit("Invalid training arguments")
        if args.max_steps != -1 and args.max_steps < 1:
            raise SystemExit("--max-steps must be -1 or positive")
        if args.validation_limit < 0 or (args.validation_limit and args.max_steps == -1):
            raise SystemExit("Validation subsampling is only available for a pilot")
    elif args.limit < 0 or args.num_beams < 1:
        raise SystemExit("Invalid evaluation arguments")
    args.func(args)


if __name__ == "__main__":
    main()
