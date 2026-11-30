import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from transformers import Trainer, TrainingArguments

from dataset import CompletionCollator, LIMITS, RecordDataset, encode_records, load_records
from model import MODEL_NAME, load_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=list(LIMITS), required=True)
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--output-dir")
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=0)
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=int, default=16)
    parser.add_argument("--max-prompt-tokens", type=int)
    parser.add_argument("--max-target-tokens", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--eval-steps", type=int, default=100)

    args = parser.parse_args()

    input_limit, output_limit = LIMITS[args.task]
    args.max_prompt_tokens = args.max_prompt_tokens or input_limit
    args.max_target_tokens = args.max_target_tokens or output_limit

    if args.max_target_tokens < 2 or args.max_prompt_tokens < 1:
        parser.error("Token limits must be positive; target limit must be at least 2")

    if args.eval_steps < 1:
        parser.error("--eval-steps must be at least 1")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    output = Path(args.output_dir or f"qwen/checkpoints/v2_{args.task}")
    output.mkdir(parents=True, exist_ok=True)

    print(f"Task: {args.task}")
    print(f"Input tokens: {args.max_prompt_tokens}")
    print(f"Output tokens: {args.max_target_tokens}")
    print(f"Epochs: {args.epochs}")
    print(f"Learning rate: {args.lr}")

    model, tokenizer = load_model(args.model, training=True, rank=args.rank, alpha=args.alpha)

    train_rows = load_records(args.task, "train", args.train_limit)
    val_rows = load_records(args.task, "val", args.val_limit)

    train_data = RecordDataset(
        encode_records(train_rows, tokenizer, args.task, args.max_prompt_tokens, args.max_target_tokens)
    )

    val_data = RecordDataset(
        encode_records(val_rows, tokenizer, args.task, args.max_prompt_tokens, args.max_target_tokens)
    )

    eval_steps = min(args.eval_steps, args.max_steps) if args.max_steps > 0 else args.eval_steps

    config = TrainingArguments(
        output_dir=str(output),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        fp16=True,
        bf16=False,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=eval_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=10,
        report_to="none",
        seed=args.seed,
        remove_unused_columns=False,
        dataloader_pin_memory=False,
    )

    trainer = Trainer(
        model=model,
        args=config,
        train_dataset=train_data,
        eval_dataset=val_data,
        data_collator=CompletionCollator(tokenizer.pad_token_id),
    )

    print(f"Training samples: {len(train_rows)}")
    print(f"Validation samples: {len(val_rows)}")
    print(f"Evaluation interval: {eval_steps} steps")

    trainer.train()

    print(f"Best checkpoint: {trainer.state.best_model_checkpoint}")
    print(f"Best validation loss: {trainer.state.best_metric}")

    adapter_path = output / "adapter"

    trainer.save_model(str(adapter_path))
    tokenizer.save_pretrained(str(adapter_path))

    run_config = {
        **vars(args),
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "effective_eval_steps": eval_steps,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_validation_loss": trainer.state.best_metric,
    }

    (output / "run_config.json").write_text(
        json.dumps(run_config, indent=2),
        encoding="utf-8",
    )

    print(f"Saved best adapter: {adapter_path}")


if __name__ == "__main__":
    main()
