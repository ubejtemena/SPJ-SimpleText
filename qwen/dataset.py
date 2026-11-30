import ast
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = {"sentence": "cochraneauto_sents_{split}.csv", "document": "cochrane_docs_{split}.csv"}
LIMITS = {"sentence": (512, 128), "document": (1024, 256)}
DELETE_TOKEN = "DELETE"


def load_records(task, split, limit=0):
    path = ROOT / "data" / FILES[task].format(split=split)
    records = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            source = (row.get("complex") or "").strip()
            if task == "sentence":
                value = ast.literal_eval(row["simple"])
                if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
                    raise ValueError(f"Invalid sentence target in {path}")
                reference = " ".join(x.strip() for x in value if x.strip())
            else:
                reference = (row.get("simple") or "").strip()
            if not source:
                raise ValueError(f"Empty source in {path}")
            if task == "document" and not reference:
                raise ValueError(f"Empty document reference in {path}")
            records.append({"pair_id": row.get("pair_id", ""), "source": source, "reference": reference})
            if limit and len(records) >= limit:
                break
    if not records:
        raise ValueError(f"No records in {path}")
    return records


def messages(source, task):
    if task == "sentence":
        system = (
            "Rewrite the biomedical sentence in plain English for non-specialists. "
            "Preserve medical facts, numbers, uncertainty and conclusions. Do not invent facts. "
            "Return only the rewritten sentence, without headings, lists, Markdown or commentary. "
            "If the sentence should be omitted entirely from a lay summary, output exactly DELETE."
        )
        request = "Simplify this biomedical sentence:\n\n"
    else:
        system = (
            "Rewrite the medical research abstract as a clear, concise lay summary for non-specialists. "
            "Keep the important findings, medical facts, numbers when relevant, uncertainty and conclusions. "
            "You may shorten less important details but must not invent or alter findings. "
            "Return only plain prose, without headings, bullet points, Markdown or commentary."
        )
        request = "Write a plain-English lay summary of this medical research abstract:\n\n"
    return [{"role": "system", "content": system}, {"role": "user", "content": request + source}]


def prompt_ids(tokenizer, source, task, max_prompt_tokens):
    if max_prompt_tokens < 1:
        raise ValueError("max_prompt_tokens must be positive")
    base = messages("", task)
    prefix = tokenizer.apply_chat_template(base, tokenize=True, add_generation_prompt=True, enable_thinking=False)
    full = tokenizer.apply_chat_template(messages(source, task), tokenize=True, add_generation_prompt=True, enable_thinking=False)
    # Preserve system and chat template, truncate source from the end rather than losing instructions.
    # The source is inserted just before the final user/assistant chat-template suffix.
    source_ids = tokenizer(source, add_special_tokens=False)["input_ids"]
    empty_user = tokenizer.apply_chat_template(messages("", task), tokenize=True, add_generation_prompt=True, enable_thinking=False)
    # Locate the source span in the complete chat-template encoding. In ordinary Qwen3 templates
    # source tokenization is contiguous; if boundary tokenization differs, use token budgeting
    # by searching for the largest source prefix whose complete prompt fits.
    if len(full) <= max_prompt_tokens:
        return full
    if len(empty_user) >= max_prompt_tokens:
        raise ValueError(f"Prompt budget {max_prompt_tokens} too small for instruction ({len(empty_user)} tokens)")
    lo, hi = 0, len(source_ids)
    best = None
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate_source = tokenizer.decode(source_ids[:mid], skip_special_tokens=False)
        candidate = tokenizer.apply_chat_template(messages(candidate_source, task), tokenize=True, add_generation_prompt=True, enable_thinking=False)
        if len(candidate) <= max_prompt_tokens:
            best = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    if best is None:
        raise ValueError("Unable to fit chat prompt in token budget")
    return best


def answer_end_token_id(tokenizer):
    end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(end_id, int) and end_id != tokenizer.unk_token_id:
        return end_id
    return tokenizer.eos_token_id


def encode_records(records, tokenizer, task, max_prompt_tokens, max_target_tokens):
    if max_target_tokens < 2:
        raise ValueError("max_target_tokens must be >= 2")
    encoded = []
    end_id = answer_end_token_id(tokenizer)
    for row in records:
        prefix = prompt_ids(tokenizer, row["source"], task, max_prompt_tokens)
        answer = row["reference"] if row["reference"] else DELETE_TOKEN
        suffix = tokenizer(answer, add_special_tokens=False, truncation=True, max_length=max_target_tokens - 1)["input_ids"]
        suffix.append(end_id)
        ids = prefix + suffix
        encoded.append({"input_ids": ids, "attention_mask": [1] * len(ids), "labels": [-100] * len(prefix) + suffix})
    return encoded


class RecordDataset:
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


class CompletionCollator:
    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, features):
        import torch
        size = max(len(row["input_ids"]) for row in features)
        result = {"input_ids": [], "attention_mask": [], "labels": []}
        for row in features:
            n = size - len(row["input_ids"])
            result["input_ids"].append(row["input_ids"] + [self.pad_token_id] * n)
            result["attention_mask"].append(row["attention_mask"] + [0] * n)
            result["labels"].append(row["labels"] + [-100] * n)
        return {key: torch.tensor(value, dtype=torch.long) for key, value in result.items()}
