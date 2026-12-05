from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import shutil
import tempfile
import mimetypes
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from huggingface_hub import file_exists, hf_hub_download, snapshot_download
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "baseline"))

from gpt_baseline import prepare_tokenizer, prompt_ids

from assistant import AUDIENCES, Assistant

STATIC_DIR = Path(__file__).resolve().parent / "web" / "dist"
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")
MAX_INPUT_CHARS = 6000
LABELS = [("bart_large", "BART-large"), ("bart", "BART-base"), ("gpt2", "GPT-2 medium")]
RECOMPUTED = ROOT / "baseline" / "nonempty_metrics.json"
TASK_LIMITS = {"sentence": (512, 128), "document": (1024, 256)}
LLM_BASES = {"llama": ("unsloth/Llama-3.2-3B-Instruct", None), "qwen": ("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c")}
SHARED_BASES: dict[str, dict] = {}
RESULT_FILES = ["baseline/*/*_metrics.json", "bart-v2/*_results/*/metrics.json", "llama/results/*_metrics.json", "qwen-baseline/results/*_metrics.json", "qwen/results/document/*_v2_*/metrics.json"]


def load_tokenizer(source: str):
    try:
        return AutoTokenizer.from_pretrained(source)
    except (OSError, ValueError):
        config = Path(source) / "config.json"
        base = json.loads(config.read_text(encoding="utf-8")).get("_name_or_path") if config.exists() else None
        if not base or Path(base).resolve() == Path(source).resolve():
            raise
        return AutoTokenizer.from_pretrained(base)


class Simplifier:
    def __init__(self, model_id: str, path: Path | str, device: str, num_beams: int, max_source_length: int, max_target_length: int):
        local = Path(path)
        source = str(local) if local.exists() else str(path)
        self.id = model_id
        self.device = device
        self.num_beams = num_beams
        self.max_source_length = max_source_length
        self.max_target_length = max_target_length
        self.seq2seq = bool(getattr(AutoConfig.from_pretrained(source), "is_encoder_decoder", False))
        self.tokenizer = load_tokenizer(source)
        if self.seq2seq:
            self.model = AutoModelForSeq2SeqLM.from_pretrained(source)
        else:
            self.tokenizer = prepare_tokenizer(self.tokenizer)
            self.model = AutoModelForCausalLM.from_pretrained(source)
        self.model.to(device).eval()
        self.name = local.name if local.exists() else source.split("/")[-1]
        self.task = "document" if "document" in self.name.lower() else "sentence"
        for config_path in (local / "run_config.json", local.parent / "run_config.json") if local.exists() else ():
            if config_path.exists():
                run_config = json.loads(config_path.read_text(encoding="utf-8"))
                self.name = run_config.get("model_name", self.name)
                self.task = run_config.get("task", self.task)
                break
        self.max_source_length, self.max_target_length = TASK_LIMITS[self.task]
        self.lock = threading.Lock()

    def info(self) -> dict:
        return {
            "id": self.id,
            "model": self.name,
            "task": self.task,
            "kind": "encoder-decoder" if self.seq2seq else "decoder-only",
        }

    @torch.no_grad()
    def generate(self, source: str) -> str:
        if self.seq2seq:
            inputs = self.tokenizer(source, return_tensors="pt", truncation=True, max_length=self.max_source_length).to(self.device)
            output = self.model.generate(**inputs, max_new_tokens=self.max_target_length, num_beams=self.num_beams, do_sample=False)
            return self.tokenizer.decode(output[0], skip_special_tokens=True).strip()
        ids = prompt_ids(source, self.tokenizer, self.max_source_length)
        input_ids = torch.tensor([ids], device=self.device)
        output = self.model.generate(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            max_new_tokens=self.max_target_length,
            num_beams=self.num_beams,
            do_sample=False,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        return self.tokenizer.decode(output[0, len(ids):], skip_special_tokens=True).split("\n")[0].strip()

    def simplify(self, text: str, mode: str) -> dict:
        start = time.perf_counter()
        parts = [text] if mode == "whole" else [part.strip() for part in SENTENCE_BOUNDARY.split(text) if part.strip()]
        sentences = []
        with self.lock:
            for source in parts:
                output = self.generate(source)
                status = "deleted" if not output else "unchanged" if output == source else "rewritten"
                sentences.append({"source": source, "output": output, "status": status})
        return {
            **self.info(),
            "mode": mode,
            "simplified": " ".join(item["output"] for item in sentences if item["output"]),
            "sentences": sentences,
            "seconds": round(time.perf_counter() - start, 2),
        }


def load_team_module(name: str, relative: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def is_adapter(source: str) -> bool:
    local = Path(source)
    if local.exists():
        return (local / "adapter_config.json").exists()
    return file_exists(source, "adapter_config.json")


def adapter_file(source: str, name: str) -> Path:
    local = Path(source)
    return local / name if local.exists() else Path(hf_hub_download(source, name))


def adapter_dir(source: str) -> str:
    from peft import LoraConfig

    files = Path(source) if Path(source).exists() else Path(snapshot_download(source, allow_patterns=["adapter_*"]))
    config = json.loads((files / "adapter_config.json").read_text(encoding="utf-8"))
    known = {field.name for field in dataclasses.fields(LoraConfig)}
    target = Path(tempfile.mkdtemp(prefix="adapter_"))
    shutil.copy(files / "adapter_model.safetensors", target / "adapter_model.safetensors")
    (target / "adapter_config.json").write_text(json.dumps({key: value for key, value in config.items() if key in known}), encoding="utf-8")
    return str(target)


class AdapterSimplifier(Simplifier):
    def __init__(self, model_id: str, source: str, device: str, num_beams: int):
        from peft import PeftModel

        config = json.loads(adapter_file(source, "adapter_config.json").read_text(encoding="utf-8"))
        run_config = json.loads(adapter_file(source, "run_config.json").read_text(encoding="utf-8"))
        self.id = model_id
        self.device = device
        self.seq2seq = False
        self.family = "qwen" if "qwen" in config.get("base_model_name_or_path", "").lower() else "llama"
        self.task = run_config.get("task", "document" if "document" in source.lower() else "sentence")
        self.name = run_config.get("model_name", config.get("base_model_name_or_path", source))
        self.max_source_length, self.max_target_length = TASK_LIMITS[self.task]
        self.tokenizer = AutoTokenizer.from_pretrained(source)
        if self.family == "llama":
            self.module = load_team_module("llama_baseline", "llama/baseline_llama.py")
            self.tokenizer = self.module.prepare_tokenizer(self.tokenizer)
            self.num_beams = num_beams
            self.eos = self.tokenizer.eos_token_id
        elif self.task == "sentence":
            self.module = load_team_module("qwen_baseline", "qwen-baseline/baseline.py")
            self.num_beams = num_beams
            self.eos = [self.module.end_token_id(self.tokenizer), self.tokenizer.eos_token_id]
        else:
            self.module = load_team_module("qwen_dataset", "qwen/dataset.py")
            self.num_beams = 1
            self.eos = [self.tokenizer.eos_token_id, self.module.answer_end_token_id(self.tokenizer)]
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        shared = SHARED_BASES.get(self.family)
        if shared is None:
            base_name, revision = LLM_BASES[self.family]
            base = AutoModelForCausalLM.from_pretrained(base_name, revision=revision, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
            model = PeftModel.from_pretrained(base, adapter_dir(source), adapter_name=self.task)
            shared = SHARED_BASES[self.family] = {"model": model, "lock": threading.Lock()}
        else:
            shared["model"].load_adapter(adapter_dir(source), adapter_name=self.task)
        shared["model"].to(device).eval()
        self.model = shared["model"]
        self.lock = shared["lock"]

    def prompt(self, source: str) -> list[int]:
        if self.family == "llama":
            text = self.module.truncate_source(self.tokenizer, source, self.max_source_length)
            return self.tokenizer(self.module.build_prompt(self.tokenizer, text, self.task), add_special_tokens=False)["input_ids"]
        if self.task == "sentence":
            return list(self.module.prompt_ids(self.tokenizer, source, self.max_source_length)[0])
        return list(self.module.prompt_ids(self.tokenizer, source, "document", self.max_source_length))

    @torch.no_grad()
    def generate(self, source: str) -> str:
        self.model.set_adapter(self.task)
        ids = self.prompt(source)
        input_ids = torch.tensor([ids], device=self.device)
        output = self.model.generate(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            max_new_tokens=self.max_target_length,
            num_beams=self.num_beams,
            do_sample=False,
            eos_token_id=self.eos,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        answer = self.tokenizer.decode(output[0, len(ids):], skip_special_tokens=True).strip()
        return "" if answer in ("<DELETE>", "DELETE") else answer


def make_simplifier(model_id: str, source: str, device: str, num_beams: int = 4) -> Simplifier:
    if is_adapter(source):
        return AdapterSimplifier(model_id, source, device, num_beams)
    return Simplifier(model_id, source, device, num_beams, *TASK_LIMITS["sentence"])


def result_label(path: Path) -> str:
    folder = path.parent.name
    if folder.startswith("finetuned"):
        return "Qwen3-4B (QLoRA)"
    if folder.startswith("zeroshot"):
        return "Qwen3-4B zero-shot"
    if path.parts[0] == "bart-v2":
        return "BART-large"
    if path.parts[0] == "llama":
        return "Llama-3.2-3B (LoRA)"
    if path.parts[0] == "qwen-baseline":
        return "Qwen3-4B (QLoRA)"
    for prefix, label in LABELS:
        if folder.startswith(prefix):
            run = folder.split("_")[-1]
            return f"{label} (beh {run})" if run.isdigit() else label
    return folder


def collect_results() -> list[dict]:
    recomputed = json.loads(RECOMPUTED.read_text(encoding="utf-8")) if RECOMPUTED.exists() else {}
    rows = []
    for pattern in RESULT_FILES:
        for path in sorted(ROOT.glob(pattern)):
            data = json.loads(path.read_text(encoding="utf-8"))
            metrics = data.get("metrics", {})
            relative = path.relative_to(ROOT)
            same_setup = recomputed.get(f"{relative.parent.name}/all", {})
            rows.append({
                "label": result_label(relative),
                "folder": relative.as_posix(),
                "task": data.get("task"),
                "split": data.get("split"),
                "examples": data.get("example_count") or data.get("count"),
                "sari": metrics.get("sari"),
                "bleu": metrics.get("bleu"),
                "bertscore": same_setup.get("bertscore_f1", metrics.get("bertscore_f1")),
            })
    return sorted(rows, key=lambda row: (row["task"] != "sentence", row["split"] != "test", row["label"]))


def make_handler(simplifiers: dict[str, Simplifier], assistant: Assistant):
    class Handler(BaseHTTPRequestHandler):
        def send_body(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, status: int, payload: dict) -> None:
            self.send_body(status, json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self) -> None:
            if self.path.startswith("/api/info"):
                return self.send_json(200, {"models": [item.info() for item in simplifiers.values()]})
            if self.path.startswith("/api/results"):
                return self.send_json(200, {"results": collect_results()})
            relative = self.path.split("?")[0].lstrip("/") or "index.html"
            target = (STATIC_DIR / relative).resolve()
            if not target.is_relative_to(STATIC_DIR.resolve()) or not target.is_file():
                target = STATIC_DIR / "index.html"
            if not target.is_file():
                return self.send_json(404, {"error": "Front end is not built. Run npm run build in demo/web."})
            self.send_body(200, target.read_bytes(), mimetypes.guess_type(target.name)[0] or "application/octet-stream")

        def do_POST(self) -> None:
            endpoint = self.path.split("?")[0]
            if endpoint not in ("/api/simplify", "/api/analyze", "/api/audience"):
                return self.send_json(404, {"error": "Unknown endpoint."})
            try:
                payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
            except ValueError:
                return self.send_json(400, {"error": "Request body must be JSON."})
            text = str(payload.get("text", "")).strip()
            if endpoint != "/api/simplify":
                return self.assist(endpoint, text, payload)
            mode = "whole" if payload.get("mode") == "whole" else "sentences"
            if not text:
                return self.send_json(400, {"error": "Text is empty."})
            if len(text) > MAX_INPUT_CHARS:
                return self.send_json(413, {"error": f"Text is longer than {MAX_INPUT_CHARS} characters."})
            requested = payload.get("models") or list(simplifiers)[:1]
            unknown = [model_id for model_id in requested if model_id not in simplifiers]
            if unknown:
                return self.send_json(400, {"error": f"Unknown model: {', '.join(unknown)}."})
            self.send_json(200, {"results": [simplifiers[model_id].simplify(text, mode) for model_id in requested]})

        def assist(self, endpoint: str, text: str, payload: dict) -> None:
            if not text or len(text) > MAX_INPUT_CHARS:
                return self.send_json(400, {"error": "Text is empty or too long."})
            try:
                if endpoint == "/api/analyze":
                    return self.send_json(200, assistant.analyze(text))
                kind = payload.get("audience")
                if kind not in AUDIENCES:
                    return self.send_json(400, {"error": "Unknown audience."})
                self.send_json(200, assistant.audience(text, kind))
            except OSError:
                self.send_json(503, {"error": f"Jazykový model {assistant.model} nie je dostupný. Spustite Ollama ({assistant.ollama_url})."})
            except (KeyError, ValueError):
                self.send_json(502, {"error": "Jazykový model vrátil neplatnú odpoveď, skúste to znova."})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Demo web app for medical text simplification.")
    parser.add_argument("--model", action="append", required=True, metavar="NAME=PATH", help="Local checkpoint or Hugging Face model id, can be repeated")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--ollama", default="http://127.0.0.1:11434")
    parser.add_argument("--llm", default="gemma3:4b")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    device = args.device if args.device != "auto" else "cuda" if torch.cuda.is_available() else "cpu"
    simplifiers = {}
    for spec in args.model:
        name, _, path = spec.partition("=")
        if not path:
            name, path = Path(spec).name, spec
        simplifiers[name] = make_simplifier(name, path, device, args.num_beams)
        print(f"Loaded {name} ({simplifiers[name].info()['kind']}, {device})", flush=True)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(simplifiers, Assistant(args.ollama, args.llm)))
    print(f"Serving on http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
