from __future__ import annotations

import argparse
import json
import mimetypes
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "baseline"))

from gpt_baseline import prepare_tokenizer, prompt_ids

from assistant import AUDIENCES, Assistant

STATIC_DIR = Path(__file__).resolve().parent / "web" / "dist"
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")
MAX_INPUT_CHARS = 6000
MODEL_NAMES = {"bart": "BART-base", "gpt2": "GPT-2 medium"}


def load_tokenizer(path: Path):
    try:
        return AutoTokenizer.from_pretrained(path)
    except (OSError, ValueError):
        base = json.loads((path / "config.json").read_text(encoding="utf-8")).get("_name_or_path")
        if not base or Path(base).resolve() == path.resolve():
            raise
        return AutoTokenizer.from_pretrained(base)


class Simplifier:
    def __init__(self, model_id: str, path: Path, device: str, num_beams: int, max_source_length: int, max_target_length: int):
        self.id = model_id
        self.device = device
        self.num_beams = num_beams
        self.max_source_length = max_source_length
        self.max_target_length = max_target_length
        self.seq2seq = bool(getattr(AutoConfig.from_pretrained(path), "is_encoder_decoder", False))
        self.tokenizer = load_tokenizer(path)
        if self.seq2seq:
            self.model = AutoModelForSeq2SeqLM.from_pretrained(path)
        else:
            self.tokenizer = prepare_tokenizer(self.tokenizer)
            self.model = AutoModelForCausalLM.from_pretrained(path)
        self.model.to(device).eval()
        self.name = path.name
        self.task = "sentence"
        for config_path in (path / "run_config.json", path.parent / "run_config.json"):
            if config_path.exists():
                run_config = json.loads(config_path.read_text(encoding="utf-8"))
                self.name = run_config.get("model_name", self.name)
                self.task = run_config.get("task", self.task)
                break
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


def collect_results() -> list[dict]:
    rows = []
    for path in sorted((ROOT / "baseline").glob("*/*_metrics.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        parts = path.parent.name.split("_")
        run = parts[-1] if parts[-1].isdigit() else ""
        label = MODEL_NAMES.get(parts[0].lower(), parts[0])
        metrics = data.get("metrics", {})
        rows.append({
            "label": f"{label} (beh {run})" if run else label,
            "folder": path.parent.name,
            "task": data.get("task"),
            "split": data.get("split"),
            "examples": data.get("example_count"),
            "sari": metrics.get("sari"),
            "bleu": metrics.get("bleu"),
            "bertscore": metrics.get("bertscore_f1"),
        })
    return rows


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
    parser.add_argument("--model", action="append", required=True, metavar="NAME=PATH", help="Trained checkpoint, can be repeated")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--max-source-length", type=int, default=512)
    parser.add_argument("--max-target-length", type=int, default=128)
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
        simplifiers[name] = Simplifier(name, Path(path), device, args.num_beams, args.max_source_length, args.max_target_length)
        print(f"Loaded {name} ({simplifiers[name].info()['kind']}, {device})", flush=True)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(simplifiers, Assistant(args.ollama, args.llm)))
    print(f"Serving on http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
