from __future__ import annotations

import json
import os
import sys
import zipfile
from pathlib import Path

import spaces
import gradio as gr
import torch
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from jsonschema import validate
from lmformatenforcer import JsonSchemaParser
from lmformatenforcer.integrations.transformers import build_token_enforcer_tokenizer_data, build_transformers_prefix_allowed_tokens_fn
from transformers import AutoTokenizer, Gemma3ForConditionalGeneration

BASE = Path(__file__).resolve().parent
if (BASE / "deployment-bundle.zip").exists():
    RUNTIME = BASE / ".runtime"
    RUNTIME.mkdir(exist_ok=True)
    with zipfile.ZipFile(BASE / "deployment-bundle.zip") as bundle:
        for item in bundle.infolist():
            target = (RUNTIME / item.filename).resolve()
            if not target.is_relative_to(RUNTIME.resolve()):
                raise ValueError("Invalid bundle path")
        bundle.extractall(RUNTIME)
else:
    RUNTIME = BASE

if (BASE / "site-update.zip").exists():
    with zipfile.ZipFile(BASE / "site-update.zip") as update:
        for item in update.infolist():
            if not (RUNTIME / item.filename).resolve().is_relative_to(RUNTIME.resolve()):
                raise ValueError("Invalid site update path")
        update.extractall(RUNTIME)

sys.path.insert(0, str(RUNTIME / "demo"))
from server import AdapterSimplifier, collect_results, make_simplifier
from assistant import ANALYSIS_SCHEMA, AUDIENCES, Assistant

LIMIT = 2000
MODEL_ID = "unsloth/gemma-3-4b-it"
MODEL_REVISION = "bf46152c47f5dd20b896357cb51abc4c03b8ee8c"
DEVICE = os.environ.get("SPJ_DEVICE", "cuda")
STATIC = RUNTIME / "demo" / "web" / "dist"

MODELS = {
    "BART-base": "nikameskhi21/spj-simpletext-bart-base-sentence",
    "BART-large": "nikameskhi21/spj-simpletext-bart-large-sentence2",
    "GPT-2 medium": RUNTIME / "runs" / "gpt2-medium-sentence",
    "BART-base (dokument)": "nikameskhi21/spj-simpletext-bart-base-document",
    "GPT-2 medium (dokument)": RUNTIME / "runs" / "gpt2-medium-document",
    "Qwen3-4B": "fylypredkin/Qwen3-4B-SimpleText-Sentence",
    "Qwen3-4B (dokument)": "fylypredkin/Qwen3-4B-SimpleText-Document",
}

simplifiers = {
    name: make_simplifier(name, str(source), DEVICE)
    for name, source in MODELS.items()
    if isinstance(source, str) or source.exists()
}
gemma_tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
gemma_model = Gemma3ForConditionalGeneration.from_pretrained(
    MODEL_ID, revision=MODEL_REVISION, torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True, attn_implementation="sdpa",
).to(DEVICE).eval()
tokenizer_data = build_token_enforcer_tokenizer_data(gemma_tokenizer)


def generate(prompt: str, schema_json: str | None, max_new_tokens: int) -> str:
    inputs = gemma_tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(DEVICE)
    options = {}
    if schema_json:
        parser = JsonSchemaParser(json.loads(schema_json))
        options["prefix_allowed_tokens_fn"] = build_transformers_prefix_allowed_tokens_fn(tokenizer_data, parser)
    with torch.inference_mode():
        generated = gemma_model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens, cache_implementation="dynamic", **options)
    return gemma_tokenizer.decode(generated[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()


@spaces.GPU(duration=45)
def generate_short(prompt: str, schema_json: str | None) -> str:
    return generate(prompt, schema_json, 700)


@spaces.GPU(duration=20)
def run_simplifier(model_id: str, text: str, mode: str) -> dict:
    return simplifiers[model_id].simplify(text, mode)


@spaces.GPU(duration=60)
def run_language_model(model_id: str, text: str, mode: str) -> dict:
    return simplifiers[model_id].simplify(text, mode)


class CloudAssistant(Assistant):
    def __init__(self):
        super().__init__("", "Gemma 3 4B IT (Transformers / ZeroGPU)")

    def chat(self, system: str, user: str, schema: dict | None = None) -> str:
        if schema:
            system += "\nVráť JSON podľa tejto schémy: " + json.dumps(schema, ensure_ascii=False)
        messages = [{"role": "user", "content": system + "\n\nText:\n" + user}]
        prompt = gemma_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        schema_json = json.dumps(schema) if schema else None
        result = generate(prompt, schema_json, 1050 if schema is ANALYSIS_SCHEMA else 650) if schema else generate_short(prompt, None)
        if schema:
            validate(json.loads(result), schema)
        return result


assistant = CloudAssistant()
app = gr.Server(title="jednoducho — SimpleText", docs_url=None, redoc_url=None)


def checked_text(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        raise gr.Error("Vložte anglický text.")
    if len(text) > LIMIT:
        raise gr.Error(f"Verejná verzia prijíma najviac {LIMIT} znakov naraz.")
    return text.strip()


@app.api(name="simplify", concurrency_limit=1, concurrency_id="models")
def simplify(text: str, mode: str, models: list[str]) -> dict:
    text = checked_text(text)
    if mode not in ("sentences", "whole") or not models or len(models) > len(simplifiers) or any(model not in simplifiers for model in models):
        raise gr.Error("Neplatný režim alebo model.")
    return {"results": [
        (run_language_model if isinstance(simplifiers[model], AdapterSimplifier) else run_simplifier)(model, text, mode)
        for model in models
    ]}


@app.api(name="analyze", concurrency_limit=1, concurrency_id="models")
@spaces.GPU(duration=75)
def analyze(text: str) -> dict:
    text = checked_text(text)
    try:
        return assistant.analyze(text)
    except (ValueError, KeyError) as error:
        raise gr.Error("Model nedokončil platnú odpoveď. Skúste kratší text.") from error


@app.api(name="audience", concurrency_limit=1, concurrency_id="models")
def audience(text: str, audience: str) -> dict:
    text = checked_text(text)
    if audience not in AUDIENCES:
        raise gr.Error("Neplatná cieľová skupina.")
    return assistant.audience(text, audience)


@app.get("/api/info")
def info():
    return {"models": [item.info() for item in simplifiers.values()]}


@app.get("/api/results")
def results():
    return {"results": collect_results()}


@app.get("/health")
def health():
    return {"status": "ready", "hosting": "Hugging Face ZeroGPU"}


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/favicon.svg")
def favicon():
    return FileResponse(STATIC / "favicon.svg")


app.mount("/assets", StaticFiles(directory=STATIC / "assets"), name="assets")

if __name__ == "__main__":
    app.launch(server_name="0.0.0.0", server_port=7860, show_error=False, ssr_mode=False)


