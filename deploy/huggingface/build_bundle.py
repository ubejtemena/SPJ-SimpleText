import argparse
import sys
import tempfile
import zipfile
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "demo"))

from server import RESULT_FILES
CODE = ["demo/server.py", "demo/assistant.py", "baseline/baseline.py", "baseline/gpt_baseline.py", "baseline/nonempty_metrics.json", "llama/baseline_llama.py", "qwen-baseline/baseline.py", "qwen/dataset.py"]
WEB = ["index.html", "package.json", "package-lock.json", "tsconfig.json", "vite.config.ts"]
WEB_DIRS = ["src", "public", "dist"]


def files_to_pack(models: list[Path]):
    for name in CODE:
        yield ROOT / name, name
    for pattern in RESULT_FILES:
        for path in sorted(ROOT.glob(pattern)):
            yield path, path.relative_to(ROOT).as_posix()
    web = ROOT / "demo" / "web"
    for name in WEB:
        yield web / name, f"demo/web/{name}"
    for folder in WEB_DIRS:
        for path in sorted((web / folder).rglob("*")):
            if path.is_file():
                yield path, path.relative_to(ROOT).as_posix()
    for model in models:
        for path in sorted(model.iterdir()):
            if path.is_file() and path.name not in ("model.safetensors", "training_args.bin"):
                yield path, f"runs/{model.name}/{path.name}"


def main():
    parser = argparse.ArgumentParser(description="Build deployment-bundle.zip for the Hugging Face Space.")
    parser.add_argument("--runs", default=str(ROOT / "runs"))
    parser.add_argument("--local-model", action="append", default=None, help="Checkpoint folder in runs/, the free Space fits one GPT-2 medium")
    parser.add_argument("--output", default=str(Path(__file__).resolve().parent / "deployment-bundle.zip"))
    args = parser.parse_args()
    models = [Path(args.runs) / name for name in args.local_model or ["gpt2-medium-sentence"]]
    if not (ROOT / "demo" / "web" / "dist" / "index.html").exists():
        raise SystemExit("Build the web app first: cd demo/web && npm install && npm run build")
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(args.output, "w") as bundle:
        for model in models:
            weights = {name: tensor.half() if tensor.is_floating_point() else tensor for name, tensor in load_file(model / "model.safetensors").items()}
            fp16 = Path(tmp) / f"{model.name}.safetensors"
            save_file(weights, fp16, metadata={"format": "pt"})
            bundle.write(fp16, f"runs/{model.name}/model.safetensors", compress_type=zipfile.ZIP_STORED)
        for path, name in files_to_pack(models):
            bundle.write(path, name, compress_type=zipfile.ZIP_DEFLATED)
    print("written", args.output)


if __name__ == "__main__":
    main()
