# Qwen3-4B biomedical simplification

Run from the repository root in WSL Ubuntu with CUDA enabled.

## Install

```bash
source .venv/bin/activate
pip install -r qwen/requirements.txt
```

PyTorch CUDA must already be installed. Check with `python -c "import torch; print(torch.cuda.is_available())"`.

## Smoke test

```bash
python qwen/run_all.py --mode smoke
```

This runs two optimization steps per task and does not produce scientifically useful adapters.

## Zero-shot evaluation

```bash
python qwen/run_all.py --mode zeroshot --split val
```

## Fine-tune all tasks

```bash
python qwen/run_all.py --mode train
```

## Evaluate adapters on validation

```bash
python qwen/run_all.py --mode evaluate --split val
```

Only after selecting settings based on validation, run final test evaluation:

```bash
python qwen/run_all.py --mode evaluate --split test
python qwen/run_all.py --mode zeroshot --split test
```

For a quick 5-example generation test without BERTScore, use:

```bash
python qwen/evaluate.py --task sentence --split val --limit 5 --metrics sari bleu
```

## Caveats

- Qwen3-4B QLoRA on 8GB VRAM is not guaranteed to fit for all settings; reduce max prompt/target tokens if OOM occurs.
- `DELETE` is used as the output for empty references and converted back to an empty prediction for evaluation.
- Sentence/paragraph/document adapters are trained separately.
- This uses the local baseline SARI implementation and BLEU/BERTScore evaluation for comparable within-project metrics.
- Document-level long sources are truncated to the configured prompt token budget; report this limitation.
- The orchestrator runs tasks sequentially, not simultaneously in GPU memory.
