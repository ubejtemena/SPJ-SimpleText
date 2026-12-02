# BART v2: BART-large biomedical simplification

This is a separate experiment from `baseline/`. It upgrades the current
`facebook/bart-base` baseline to `facebook/bart-large`, while retaining the
same Cochrane sentence/document data conventions. The larger model is an
experiment to compare, not a guarantee of better results; it needs more GPU
memory and compute.

Run commands from the repository root. Install PyTorch separately with a build
appropriate for your hardware, then install the experiment dependencies:

```powershell
python -m pip install -r bart-v2/requirements.txt
```

## Fine-tuning

Fine-tune sentence simplification (defaults: 3 epochs, batch size 1,
accumulation 8, source length 512, target length 128):

```powershell
python bart-v2/train.py --task sentence --fp16
```

Fine-tune document simplification (source length 1024, target length 256):

```powershell
python bart-v2/train.py --task document --fp16
```

Training evaluates generated outputs on the full validation split after every
epoch, logs SARI and BLEU, and retains the checkpoint with the highest
validation SARI. The final model and run metadata are saved under
`bart-v2/checkpoints/<task>/`. Do not select settings using test results.

For a quick pipeline smoke test, use:

```powershell
python bart-v2/train.py --task sentence --train-limit 16 `
  --validation-limit 8 --max-steps 2 `
  --output-dir bart-v2/checkpoints/smoke
```

These small subsets are not suitable for reporting experiment results.

## Evaluation and testing

Evaluate the best checkpoint on validation while tuning:

```powershell
python bart-v2/evaluate.py --task sentence --split val `
  --model-path bart-v2/checkpoints/sentence
```

After selecting the model and settings using validation only, run the held-out
test evaluation:

```powershell
python bart-v2/evaluate.py --task sentence --split test `
  --model-path bart-v2/checkpoints/sentence
```

Use `--task document` for document-level data. Evaluation saves predictions,
metrics, data hash, generation settings, and empty-output/deletion counts under
`bart-v2/results/<task>_<split>/`. SARI and BLEU are enabled by default;
`--metrics sari bleu bertscore` adds BERTScore. For limited-memory GPUs, use
batch size 1, enable `--fp16` during training, or reduce sequence lengths
consistently and record the changed settings.

Use the same split and metric definitions when comparing with the BART-base
baseline. Document inputs longer than the configured maximum are truncated;
report this limitation with results.
