# Cochrane text simplification — Qwen baseline

Direct adaptation of the supplied BART `baseline.py`. The CSV loader,
SARI implementation, BLEU, BERTScore, optional LENS and prediction writer
are retained from BART. No operation labels, oversampling, external
classifier, special empty marker, deletion penalty or document context
for the sentence experiment. The model learns complex → simple directly.

## Data and training

| Task | Files in repository data/ | Train / val / test |
|---|---|---|
| Sentence | cochraneauto_sents_{train,val,test}.csv | 11510 / 1697 / 1512 |
| Document | cochrane_docs_{train,val,test}.csv | 3967 / 500 / 502 |

Qwen/Qwen3-4B uses QLoRA NF4 double quantization, LoRA rank 8 and
alpha 16 on q/k/v/o projections, FP16, batch 1, gradient accumulation 4,
learning rate 5e-5, linear scheduler, weight decay 0.01, seed 42,
3 epochs. Best checkpoint = lowest validation loss. Standard causal LM
cross-entropy, assistant completion only. Prompt tokens and right padding
are masked with -100. An empty reference is represented by the end-of-chat
EOS token alone. Qwen's chat template disables thinking. For the same
nominal budgets as BART, sentence prompt/target limits are 512/128 and
document limits are 1024/256; the prompt budget includes template overhead
and the target training budget includes EOS. This means tokenization and
truncation cannot be exactly identical between architectures.
Truncation counts are printed. Do not treat this as full-weight fine-tuning.

## Setup (existing WSL CUDA environment)

Extract this folder into SPJ-SimpleText, next to data/ and baseline/.
Do not overwrite or remove any existing model directories. Run from repo root:

```bash
source .venv/bin/activate
python -m pip install -r qwen-baseline/requirements.txt
python -m pip check
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
PYTHONPATH=qwen-baseline python -m unittest discover -s qwen-baseline/tests -v
```

Keep the working CUDA-enabled PyTorch. Dependencies use the existing Qwen
Transformers/PEFT environment and the same metric versions as BART.

## Recommended pilot (separate output directory)

```bash
python -u qwen-baseline/baseline.py train \
    --task sentence --output-dir qwen-baseline/models/sentence_pilot \
    --max-steps 400 --validation-limit 256

python -u qwen-baseline/baseline.py evaluate \
    --task sentence --split val \
    --model-path qwen-baseline/models/sentence_pilot \
    --limit 120 --metrics sari bleu bertscore \
    --predictions qwen-baseline/results/pilot_predictions.csv \
    --metrics-output qwen-baseline/results/pilot_metrics.json

python -u qwen-baseline/baseline.py evaluate \
    --task sentence --split val --model-path zero-shot \
    --limit 120 --metrics sari bleu bertscore \
    --predictions qwen-baseline/results/zero_shot_pilot_predictions.csv \
    --metrics-output qwen-baseline/results/zero_shot_pilot_metrics.json
```

Both generation evaluations use the same seeded 120-row sample.
Pilot runs train on the original train split with a step cap (a different
learning-rate schedule from the full run). Review SARI, BLEU, BERTScore,
wrong omissions, and actual predictions before committing to full training.

## Full training (fresh models, independently)

```bash
python -u qwen-baseline/baseline.py train \
    --task sentence --output-dir qwen-baseline/models/sentence

python -u qwen-baseline/baseline.py train \
    --task document --output-dir qwen-baseline/models/document \
    --gradient-accumulation 2
```

Document command uses effective batch size 2 like the recorded BART run.
The default source/target limits can truncate some examples. If GPU memory
runs out, keep the same limits for the comparison if possible; document
any changes. Resume an interrupted run by repeating the identical command
with `--resume` (requires an existing Trainer checkpoint and matching run
configuration; full-run checkpoints are saved by epoch). The final adapter,
tokenizer, run_config.json and trainer_state.json are saved in the selected
output directory. No previous adapter is loaded for a new training run.

## Validation and final test

```bash
python -u qwen-baseline/baseline.py evaluate \
    --task sentence --split val \
    --model-path qwen-baseline/models/sentence

python -u qwen-baseline/baseline.py evaluate \
    --task document --split val \
    --model-path qwen-baseline/models/document
```

Once models and settings are fixed, replace `--split val` with `--split test`.
Do not use test results to select a checkpoint. To evaluate zero-shot, use
`--model-path zero-shot` (or Qwen/Qwen3-4B) and separate `--predictions` and
`--metrics-output` paths. `--model-path copy` reproduces the copy baseline.

Generation uses deterministic 4-beam search (batch size 1 to fit 8 GB),
left-padded prompts and only decoded new tokens. `--num-beams` and
`--batch-size` can be changed explicitly. No special treatment of empty
outputs is applied. Predictions are saved before calculating metrics, and
the Qwen model is released before loading BERTScore.

Default outputs are qwen-baseline/results/{task}_{split}_predictions.csv
and {task}_{split}_metrics.json. These paths overwrite on repeated runs;
use explicit output paths to keep competing experiments separate. JSON
contains all-example metrics, nonempty-reference metrics, empty-output
statistics, dataset hash and evaluation settings. SARI is the original
local single-reference variant, not the canonical CLEF score. BERTScore
on all examples includes empty strings according to the installed library;
recalculate BART on the same examples and implementation before comparing.

Optional LENS: install requirements-lens.txt separately only if needed;
its compatibility with the current Qwen environment is not verified.

## Verification and limitations

Original four baseline tests plus six new tokenization, masking, padding,
loss and output-statistics tests. The new tests use a synthetic tokenizer
and CPU tensors. Actual Qwen CUDA training and generation on the real
Cochrane CSVs must be verified locally with the pilot. The archive contains
code only, not datasets or weights. A faithful replication of BART's task
allows empty outputs for empty references; it does not guarantee that an
arbitrary standalone sentence will produce a nonempty answer. This is a
benchmark experiment, not a medical tool.
