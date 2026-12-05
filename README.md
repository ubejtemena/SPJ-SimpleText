# Cochrane text simplification

This project implements reproducible baselines for CLEF SimpleText
Task 1: automatically rewriting complex biomedical text into
language intended for patients and other non-specialists.

The project evaluates five pretrained language models:

- BART-base
- BART-large (sentences, see [`bart-v2/`](bart-v2/README.md))
- GPT-2 medium
- Llama-3.2-3B-Instruct
- Qwen3-4B

BART uses an encoder-decoder Transformer architecture, while
GPT-2, Llama and Qwen use decoder-only Transformer architectures.

Each model uses separate training checkpoints and evaluation
runs for sentence-level and document-level text simplification.

The validation split is used for checkpoint selection, while
the held-out test split is used for final evaluation where
available.

## Experiments and data

| Experiment | Input → target | CSV files used | Train / validation / test |
|---|---|---|---:|
| Sentence simplification | One complex sentence → its aligned lay sentence(s) | `data/cochraneauto_sents_{train,val,test}.csv` | 11,510 / 1,697 / 1,512 |
| Document simplification | Complex abstract → lay summary | `data/cochrane_docs_{train,val,test}.csv` | 3,967 / 500 / 502 |

The sentence-level CSV stores the target as a Python-list string in `simple`.
The loader parses that value and joins multiple target sentences with spaces,
so a split operation becomes one generated target containing both sentences.
An empty list becomes an empty target and is retained as a deletion example.
The sentence operation label (such as `rephrase`, `split`, or `delete`) is not
given to the model; it learns the input-to-target mapping directly.

The document experiment uses the direct complex/lay abstract pairs in
`cochrane_docs_*.csv`. The repository also contains other corpus files,
including `cochraneauto_docs_*.csv` and paragraph alignments; they are not
used by these two baseline commands.

## Why these baseline choices?

### Model: `facebook/bart-base`

BART is an encoder-decoder Transformer pretrained with a denoising objective:
it learns to reconstruct text that has been deliberately corrupted. This is a
natural starting point for simplification, where the encoder reads complex
text and the decoder generates a rewritten version. Fine-tuning a pretrained
model is also a more meaningful baseline than training a language model from
scratch on these comparatively small aligned datasets. BART has been widely
used for text generation and is directly relevant to document simplification
work.

The **base** checkpoint is a resource-conscious choice: it is smaller and
cheaper to fine-tune than BART-large, making both experiments more feasible on
typical research hardware. It is not claimed to be the strongest available
model. A larger checkpoint or a biomedical-domain model could be a follow-up
comparison, but changing the model family would make this initial baseline
less straightforward to reproduce.

Sentence and document tasks get separate fine-tuned checkpoints because their
inputs, target lengths, and context requirements differ. Sentence training
uses the aligned sentence examples, so the model can learn local rewriting,
compression, and splitting. Document training sees each abstract as one input
and the corresponding lay summary as one target, giving it access to the
document context. This is a direct baseline, not an explicit discourse planner:
it does not predict copy/rephrase/delete operations, enforce paragraph
structure, or guarantee consistency across generated sentences. The
document-level source limit is 1,024 tokens, so longer abstracts are truncated.

The **copy baseline** returns the input unchanged. It is deliberately simple:
it establishes what the metrics score when no simplification is attempted
and checks that the evaluation path works. It is not expected to be a strong
lay-text system.

### Metrics: complementary views, not a single quality score

Text simplification has competing goals: preserve the important medical
meaning, make the wording accessible, and avoid unsupported changes. No one
automatic metric captures all three. The selected metrics provide different,
imperfect views of similarity to the available reference:

| Metric | Why include it? | What it does not establish |
|---|---|---|
| **SARI** | Designed for text simplification; looks at n-grams the system adds, keeps, and deletes relative to the source and reference. This makes it more relevant to simplification edits than a pure overlap score (Xu et al., 2016). | It does not verify medical facts, clinical safety, readability, or whether a deletion removed a critical qualification. |
| **BLEU** | A standard, reproducible corpus-level lexical-overlap measure. It makes it easier to compare with text-generation baselines and penalizes outputs that diverge substantially from the reference (Papineni et al., 2002). | Many valid rewrites use different words from the reference, so low overlap need not mean poor simplification; high overlap does not prove the meaning is preserved. |
| **BERTScore F1** | Uses contextual token embeddings (`roberta-large`) to capture semantic similarity when equivalent wording differs, complementing surface n-gram matching (Zhang et al., 2020). | General-purpose embeddings are not a medical fact checker and may miss changed numbers, negation, uncertainty, or patient-relevant details. |
| **LENS** (optional) | A learned metric developed specifically for text simplification, providing a task-focused complement to BLEU and BERTScore (Maddela et al., 2023). | A learned score is still an estimate, depends on its checkpoint and implementation, and does not replace expert review or establish clinical safety. |

For this reason, scores should be reported together rather than collapsed into
one ranking without explanation. Inspect example predictions, especially
negation, dosage, numbers, uncertainty, adverse effects, and deleted content.
Automatic metrics compare with the reference wording; they are not a substitute
for expert or patient-centered evaluation.

**SARI implementation note:** the current code uses a small, local
single-reference variant for a dependency-light, transparent baseline. It
lowercases and whitespace-tokenizes, uses *sets* of 1–4-grams (not
frequency-weighted n-gram counts), computes add/keep F1 and delete precision,
then averages over examples. SARI implementations differ in tokenization,
reference handling, and aggregation, so this value is not guaranteed to match
the standard SARI implementations used in published work or official
leaderboards. Treat it as a provisional within-project comparison only; use a
validated standard SARI implementation with its exact version and settings
recorded before making formal cross-paper or leaderboard comparisons.

Use the training split to fit model parameters and validation split to select
the checkpoint (lowest validation loss). Do not train, tune hyperparameters,
or select a checkpoint using the test split. The supplied test sets may be
used for the project's final local evaluation.

## Environment setup (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
python -m pip install --upgrade pip
```

If PowerShell blocks activation because script execution is disabled, either
allow activation for the current PowerShell process with
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then activate
again, or call the environment's Python executable directly as
`.venv\Scripts\python.exe` in each command. If `py -3.12` is unavailable,
install Python 3.12 and reopen PowerShell, or replace `3.12` with an installed
Python version between 3.10 and 3.12.

Install PyTorch and the pinned project dependencies:

```powershell
python -m pip install torch
python -m pip install -r requirements.txt
```

The default `torch` command installs the wheel offered by the configured
package index. For a CUDA-enabled run, select the PyTorch install command
appropriate for the installed CUDA driver using the official PyTorch
installation selector before installing the remaining requirements.

LENS is an optional learned simplification metric with its own model
checkpoint. Install it only if you intend to request that metric:

```powershell
python -m pip install -r requirements-lens.txt
```

The first model training/evaluation run downloads the BART checkpoint from
Hugging Face. BERTScore and LENS also download their metric checkpoints when
first run. Those downloads require network access and enough disk space.

## Train the models

From the project root, train the sentence and document models independently:

```powershell
python baseline.py train --task sentence --output-dir models/sentence
python baseline.py train --task document --output-dir models/document
```

The default settings are:

| Setting | Default |
|---|---:|
| Random seed | 42 |
| Epochs | 3 |
| Learning rate | `5e-5` |
| Per-device batch size | 4 |
| Weight decay | `0.01` |
| Sentence input / target token limit | 512 / 128 |
| Document input / target token limit | 1024 / 256 |
| Checkpoint selection | Lowest validation loss |

`bart-base` has a model context limit; the configured document source limit is
1024 tokens. Inputs and targets longer than their configured limits are
truncated. Batch size and precision can be adjusted for available memory, for
example:

```powershell
python baseline.py train --task document --output-dir models/document --batch-size 2 --fp16
```

`--fp16` should only be used on hardware that supports half-precision training.
To pin the exact pretrained model revision for repeatability, pass its
immutable Hugging Face commit identifier:

```powershell
python baseline.py train --task sentence --output-dir models/sentence --revision <commit>
```

The output directory contains the model/tokenizer checkpoint, Trainer
checkpoints, and `run_config.json`. The run config records training settings,
Python/PyTorch/Transformers versions, the resolved model revision when
available, and SHA-256 hashes of the training and validation CSVs. Use the
same data files, model revision, seed, arguments, library versions, and
hardware/software setup for the closest reproducibility. GPU kernels and
different hardware or software builds can cause small numeric differences.

## Experiments with sentence simplification

This section brings together experiments that simplify individual sentences.
Each experiment describes its approach, training setup, and evaluation so that
the results can be considered alongside other sentence simplification methods.

### Experiment 1: BART sentence simplification

This experiment fine-tuned `facebook/bart-base` to map complex biomedical
sentences to their aligned Cochrane lay-text targets. It used the sentence
training and validation splits described above and the following settings:
seed 42, three epochs, learning rate `5e-5`, batch size 4, weight decay
`0.01`, FP16, and maximum source/target lengths of 512/128 tokens.
The best checkpoint was selected by lowest validation loss.

Validation loss decreased over the three recorded epochs:

| Epoch | Training step | Validation loss |
|---:|---:|---:|
| 1 | 1,439 | 3.3118 |
| 2 | 2,878 | 3.2018 |
| 3 | 4,317 | 3.1959 |

The lowest recorded validation loss was 3.1959 at epoch 3. This is the model's
validation token-prediction loss; it is not a SARI, BLEU, BERTScore,
readability, or human-quality score.

#### Held-out test evaluation

The evaluation covers 1,512 held-out sentence examples and reports:

| Metric | Score | Interpretation |
|---|---:|---|
| SARI | 25.25 | Local single-reference SARI variant; see the implementation caveat below. |
| BLEU | 26.48 | Corpus BLEU, SacreBLEU 2.4.3; measures n-gram overlap with the reference. |
| BERTScore F1 | 92.66 | BERTScore F1 on a 0–100 scale, using `roberta-large` (bert-score 0.3.13). |

These are complementary similarity measures, not a single overall quality
score. In particular, SARI is computed by this project's local implementation
with lowercase whitespace tokens, one reference, 1–4-gram orders, and a
sentence-level mean. It should not be treated as a canonical SARI result or
compared directly with scores from a different implementation. BLEU and
BERTScore also measure similarity to the reference, not factual correctness,
clinical safety, or readability. The evaluation used deterministic beam
search with 4 beams, batch size 8, and source/target limits of 512/128 tokens.

Some corpus-level observations from `sentence_test_predictions.csv` help
explain these scores:

- 580 of 1,512 references (38.4%) are empty, representing aligned deletion
  targets. The model produced an empty output for 114 of those cases; it
  produced a non-empty output for the other 466.
- 214 outputs (14.2%) are empty overall, including 100 examples with a
  non-empty reference.
- 647 outputs (42.8%) exactly match their source after trimming whitespace.
  The average source length is 25.1 whitespace-separated words and the
  average prediction length is 16.8, about one-third shorter overall. This
  reduction is not uniformly a simplification: shortening can omit details,
  and copying leaves difficult wording unchanged.

These counts show both why edit-based metrics matter for this dataset and why
the aggregate scores need careful interpretation. In the predictions, some
outputs retain technical terms or numerical detail while references use
broader lay wording; other outputs shorten a claim. Check the original source,
reference, and prediction together, especially for numbers, negation,
uncertainty, outcomes, and adverse effects. Neither high semantic similarity
nor shorter output alone establishes that the medical meaning was preserved.

The evaluation artifacts are `results/sentence_test_metrics.json` and
`results/sentence_test_predictions.csv`. For a validation-set evaluation,
run:

```powershell
python baseline.py evaluate --task sentence --split val --model-path bart-cochrane
```

The recorded test run can be reproduced with:

```powershell
python baseline.py evaluate --task sentence --split test --model-path bart-cochrane --batch-size 8
```

The test command writes its metric JSON and prediction CSV under `results/`;
by default it overwrites the existing test artifacts. Use the `--metrics-output`
and `--predictions` options to preserve them when running another evaluation.

### Experiment 2: BART sentence simplification (changed training settins)

This run kept the same BART backbone (`facebook/bart-base`) and sentence-level
Cochrane formulation, but used a different optimization setup intended to test a
more conservative training configuration: 6 epochs, learning rate `2e-5`, batch
size 8, weight decay `0.05`, and FP16 enabled. The best checkpoint was selected
by the lowest validation loss, which occurred at step 2,880 (epoch 4), with a
best validation loss of 3.27598.

The training curves show a smooth decrease in both training and validation loss
before the best checkpoint was reached, followed by modest fluctuations after the
minimum was passed:

![Training loss for experiment 2](baseline/bart_sentence_results_2/training_loss_plot.png)

![Validation loss for experiment 2](baseline/bart_sentence_results_2/validation_loss_plot.png)

The final held-out evaluation for this run used the same 1,512 test examples as
Experiment 1 and reported the following scores from `results_2/sentence_test_metrics.json`:

| Metric | Score | Interpretation |
|---|---:|---|
| SARI | 25.99 | Local single-reference SARI variant; comparable to Experiment 1. |
| BLEU | 25.68 | Corpus-level overlap with the reference wording. |
| BERTScore F1 | 92.25 | Semantic similarity on the 0–100 scale. |

This second run is best understood as a second baseline variant rather than a
fundamentally different modeling approach. The metrics remain close to the first
sentence model, which suggests the training setup is stable and the observed
differences are mainly due to hyperparameter choices and checkpoint selection
rather than a qualitatively different simplification strategy. As with the first
experiment, these metrics should still be interpreted together with the actual
predictions, particularly when the model deletes detail, shortens a sentence, or
retains technical wording that needs patient-friendly rephrasing.


### Experiment 3: Llama sentence simplification

This experiment fine-tuned `meta-llama/Llama-3.2-3B-Instruct`
using Low-Rank Adaptation (LoRA) to rewrite complex biomedical
sentences into plain language.

Unlike BART, Llama is a decoder-only Transformer that generates
simplified text autoregressively.

#### Training configuration

| Setting | Value |
|---|---|
| Model | Llama-3.2-3B-Instruct |
| Fine-tuning method | LoRA |
| Training examples | 11,510 |
| Validation examples | 1,697 |
| Test examples | 1,512 |
| Random seed | 42 |
| Epochs | 3 |
| Learning rate | `2e-4` |
| Batch size | 1 |
| Gradient accumulation | 4 |
| Effective batch size | 4 |
| Weight decay | 0.01 |
| Precision | BF16 |
| LoRA rank | 16 |
| LoRA alpha | 32 |
| LoRA dropout | 0.05 |
| Source / target token limit | 512 / 128 |
| Gradient checkpointing | Enabled |
| GPU | NVIDIA RTX 4060 Laptop (8 GB) |
| Checkpoint selection | Lowest validation loss |

#### Training results

| Epoch | Training step | Validation loss |
|---:|---:|---:|
| 1 | 2,878 | 1.19915 |
| 2 | 5,756 | **1.10852** |
| 3 | 8,634 | 1.23458 |

The lowest validation loss was achieved after the second epoch.
Validation loss increased during the third epoch, indicating
possible overfitting. Checkpoint 5756 was therefore selected
for the final test evaluation.

Training was resumed from the first-epoch checkpoint following
a CUDA runtime error.

#### Held-out test evaluation

The model was evaluated on 1,512 held-out sentence examples
using deterministic beam search with four beams.

| Metric | Score |
|---|---:|
| SARI | 17.20 |
| BLEU | 23.47 |
| BERTScore F1 | 56.70 |

Additional observations:

- Empty reference targets: 580.
- Empty predictions: 32.
- Correct deletions: 22.
- Incorrect omissions: 10.
- Missed deletions: 558.
- Exact source copies: 1,180 (78.04%).
- Deletion recall: 3.79%.
- Average source length: 25.13 words.
- Average reference length: 14.56 words.
- Average prediction length: 22.37 words.

The model tends to preserve the original wording rather than
perform substantial simplification. The high copy rate and
low deletion recall are important limitations.

BERTScore is averaged over all test examples, with empty
references or predictions receiving zero scores.

#### Evaluation artifacts

- [Test metrics](llama/results/sent3b_test_metrics.json)
- [Test predictions](llama/results/sent3b_test_preds.csv)
- [Run configuration](llama/configs/sentence/run_config.json)
- [Trainer state](llama/configs/sentence/trainer_state.json)

### Experiment 4: Qwen sentence simplification

This experiment fine-tuned `Qwen/Qwen3-4B` using Quantized
Low-Rank Adaptation (QLoRA) to rewrite complex biomedical
sentences into plain language.

Qwen is a decoder-only Transformer that generates simplified
text autoregressively. The model uses 4-bit quantization to
reduce GPU memory consumption during fine-tuning.

Empty reference targets are retained during training, allowing
the model to learn sentence deletion without a separate
classification model.

#### Training configuration

| Setting | Value |
|---|---|
| Model | Qwen3-4B |
| Fine-tuning method | QLoRA |
| Quantization | 4-bit NF4 |
| Training examples | 11,510 |
| Validation examples | 1,697 |
| Test examples | 1,512 |
| Random seed | 42 |
| Epochs | 3 |
| Learning rate | `5e-5` |
| Batch size | 1 |
| Gradient accumulation | 4 |
| Effective batch size | 4 |
| Weight decay | 0.01 |
| Compute precision | FP16 |
| LoRA rank | 8 |
| LoRA alpha | 16 |
| Source / target token limit | 512 / 128 |
| GPU | NVIDIA RTX 4060 Laptop (8 GB) |
| Checkpoint selection | Lowest validation loss |

#### Training results

| Epoch | Training step | Validation loss |
|---:|---:|---:|
| 1 | 2,878 | 1.18240 |
| 2 | 5,756 | 1.09362 |
| 3 | 8,634 | **1.06117** |

The successful training run took approximately 4 hours
and 4 minutes.

Validation loss decreased throughout all three epochs.
The lowest validation loss was achieved after the third
epoch.

Checkpoint 8634 was therefore selected for the final
test evaluation.

#### Held-out test evaluation

The model was evaluated on 1,512 held-out sentence examples
using deterministic beam search with four beams.

| Metric | Score |
|---|---:|
| SARI | 15.44 |
| BLEU | 23.03 |
| BERTScore F1 | 57.14 |

Additional observations:

- Empty reference targets: 580.
- Empty predictions: 10.
- Correct deletions: 8.
- Incorrect omissions: 2.
- Missed deletions: 572.
- Exact source copies: 1,268 (83.86%).
- Deletion recall: 1.38%.

The model tends to reproduce the original sentence rather
than perform substantial simplification. The high copy rate
and low deletion recall are important limitations.

Compared with the fine-tuned Llama sentence model, Qwen
achieved lower SARI and BLEU scores but a slightly higher
BERTScore F1.

BERTScore is averaged over all test examples, with empty
references or predictions receiving zero scores.

#### Evaluation on non-empty references

An additional evaluation was performed on the subset of
932 test examples with non-empty reference targets.

| Metric | Score |
|---|---:|
| SARI | 21.55 |
| BLEU | 37.30 |
| BERTScore F1 | 92.69 |

These results show that the model achieves high semantic
similarity on non-empty reference targets. However, the
high source copy rate indicates that semantic similarity
does not necessarily imply successful simplification.

The subset results are supplementary and should not be
directly compared with metrics calculated on the full
test set.

#### Evaluation artifacts

- [Test metrics](qwen-baseline/results/sentence_test_metrics.json)
- [Test predictions](qwen-baseline/results/sentence_test_predictions.csv)
- [Run configuration](qwen-baseline/configs/run_config.json)
- [Trainer state](qwen-baseline/configs/trainer_state.json)


### Experiment 5: GPT-2 sentence simplification

This experiment fine-tuned `gpt2-medium` (355M parameters, decoder-only) with
`baseline/gpt_baseline.py`, which mirrors the CLI, data handling and metrics of
`baseline.py`. Each pair is formatted as `Complex: {source}
Simple:` and the
loss is computed only on the target tokens (prompt tokens are masked with
`-100`), followed by an EOS token. Empty targets are kept, so the model can
learn deletions.

| Setting | Value |
|---|---|
| Model | `gpt2-medium` |
| Epochs / batch size / seed | 3 / 8 / 42 |
| Learning rate / weight decay / warmup | `5e-5` / 0.01 / 5% |
| Precision | FP16 |
| Source / target token limit | 512 / 128 |
| GPU | NVIDIA RTX 4080 Laptop (12 GB), training 46 min |
| Checkpoint selection | Lowest validation loss |

| Epoch | Validation loss |
|---:|---:|
| 1 | **1.5900** |
| 2 | 1.5913 |
| 3 | 1.6591 |

Test evaluation (1,512 sentences, beam search with 4 beams):

| Subset | SARI | BLEU | BERTScore F1 |
|---|---:|---:|---:|
| All test examples | 15.44 | 20.79 | 56.87 |
| Non-empty references (932) | 21.63 | 35.27 | 92.27 |

The model copies the source in 1,216 of 1,512 cases (80.4%) and returns an
empty output only 5 times, although 580 references are empty. A copy-the-input
baseline scores SARI 16.51, BLEU 34.47 and BERTScore 92.61 on the non-empty
subset, so the high BLEU and BERTScore mostly reflect copying; SARI shows that
BART simplifies much better.

Train and evaluate:

```powershell
cd baseline
python gpt_baseline.py train --task sentence --model-name gpt2-medium --output-dir ../runs/gpt2-medium-sentence --fp16
python gpt_baseline.py evaluate --task sentence --split test --model-path ../runs/gpt2-medium-sentence --batch-size 4
python plot_losses.py ../runs/gpt2-medium-sentence --output-dir gpt2_sentence_results
```

Additional analyses used in the stage 2 report (metrics on non-empty references,
bootstrap confidence intervals for SARI, share of outputs with numbers that are
not in the source, Flesch readability) can be reproduced with:

```powershell
cd baseline
python nonempty_metrics.py nonempty_metrics.json
cd ..
python baseline/extra_analysis.py baseline/extra_analysis.json
```

Artifacts: [metrics](baseline/gpt2_sentence_results/sentence_test_metrics.json),
[predictions](baseline/gpt2_sentence_results/sentence_test_predictions.csv),
[metrics on non-empty references for BART, BART-large, GPT-2 and Llama](baseline/nonempty_metrics.json).

### Experiment 6: BART-large sentence simplification

This experiment fine-tuned `facebook/bart-large` (406M parameters) with the
scripts in [`bart-v2/`](bart-v2/README.md): 6 epochs, learning rate `2e-5`,
batch size 8, weight decay 0.05, source/target limits 512/128 tokens, and the
checkpoint with the lowest validation loss. The model is published as
[`nikameskhi21/spj-simpletext-bart-large-sentence2`](https://huggingface.co/nikameskhi21/spj-simpletext-bart-large-sentence2).

Test evaluation (1,512 sentences, beam search with 4 beams), with BERTScore
recomputed in the same environment as the other models:

| Subset | SARI | BLEU | BERTScore F1 |
|---|---:|---:|---:|
| All test examples | 28.60 | 24.83 | 56.31 |
| Non-empty references (932) | 32.89 | 31.10 | 91.36 |

BART-large has the highest SARI of all sentence models. It copies the source
in 517 (34.2%) of 1,512 cases and returns 35 empty outputs, 20 of them for an
empty reference.

Artifacts: [metrics](bart-v2/sentence_results/sentence_test/metrics.json),
[predictions](bart-v2/sentence_results/sentence_test/predictions.csv).


## Experiments with document simplification

This section covers experiments that rewrite full Cochrane abstracts as
patient-oriented lay summaries.

### Experiment 1: BART model

This experiment fine-tuned `facebook/bart-base` on 3,967 complex/lay abstract
pairs and used 500 pairs for validation. The recorded settings were seed 42,
three epochs, learning rate `5e-5`, batch size 2, weight decay `0.01`, FP16,
and maximum source/target lengths of 1,024/256 tokens. The run configuration
records the pretrained model revision and data hashes. The saved validation
predictions contain all 500 validation examples.

The following scores were calculated from
`bart_document_results/document_val_predictions.csv`:

| System | SARI | BLEU |
|---|---:|---:|
| BART predictions | 39.13 | 11.72 |
| Copy source unchanged | 8.72 | 14.83 |

SARI is this project's local single-reference implementation described above;
BLEU is corpus BLEU from SacreBLEU 2.4.3. BART scores much higher than copying
on SARI, which is consistent with it making simplification edits. Copying
scores higher on BLEU, showing that BART's wording often diverges from the
single lay-summary reference. Neither result alone says whether a rewrite
preserves the clinical meaning or is easier to understand.

The predictions are shorter on average than both the input and reference:
385.9 words per source, 241.5 per reference, and 164.4 per prediction. Every
prediction is non-empty and none exactly copies its source. This indicates
substantial compression, but the predictions are about 32% shorter than the
references on average, so some may be over-compressed. For example, for
`CD003697`, the source reports a fibrate odds ratio of 0.58 (95% confidence
interval 0.19 to 1.82), while the model says “an average of 1.58 (95%).” This
changes a clinically important number and drops its interval. The example
shows why the metric gains do not make these outputs suitable for clinical use
without factual review.

#### Held-out test evaluation

The same model was evaluated on the 502 test abstracts (beam search with 4
beams). BERTScore was computed afterwards with `baseline/nonempty_metrics.py`.

| System | SARI | BLEU | BERTScore F1 |
|---|---:|---:|---:|
| BART predictions | 38.71 | 12.21 | 86.38 |
| Copy source unchanged | 8.68 | 14.63 | – |

Test predictions average 164.7 words (370.2 per source, 228.5 per
reference); one prediction exactly copies its source. The model is published as
[`nikameskhi21/spj-simpletext-bart-base-document`](https://huggingface.co/nikameskhi21/spj-simpletext-bart-base-document).

Artifacts: [test metrics](baseline/bart_document_results/document_test_metrics.json),
[test predictions](baseline/bart_document_results/document_test_predictions.csv).

### Experiment 2: Llama document simplification

This experiment fine-tuned `meta-llama/Llama-3.2-3B-Instruct`
to rewrite complex biomedical abstracts into patient-oriented
lay summaries.

A separate LoRA adapter was trained for document-level
simplification using longer input and target sequences.

#### Training configuration

| Setting | Value |
|---|---|
| Model | Llama-3.2-3B-Instruct |
| Fine-tuning method | LoRA |
| Training examples | 3,967 |
| Validation examples | 500 |
| Test examples | 502 |
| Random seed | 42 |
| Epochs | 3 |
| Learning rate | `2e-4` |
| Batch size | 1 |
| Gradient accumulation | 4 |
| Effective batch size | 4 |
| Weight decay | 0.01 |
| Precision | BF16 |
| LoRA rank | 16 |
| LoRA alpha | 32 |
| LoRA dropout | 0.05 |
| Source / target token limit | 1024 / 256 |
| Gradient checkpointing | Enabled |
| Liger Kernel | Enabled |
| GPU | NVIDIA RTX 4060 Laptop (8 GB) |
| Checkpoint selection | Lowest validation loss |

#### Memory optimization

Liger Kernel 0.5.10 was used to reduce GPU memory consumption
through optimized operations and fused linear cross-entropy.

The installed Liger implementation was modified to enable
fused linear cross-entropy during validation whenever labels
are available.

In `liger_kernel/transformers/model/llama.py`, the condition
checking `self.training` was removed from the fused loss
branch, allowing it to be used during validation.

This resolved an out-of-memory error without reducing the
sequence lengths or changing the training hyperparameters.

#### Training results

| Epoch | Training step | Validation loss |
|---:|---:|---:|
| 1 | 992 | **1.44987** |
| 2 | 1,984 | 1.45250 |
| 3 | 2,976 | 1.53544 |

The successful training run took approximately 3 hours
and 39 minutes.

The lowest validation loss was achieved after the first
epoch. Validation loss increased during subsequent epochs,
indicating possible overfitting.

Checkpoint 992 was therefore selected for the final
test evaluation.

#### Held-out test evaluation

The model was evaluated on 502 held-out document examples
using deterministic beam search with four beams.

| Metric | Score |
|---|---:|
| SARI | 35.69 |
| BLEU | 12.77 |
| BERTScore F1 | 85.74 |

SARI evaluates simplification edits, BLEU measures lexical
overlap with reference summaries, and BERTScore estimates
semantic similarity.

These metrics do not independently establish readability,
medical factual correctness, or clinical safety.

#### Evaluation artifacts

- [Test metrics](llama/results/doc3b_test_metrics.json)
- [Test predictions](llama/results/doc3b_test_preds.csv)
- [Run configuration](llama/configs/document/run_config.json)
- [Trainer state](llama/configs/document/trainer_state.json)

### Experiment 3: Qwen document simplification

This experiment fine-tuned `Qwen/Qwen3-4B` to rewrite
complex biomedical abstracts into patient-oriented
lay summaries.

A separate QLoRA adapter was trained for document-level
simplification using longer input and target sequences.

The model uses 4-bit quantization to reduce GPU memory
consumption during fine-tuning.

#### Training configuration

| Setting | Value |
|---|---|
| Model | Qwen3-4B |
| Fine-tuning method | QLoRA |
| Quantization | 4-bit NF4 |
| Training examples | 3,967 |
| Validation examples | 500 |
| Test examples | 502 |
| Random seed | 42 |
| Epochs | 3 |
| Learning rate | `2e-4` |
| Batch size | 1 |
| Gradient accumulation | 8 |
| Effective batch size | 8 |
| LoRA rank | 8 |
| LoRA alpha | 16 |
| Maximum prompt length | 1024 |
| Maximum target length | 256 |
| Evaluation interval | 100 steps |
| GPU | NVIDIA RTX 4060 Laptop (8 GB) |
| Checkpoint selection | Lowest validation loss |

The maximum prompt length includes the system instruction,
user instruction, chat template, and source document.

#### Training results

Validation was performed every 100 training steps.

| Training step | Validation loss |
|---:|---:|
| 100 | 1.49840 |
| 200 | 1.45952 |
| 300 | 1.44457 |
| 400 | 1.43700 |
| 500 | 1.43041 |
| 600 | 1.42712 |
| 700 | 1.42580 |
| 800 | 1.42136 |
| 900 | 1.41682 |
| 1,000 | **1.41391** |
| 1,100 | 1.41748 |
| 1,200 | 1.41792 |
| 1,300 | 1.41580 |
| 1,400 | 1.41434 |

Training completed after three epochs and 1,488
optimization steps.

The lowest validation loss was achieved at step 1000,
shortly after the beginning of the third epoch.

Subsequent evaluations did not improve upon this result.
Checkpoint 1000 was therefore selected for the final
test evaluation.

#### Held-out test evaluation

The model was evaluated on 502 held-out document examples
using deterministic generation without sampling.

The maximum prompt length was 1024 tokens, and the maximum
number of generated tokens was 256.

No deletion penalty was applied during inference.

| Metric | Score |
|---|---:|
| SARI | 39.43 |
| BLEU | 10.45 |
| BERTScore F1 | 86.73 |

Additional observations:

- Total test examples: 502.
- Empty reference targets: 0.
- Empty predictions: 0.
- Incorrect omissions: 0.

All test documents produced non-empty predictions.

Compared with the fine-tuned Llama document model,
Qwen achieved higher SARI and BERTScore F1 but
lower BLEU.

The results indicate stronger performance according
to the simplification metric and semantic similarity
metric, despite lower lexical overlap with the
reference summaries.

SARI evaluates simplification edits, BLEU measures
lexical overlap with reference summaries, and BERTScore
estimates semantic similarity.

These metrics do not independently establish readability,
medical factual correctness, or clinical safety.

#### Evaluation artifacts

- [Test metrics](qwen/results/document/finetuned_v2_test/metrics.json)
- [Test predictions](qwen/results/document/finetuned_v2_test/predictions.csv)
- [Run configuration](qwen/configs/run_config.json)
- [Trainer state](qwen/configs/trainer_state.json)

### Experiment 4: GPT-2 document simplification

`baseline/gpt_baseline.py` was also used to fine-tune `gpt2-medium` on the
document data, with the same prompt format and target-only loss as the
sentence experiment.

| Setting | Value |
|---|---|
| Model | `gpt2-medium` |
| Epochs / batch size / seed | 3 / 2 with 4 accumulation steps / 42 |
| Learning rate / weight decay / warmup | `5e-5` / 0.01 / 5% |
| Precision | FP16, gradient checkpointing |
| Source / target token limit | 763 / 256 |
| GPU | NVIDIA RTX 4080 Laptop (12 GB), training 51 min |
| Checkpoint selection | Lowest validation loss |

GPT-2 has a 1,024-token context, so the script lowers the requested 1,024-token
source limit to 763 tokens to leave room for the prompt and the 256-token target.

| Epoch | Validation loss |
|---:|---:|
| 1 | 1.8284 |
| 2 | 1.7915 |
| 3 | **1.7900** |

Test evaluation (502 abstracts, beam search with 4 beams):

| SARI | BLEU | BERTScore F1 |
|---:|---:|---:|
| 36.32 | 11.73 | 85.49 |

Unlike on sentences, GPT-2 rewrites the abstracts: it copies the source in
only 14 of 502 cases, and predictions average 166.3 words against 370.2 per
source.

Train and evaluate:

```powershell
cd baseline
python gpt_baseline.py train --task document --model-name gpt2-medium --output-dir ../runs/gpt2-medium-document --batch-size 2 --gradient-accumulation-steps 4 --gradient-checkpointing --fp16
python gpt_baseline.py evaluate --task document --split test --model-path ../runs/gpt2-medium-document --batch-size 2
python plot_losses.py ../runs/gpt2-medium-document --output-dir gpt2_document_results
```

Artifacts: [metrics](baseline/gpt2_document_results/document_test_metrics.json),
[predictions](baseline/gpt2_document_results/document_test_predictions.csv).



## Evaluate

### Start with the copy baseline

The `copy` baseline returns each complex input unchanged. It needs no trained
model and is useful to confirm that the data loader, prediction writing, and
SARI implementation work before training:

```powershell
python baseline.py evaluate --task sentence --split val --model-path copy --metrics sari
python baseline.py evaluate --task document --split val --model-path copy --metrics sari
```

### Evaluate trained checkpoints

After training, run validation evaluation and use those results for model or
hyperparameter decisions:

```powershell
python baseline.py evaluate --task sentence --split val --model-path models/sentence
python baseline.py evaluate --task document --split val --model-path models/document
```

Once choices are final, evaluate on the held-out test sets:

```powershell
python baseline.py evaluate --task sentence --split test --model-path models/sentence
python baseline.py evaluate --task document --split test --model-path models/document
```

Greedy/random sampling is disabled; generation uses deterministic beam search
with 4 beams by default. Evaluation uses the same input token limits as
training. To change generation or batch settings, use `--num-beams`,
`--batch-size`, `--max-source-length`, or `--max-target-length`.

### Metrics and output files

By default, evaluation computes:

- **SARI:** simplification edits (additions, retained content, and deletions).
  See the SARI implementation note above: the current code reports a local
  single-reference variant, not a validated canonical SARI score.
- **BLEU:** corpus BLEU from SacreBLEU, comparing predictions to the reference.
- **BERTScore F1:** semantic similarity from `roberta-large`, reported on a
  0–100 scale.

Add the optional LENS metric after installing `requirements-lens.txt`:

```powershell
python baseline.py evaluate --task sentence --split val --model-path models/sentence --metrics sari bleu bertscore lens
```

Sentence metrics compare each output with the aligned reference sentence(s)
joined into one string; document metrics compare with the lay abstract.

Each run writes two files by default:

- `results/<task>_<split>_predictions.csv`: pair ID, source, reference, and
  generated prediction (also retaining sentence/paragraph identifiers when
  available).
- `results/<task>_<split>_metrics.json`: task, split, model, input CSV hash,
  example count, metric scores and versions, and evaluation settings.

For example, `--predictions path\outputs.csv` and
`--metrics-output path\scores.json` change these destinations. To evaluate
only a subset of available metrics, pass a list such as `--metrics sari bleu`.
BLEU requires `sacrebleu`; BERTScore requires `bert-score`; LENS requires the
optional `lens-metric` package. A missing requested metric dependency is
reported as an error rather than silently skipped.

## Tests

Run the lightweight loader/SARI tests without training models:

```powershell
python -m unittest discover -s tests -v
```

These tests cover sentence target parsing, empty deletion targets, document
references, and basic SARI behavior. A passing unit test does not mean the
pretrained model has been trained; training and model-based evaluation are
separate commands described above.


## Interactive Text Simplification

The project supports interactive text simplification
directly from the terminal using fine-tuned Llama
and Qwen models.

### Llama 3.2 3B

**Sentence-level:**

```bash
python interactive.py llama sentence
```

**Document-level:**

```bash
python interactive.py llama document
```

### Qwen3 4B

**Sentence-level:**

```bash
python interactive.py qwen sentence
```

**Document-level:**

```bash
python interactive.py qwen document
```

### Usage

1. Activate the Python virtual environment.
2. Run one of the commands above.
3. Wait until the model is loaded.
4. Enter a biomedical sentence or document.
5. The model generates the output in the terminal.
6. Enter `exit` to stop the interactive session.

### Requirements

- Python virtual environment with installed dependencies.
- CUDA-compatible NVIDIA GPU.
- Locally available fine-tuned model adapters.

The interactive mode uses existing trained adapters
and does not require additional training.

Model adapters and training checkpoints are not
included in the Git repository. The final adapters are
published on Hugging Face:
`fylypredkin/Llama-3.2-3B-SimpleText-Sentence`,
`fylypredkin/Llama-3.2-3B-SimpleText-Document`,
`fylypredkin/Qwen3-4B-SimpleText-Sentence` and
`fylypredkin/Qwen3-4B-SimpleText-Document`.


## Web demo

`demo/` contains a local web app for patients (Slovak UI, English input). The
fine-tuned model simplifies the text and a local LLM explains it.

- **Simplification:** any trained checkpoint (BART or GPT-2) or LoRA adapter
  (Llama or Qwen), sentence by sentence or as a whole document. Deleted sentences and numbers that are not
  in the source are highlighted; readability is compared with Flesch Reading Ease.
- **Explanations (`demo/assistant.py`):** `gemma3:4b` running in Ollama finds
  medical terms, statistics, urgent symptoms and questions for the doctor. Each
  term is looked up in the Slovak Wikipedia (English as a fallback) and
  explained only from the retrieved extract, with a link to the source.
- **Other features:** versions of the text for a child, an adult and a medical
  student, a "what it means for me" summary, number words converted to digits
  and a dyslexia-friendly reading mode.

Only the search term is sent to Wikipedia; the text itself stays on the computer.
No model is trained for the explanations, `gemma3:4b` is used with prompts only.

Run it:

```powershell
ollama pull gemma3:4b
cd demo/web
npm install
npm run build
cd ..
python server.py --model "BART-base=nikameskhi21/spj-simpletext-bart-base-sentence" --model "BART-large=nikameskhi21/spj-simpletext-bart-large-sentence2" --model "BART-base (dokument)=nikameskhi21/spj-simpletext-bart-base-document" --model "GPT-2 medium=../runs/gpt2-medium-sentence"
```

Then open http://127.0.0.1:8765. Use `--model NAME=PATH` once per model, where
PATH is a local checkpoint or a Hugging Face model id; the first model is
selected by default. The BART models are public on Hugging Face and are
downloaded on the first start, GPT-2 checkpoints are trained with the commands
above. A model trained on documents (task in `run_config.json`, or `document`
in its name) rewrites the whole text at once, a sentence model goes sentence by
sentence, and the compare page runs all models of the chosen level. The results
page reads every `*_metrics.json` of the team, with BERTScore taken from
`baseline/nonempty_metrics.json` where it was recomputed in one environment.

A LoRA adapter (a folder or Hugging Face repository with `adapter_config.json`)
is loaded on its base model with PEFT; sentence and document adapters of the
same family share one base model. Example:
`--model "Qwen3-4B=fylypredkin/Qwen3-4B-SimpleText-Sentence"`.

A public version runs on Hugging Face Spaces:
https://huggingface.co/spaces/xen0rchist/spj-simpletext (deployment files in
`deploy/huggingface/`).

Use `--llm` to choose another Ollama model and `--device cpu` without a GPU.
Ollama must be running; without it the simplification still works but the
explanations are unavailable.
