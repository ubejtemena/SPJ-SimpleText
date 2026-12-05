---
title: jednoducho — SPJ SimpleText
emoji: 📖
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 6.17.3
python_version: 3.12
app_file: app.py
pinned: false
short_description: English medical text simplification with Slovak explanations
models:
  - unsloth/gemma-3-4b-it
  - nikameskhi21/spj-simpletext-bart-base-sentence
  - nikameskhi21/spj-simpletext-bart-large-sentence2
  - nikameskhi21/spj-simpletext-bart-base-document
  - Qwen/Qwen3-4B
  - fylypredkin/Qwen3-4B-SimpleText-Sentence
  - fylypredkin/Qwen3-4B-SimpleText-Document
---

# jednoducho — SPJ SimpleText

Public educational demo of https://github.com/ubejtemena/SPJ-SimpleText,
based on branch `feature/web-demo-ai`.

The original React interface is served by Gradio Server mode. GPU work uses
the ZeroGPU queue and the official Gradio browser client.

## Models

- The team's fine-tuned BART models, loaded from the public Hugging Face
  repositories `nikameskhi21/spj-simpletext-bart-base-sentence` (default),
  `nikameskhi21/spj-simpletext-bart-large-sentence2` and
  `nikameskhi21/spj-simpletext-bart-base-document`.
- The project's trained GPT-2 medium sentence checkpoint, converted from FP32
  to FP16 to fit the free Space's 1 GB repository limit (no retraining).
  Model metadata and tokenizer are bundled with it.
- The team's Qwen3-4B QLoRA adapters `fylypredkin/Qwen3-4B-SimpleText-Sentence`
  and `fylypredkin/Qwen3-4B-SimpleText-Document`, both loaded on one
  `Qwen/Qwen3-4B` base model in bfloat16 with the prompts from the team's
  training code.
- All simplification models use deterministic decoding. Source/output limits
  are 512/128 tokens for sentence models and 1,024/256 for document models.
  Sentence models rewrite the text sentence by sentence, document models the
  whole text.
  Published experiment metrics refer to the original evaluation, not this
  runtime; FP16 rounding can change individual GPT-2 generations.
- Gemma 3 4B IT from `unsloth/gemma-3-4b-it`, revision
  `bf46152c47f5dd20b896357cb51abc4c03b8ee8c`, in bfloat16 via Transformers.
  This replaces the local Ollama quantized runtime; output may differ.
  Gemma is subject to the [Gemma terms](https://ai.google.dev/gemma/terms).
  The model is downloaded at startup, not redistributed in this repository.
- JSON output is constrained to the existing schemas using LM Format Enforcer
  and validated before use. Wikipedia retrieval and source links are retained.

## Public deployment limits

- Select **ZeroGPU Free** hardware. This app does not configure paid hardware,
  paid inference providers, paid credits or an always-running dedicated GPU.
- Requests are queued, with at most one model operation running at once.
- Public input limit: 2,000 characters per request. GPU calls are reserved
  for 20 seconds per simplification model (60 seconds for Qwen3-4B), 75 seconds
  for the analysis and 45 seconds for an audience version.
- Hugging Face applies daily GPU quotas; visitors may have to sign in or wait
  until the quota renews. Cold starts and queue waits are possible.
- Text is processed on Hugging Face servers. Only search terms are sent to
  Wikipedia. Do not enter personal or identifiable patient information.
- Outputs can be wrong and do not replace medical advice.
- Qwen3-4B sentence and document adapters are loaded from Hugging Face. Llama
  and the GPT-2 document model appear only in the results table: the free Space
  bundle fits one GPT-2 checkpoint.

## Source bundle

`deployment-bundle.zip` contains `demo/` (React source and built assets), the
two baseline Python modules needed by the model loader, the team's metric
JSON files and the final trained GPT-2 sentence checkpoint. It excludes training examples,
optimizer states, intermediate checkpoints, secrets and environment files.
`app.py` extracts that bundle into `.runtime` when the container starts.

To rebuild the interface, unpack the bundle, run `npm ci` and `npm run build`
in `demo/web`, then rebuild the bundle. Keep `app.py`, `requirements.txt` and
this README at the Space root.

