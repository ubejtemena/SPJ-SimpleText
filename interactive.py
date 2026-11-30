import argparse
import importlib.util
import sys
from pathlib import Path

import torch
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent

ADAPTERS = {
    ("llama", "sentence"): "llama/runs/llama3b_sent",
    ("llama", "document"): "llama/runs/llama3b_doc",
    ("qwen", "sentence"): "qwen-baseline/models/sentence",
    ("qwen", "document"): "qwen/checkpoints/v2_document/adapter",
}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["llama", "qwen"])
    parser.add_argument("task", choices=["sentence", "document"])
    args = parser.parse_args()

    adapter = ROOT / ADAPTERS[(args.model, args.task)]

    if not (adapter / "adapter_model.safetensors").exists():
        raise FileNotFoundError(f"Adapter not found: {adapter}")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required.")

    max_source = 512 if args.task == "sentence" else 1024
    max_target = 128 if args.task == "sentence" else 256

    print(f"\nLoading {args.model} ({args.task})...")

    if args.model == "llama":
        module = load_module("llama_baseline", "llama/baseline_llama.py")

        tokenizer = AutoTokenizer.from_pretrained(str(adapter))
        tokenizer = module.prepare_tokenizer(tokenizer)

        model = AutoPeftModelForCausalLM.from_pretrained(
            str(adapter),
            dtype=torch.bfloat16,
            device_map={"": 0},
            low_cpu_mem_usage=True,
        )

        num_beams = 4
        eos = tokenizer.eos_token_id

        def encode(text):
            source = module.truncate_source(tokenizer, text, max_source)
            prompt = module.build_prompt(tokenizer, source, args.task)
            return tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")

    elif args.task == "sentence":
        module = load_module(
            "qwen_baseline",
            "qwen-baseline/baseline.py",
        )

        model, tokenizer, _ = module.load_model(
            "Qwen/Qwen3-4B",
            revision="1cfa9a7208912126459214e8b04321603b3df60c",
            adapter=str(adapter),
            training=False,
        )

        num_beams = 4

        eos = list(dict.fromkeys([
            module.end_token_id(tokenizer),
            tokenizer.eos_token_id,
        ]))
        eos = [token for token in eos if token is not None]

        def encode(text):
            ids, truncated = module.prompt_ids(
                tokenizer, text, max_source
            )

            if truncated:
                print("Warning: input text was truncated.")

            return make_inputs(ids)

    else:
        module = load_module("qwen_model", "qwen/model.py")
        dataset = load_module("qwen_dataset", "qwen/dataset.py")

        model, tokenizer = module.load_model(
            adapter=str(adapter),
            training=False,
        )

        num_beams = 1
        eos = [tokenizer.eos_token_id, dataset.answer_end_token_id(tokenizer)]

        def encode(text):
            ids = dataset.prompt_ids(tokenizer, text, args.task, max_source)
            return make_inputs(ids)

    model.eval()
    model.config.use_cache = True

    print("Model loaded successfully.")
    print("Enter text or type 'exit' to quit.")

    while True:
        try:
            text = input("\nComplex text: ").strip()
        except (KeyboardInterrupt, EOFError):
            break

        if text.lower() == "exit":
            break

        if not text:
            continue

        inputs = encode(text)

        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=max_target,
                num_beams=num_beams,
                do_sample=False,
                temperature=1.0,
                top_p=1.0,
                top_k=50,
                eos_token_id=eos,
                pad_token_id=tokenizer.pad_token_id,
                use_cache=True,
            )

        prompt_length = inputs["input_ids"].shape[1]
        answer = tokenizer.decode(
            output[0, prompt_length:],
            skip_special_tokens=True,
        ).strip()

        if args.model == "qwen" and args.task == "document" and answer == "<DELETE>":
            answer = ""

        print("\nSimplified text:")
        print(answer if answer else "[Empty output]")

    print("\nFinished.")


def make_inputs(ids):
    input_ids = torch.tensor([ids], dtype=torch.long, device="cuda")

    return {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
    }


if __name__ == "__main__":
    main()
