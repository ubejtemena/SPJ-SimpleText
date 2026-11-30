import unittest
from baseline import (
    CompletionCollator, decode_predictions, emission_statistics,
    inference_batch, prompt_ids, sample_records, tokenize_records,
)


class FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 2
    unk_token_id = -1

    def convert_tokens_to_ids(self, token):
        return 2 if token == "<|im_end|>" else -1

    def encode(self, text, add_special_tokens=False):
        return [ord(c) + 10 for c in text]

    def decode(self, tokens, skip_special_tokens=False):
        return "".join(chr(int(x) - 10) for x in tokens if int(x) >= 10)

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        assert tokenize and add_generation_prompt and not enable_thinking
        return [3] + self.encode(messages[-1]["content"]) + [4, 5]

    def batch_decode(self, batch, skip_special_tokens=True):
        return [self.decode(row, skip_special_tokens) for row in batch]


class TokenizationTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = FakeTokenizer()
        self.rows = [{"source": "ABC", "reference": "plain"},
                     {"source": "D", "reference": ""}]

    def test_completion_and_empty_eos(self):
        items, report = tokenize_records(self.rows, self.tokenizer, 64, 10)
        for row, item in zip(self.rows, items):
            prompt, _ = prompt_ids(self.tokenizer, row["source"], 64)
            completion = self.tokenizer.encode(row["reference"]) + [2]
            self.assertEqual(item["input_ids"], prompt + completion)
            self.assertEqual(item["labels"], [-100] * len(prompt) + completion)
        self.assertEqual(report["empty_targets"], 1)
        self.assertEqual([x for x in items[1]["labels"] if x != -100], [2])

    def test_truncation_retains_template_and_end_token(self):
        rows = [{"source": "x" * 100, "reference": "y" * 30}]
        items, report = tokenize_records(rows, self.tokenizer, 64, 8)
        self.assertEqual(items[0]["input_ids"][62:64], [4, 5])
        self.assertEqual(items[0]["labels"][-1], 2)
        self.assertEqual(len(items[0]["input_ids"]), 72)
        self.assertEqual(report["source_truncated"], 1)
        self.assertEqual(report["target_truncated"], 1)

    def test_inference_has_no_reference(self):
        items, _ = tokenize_records(self.rows, self.tokenizer, 64, 10, False)
        for row, item in zip(self.rows, items):
            self.assertEqual(item["input_ids"], prompt_ids(self.tokenizer, row["source"], 64)[0])
            self.assertNotIn("labels", item)

    def test_padding_and_causal_loss(self):
        import torch
        from torch.nn.functional import cross_entropy
        items, _ = tokenize_records(self.rows, self.tokenizer, 64, 10)
        batch = CompletionCollator(0)(items)
        self.assertEqual(batch["labels"][1, -1].item(), -100)
        self.assertEqual(batch["attention_mask"][1, -1].item(), 0)
        self.assertEqual(batch["labels"][1, len(items[1]["labels"]) - 1].item(), 2)
        logits = torch.randn(2, batch["input_ids"].shape[1], 256, requires_grad=True)
        loss = cross_entropy(logits[:, :-1].reshape(-1, 256), batch["labels"][:, 1:].reshape(-1), ignore_index=-100)
        loss.backward()
        self.assertTrue(torch.isfinite(loss).item())
        self.assertGreater(logits.grad[1].abs().sum().item(), 0)

    def test_left_padding_and_decode(self):
        import torch
        items, _ = tokenize_records(self.rows, self.tokenizer, 64, 10, False)
        batch = inference_batch(items, 0, "cpu")
        self.assertEqual(batch["attention_mask"][1].tolist(), [0, 0, 1, 1, 1, 1])
        width = batch["input_ids"].shape[1]
        output = torch.cat([batch["input_ids"], torch.tensor([[75, 2], [2, 0]])], dim=1)
        self.assertEqual(decode_predictions(self.tokenizer, output, width), ["A", ""])

    def test_sample_and_statistics(self):
        self.assertEqual(sample_records(list(range(20)), 5, 42), sample_records(list(range(20)), 5, 42))
        result = emission_statistics(["a", "b", "c", "d"], ["", "", "x", "d"], ["", "b", "", "d"])
        for key in ("correct_deletions", "wrong_omissions", "extra_emissions", "correct_nonempty", "exact_source_copies"):
            self.assertEqual(result[key], 1)


if __name__ == "__main__":
    unittest.main()
