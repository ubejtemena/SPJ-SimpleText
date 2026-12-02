import unittest
import warnings

from train import build_parser, normalize_generated_token_ids


class NormalizeGeneratedTokenIdsTests(unittest.TestCase):
    def test_replaces_hugging_face_padding_sentinel(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = normalize_generated_token_ids([[0, -100, 2]], 3, 1)

        self.assertEqual(result, [[0, 1, 2]])
        self.assertEqual(len(caught), 1)
        self.assertIn("-100", str(caught[0].message))

    def test_rejects_ids_outside_vocabulary_with_location(self):
        with self.assertRaisesRegex(ValueError, r"\(0, 1\).*vocabulary"):
            normalize_generated_token_ids([[0, 3]], 3, 1)

    def test_rejects_non_integer_prediction_output(self):
        with self.assertRaisesRegex(TypeError, r"not an integer"):
            normalize_generated_token_ids([[0, 1.5]], 3, 1)


class ControlledComparisonDefaultsTests(unittest.TestCase):
    def test_sentence_training_defaults_match_bart_base(self):
        args = build_parser().parse_args(["--task", "sentence"])
        self.assertEqual(args.epochs, 6.0)
        self.assertEqual(args.learning_rate, 2e-5)
        self.assertEqual(args.batch_size, 8)
        self.assertEqual(args.gradient_accumulation_steps, 1)
        self.assertEqual(args.weight_decay, 0.05)
        self.assertEqual(args.checkpoint_metric, "eval_loss")


if __name__ == "__main__":
    unittest.main()
