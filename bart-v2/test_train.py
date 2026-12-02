import unittest
import warnings

from train import normalize_generated_token_ids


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


if __name__ == "__main__":
    unittest.main()
