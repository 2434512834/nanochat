import unittest

from nanochat.text import tokenizer_document_window


class TokenizerBudgetTests(unittest.TestCase):
    def test_nfc_and_document_cap_match_training_budget(self):
        documents = ["e\u0301", "abcdefgh", "中文"]
        windows = [tokenizer_document_window(document, 3) for document in documents]
        self.assertEqual(windows, ["é", "abc", "中文"])
        self.assertEqual(sum(map(len, windows)), 6)

    def test_invalid_document_cap(self):
        with self.assertRaisesRegex(ValueError, "positive integer"):
            tokenizer_document_window("text", 0)
