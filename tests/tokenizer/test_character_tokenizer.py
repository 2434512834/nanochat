import tempfile
import unittest
from pathlib import Path

from nanochat.tokenizer.tokenizer import CharacterTokenizer


class CharacterTokenizerTests(unittest.TestCase):
    def test_atomic_characters_and_unknown_byte_fallback(self):
        tokenizer = CharacterTokenizer(list("中文0123456789+=\n"))
        self.assertEqual(len(tokenizer.encode_ordinary("中文12+3=9")), 8)
        self.assertEqual(len(tokenizer.encode_ordinary("𠀀")), 4)
        self.assertEqual(
            tokenizer.decode(tokenizer.encode_ordinary("中文𠀀12+3=9<|im_start|>")),
            "中文𠀀12+3=9<|im_start|>",
        )
        self.assertNotIn(
            tokenizer.encode_special("<|im_start|>"), tokenizer.encode_ordinary("<|im_start|>")
        )

    def test_save_load_and_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "vocab.json"
            CharacterTokenizer(list("你好1")).save(path)
            loaded = CharacterTokenizer.from_file(path)
            self.assertEqual(loaded.decode(loaded.encode_ordinary("你好1")), "你好1")
        with self.assertRaises(ValueError):
            CharacterTokenizer(["你", "你"])


if __name__ == "__main__":
    unittest.main()
