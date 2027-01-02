import json
import string

import pyarrow as pa
import pyarrow.parquet as pq

from nanochat.tokenizer import RustBPETokenizer
from nanochat.tokenizer_dictionary import DIRECTORY, EXCLUDED_WORDS, TWO_CHARACTER_WORDS, dictionary_supplement, load_dictionary
from scripts.tok_train import main as train


def test_bundled_dictionary_inventory():
    categories, files = load_dictionary(include_two_character_words=True)
    assert len(categories["chinese_chars"]) == 3500
    assert len(categories["chinese_chars_level_2"]) == 3000
    assert len(categories["chinese_chars_level_3"]) == 1605
    han = [entry for name, entries in categories.items() if name.startswith("chinese_chars") for entry in entries]
    assert len(set(han)) == 8105
    assert set(han) <= set(dictionary_supplement(dict.fromkeys(
        entry for entries in categories.values() for entry in entries
    ), 1_000_000, 9000))
    words = categories[TWO_CHARACTER_WORDS]
    excluded_path = DIRECTORY / f"{EXCLUDED_WORDS}.txt"
    excluded = set(excluded_path.read_text(encoding="utf-8").splitlines())
    assert excluded.isdisjoint(words)
    assert EXCLUDED_WORDS not in categories
    unique_entries = dict.fromkeys(entry for entries in categories.values() for entry in entries)
    assert list(dictionary_supplement(unique_entries, 2_000_000, 18000)) == list(unique_entries)
    assert TWO_CHARACTER_WORDS not in load_dictionary()[0]
    assert files["chinese_chars.txt"]["sha256"] == (
        "79a6c710013cc86617d5db65871f59b2d67dee72415d380a2cc7145a51450fe4"
    )
    assert set(categories["keyboard_symbols"]) == set(string.punctuation)
    assert categories["arabic_digits"] == list(string.digits)
    assert list(dictionary_supplement(["10", "100", "9"], 300, 2)) == ["10"]


def test_dictionary_default_and_opt_out_use_same_corpus(tmp_path):
    data = tmp_path / "data"
    text = "南京市长江大桥，2026！\r\nEnglish words and punctuation.\t"
    for split, row in (("train", text * 80), ("val", "验证集文字。")):
        partition = data / split
        partition.mkdir(parents=True)
        pq.write_table(pa.table({"text": [row]}), partition / "part.parquet")
    manifests = []
    for enabled in (True, False):
        directory = tmp_path / str(enabled)
        args = ["--dataset-path", str(data), "--output-dir", str(directory),
                "--vocab-size", "320", "--dictionary-char-budget", "12", "--skip-evaluation"]
        if not enabled:
            args.append("--no-auxiliary-dictionary")
        assert train(args) == 0
        manifests.append(json.loads((directory / "training_manifest.json").read_text(encoding="utf-8")))
        tokenizer = RustBPETokenizer.from_directory(directory)
        for sample in (text, "𠀀 👩🏽‍💻 Café e\u0301 <|bos|> １２３\x00"):
            assert tokenizer.decode(tokenizer.encode(sample)) == sample
    candidate, control = manifests
    assert candidate["sampled_text_stream_sha256"] == control["sampled_text_stream_sha256"]
    assert candidate["identity_sha256"] != control["identity_sha256"]
    assert "auxiliary_dictionary" not in control["sampling_policy"]
    dictionary = candidate["vocabulary_diagnostics"]["auxiliary_dictionary"]
    assert dictionary["sampled_characters"] == dictionary["sampled_entries"] == 12
    assert dictionary["coverage"]["arabic_digits"]["single_token_rate"] == 1
