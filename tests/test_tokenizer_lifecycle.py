"""Canonical native tokens through publication, worker spawn and model loading."""

from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
import json
import os
import pickle

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from eval.tok_eval import main as evaluate
from eval.tokenizer_metrics import GOLD_DEFAULT, boundaries, document_metrics, gold
from nanochat.checkpoint_manager import build_model, save_checkpoint
from nanochat.engine import Engine
from nanochat.gpt import GPT, GPTConfig
from nanochat.tokenizer import MULTIMODAL_TOKENS, RustBPETokenizer, get_tokenizer, get_tokenizer_dir, tokenizer_sha256
from scripts.tok_train import main as train


CONTROLLED = [
    "南京大学在进行语言研究。语言模型训练包括反向传播。",
    "传统字與简体字都可以编码。😀",
    "The tokenizer handles Python, dates and numbers like 1234 and 3.1415926.",
    "Multiple   spaces\tnewline\r\ncombine cafe\u0301",
    "自然语言处理让程序可以处理对话。",
]


class EncodingDataset(Dataset):
    def __init__(self, tokenizer, directory, samples):
        self.tokenizer = tokenizer
        self.directory = directory
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        text = self.samples[index]
        reopened = get_tokenizer(self.directory, expected_sha256=tokenizer_sha256(self.tokenizer))
        return {"pid": os.getpid(), "ids": self.tokenizer.encode(text),
                "reopened": reopened.encode([text])[0], "sha": tokenizer_sha256(reopened)}


def test_ids_workers_checkpoint_and_inference(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    original = RustBPETokenizer.train_from_iterator(iter(CONTROLLED), 384)
    original = original.with_instruction_tokens()
    labels, _ = gold(GOLD_DEFAULT)
    samples = [row["text"] for row in labels["samples"]]
    samples += ["", "亲爱的 <|assistant_start|>！", "12345\t𠮷\r\n👩\u200d💻"]
    assert not any(text and text in row for text in samples for row in CONTROLLED)
    ids = [original.encode(text) for text in samples]
    original.save(tmp_path / "native")
    fingerprint = tokenizer_sha256(original)
    directory = get_tokenizer(tmp_path / "native", expected_sha256=fingerprint)
    snapshot = RustBPETokenizer.from_snapshot_bytes(original.to_snapshot_bytes())
    unpickled = pickle.loads(pickle.dumps(directory))

    config = GPTConfig(vocab_size=original.get_vocab_size(), sequence_len=64,
                       n_layer=1, n_head=1, n_kv_head=1, n_embd=32, ffn_hidden_dim=64,
                       compute_dtype="float32")
    torch.manual_seed(17)
    model = GPT(config).eval()
    model.init_weights()
    model.configure_attention_backend(torch.device("cpu"), "sdpa")
    save_checkpoint(tmp_path / "checkpoint", 0, model.state_dict(), None,
                    {"model_config": asdict(config)}, tokenizer=original)
    wrong = RustBPETokenizer.train_from_iterator(CONTROLLED * 2, original.get_vocab_size(), mode="bpe")
    wrong.save(tmp_path / "unrelated")
    monkeypatch.setenv("NANOCHAT_TOKENIZER_DIR", str(tmp_path / "unrelated"))
    monkeypatch.setenv("NANOCHAT_TOKENIZER_SHA256", tokenizer_sha256(wrong))
    loaded_model, restored, metadata = build_model(tmp_path / "checkpoint", 0, torch.device("cpu"),
                                                    "eval", attention_backend="sdpa")
    assert metadata["tokenizer"]["sha256"] == fingerprint
    for tokenizer in (directory, snapshot, unpickled, restored):
        assert tokenizer.to_snapshot_bytes() == original.to_snapshot_bytes()
        assert tokenizer_sha256(tokenizer) == fingerprint
        assert tokenizer.get_vocab_size() == original.get_vocab_size()
        assert tokenizer.encode(samples, num_threads=2) == ids
        assert [tokenizer.encode(text) for text in samples] == ids
        assert tokenizer.get_special_tokens() == original.get_special_tokens()
        for special in original.get_special_tokens():
            assert original.encode_special(special) == tokenizer.encode_special(special)
        for text, row in zip(samples, ids, strict=True):
            assert all(0 <= token_id < tokenizer.get_vocab_size() for token_id in row)
            assert tokenizer.decode(row) == "".join(tokenizer.decode_stream(row)) == text
            assert b"".join(tokenizer.decode_single_token_bytes(i) for i in row) == text.encode("utf-8")

    loader = DataLoader(EncodingDataset(directory, tmp_path / "native", samples), batch_size=None,
                        num_workers=2, multiprocessing_context="spawn")
    workers = set()
    for i, result in enumerate(loader):
        workers.add(result["pid"])
        assert result["ids"] == result["reopened"] == ids[i]
        assert result["sha"] == fingerprint
    assert len(workers) == 2 and os.getpid() not in workers

    prompt = [original.get_bos_token_id(), *ids[0]]
    assert Engine(model, original).generate_batch(prompt, max_tokens=2, temperature=0) == (
        Engine(loaded_model, restored).generate_batch(prompt, max_tokens=2, temperature=0))


def make_split(path, name, rows):
    directory = path / name
    directory.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pydict({"text": rows}), directory / "part.parquet", row_group_size=1)


def test_yaml_routing_manifest_and_immutable_publication(tmp_path, monkeypatch):
    data = tmp_path / "data"
    make_split(data, "train", CONTROLLED)
    directory = tmp_path / "published"
    config = tmp_path / "run.yaml"
    config.write_text("tokenizer:\n  mode: bpe\n  vocab_size: 320\n  max_chars: 4000\n  doc_cap: 200\n  seed: 7\n")
    args = ["--config", str(config), "--dataset-path", str(data), "--output-dir", str(directory)]
    with pytest.raises(SystemExit):
        train([*args, "--mode", "character"])
    with pytest.raises(SystemExit):
        train([*args, "--character"])
    removed_mode = tmp_path / "character.yaml"
    removed_mode.write_text(config.read_text().replace("  mode: bpe\n", "  mode: character\n"))
    with pytest.raises(SystemExit):
        train([*args, "--config", str(removed_mode)])
    with pytest.raises(SystemExit):
        train([*args, "--retrain", "--verify-sampled-stream"])
    with pytest.raises(SystemExit):
        train([*args, "--verify-sampled-stream"])
    assert train([*args, "--retrain"]) == 0
    assert train([*args, "--mode", "bpe", "--verify-sampled-stream"]) == 0
    without_mode = tmp_path / "without_mode.yaml"
    without_mode.write_text(config.read_text().replace("  mode: bpe\n", ""))
    assert train([*args, "--config", str(without_mode), "--verify-sampled-stream"]) == 0
    with pytest.raises(SystemExit):
        train([*args, "--retrain"])

    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(tmp_path / "base"))
    monkeypatch.delenv("NANOCHAT_TOKENIZER_DIR", raising=False)
    assert get_tokenizer_dir() == tmp_path / "base" / "tokenizer"
    monkeypatch.setenv("NANOCHAT_TOKENIZER_DIR", str(tmp_path / "elsewhere"))
    assert get_tokenizer_dir() == tmp_path / "elsewhere"
    assert get_tokenizer_dir(directory) == directory
    monkeypatch.setenv("NANOCHAT_TOKENIZER_SHA256", "f" * 64)
    with pytest.raises(ValueError, match="expected fingerprint"):
        get_tokenizer(directory)
    snapshot = (directory / "tokenizer.json").read_bytes()
    content = {path.name: path.read_bytes() for path in directory.iterdir()}
    same = get_tokenizer(directory, expected_sha256=sha256(snapshot).hexdigest())
    same.save(directory)
    different = RustBPETokenizer.train_from_iterator([text[::-1] for text in CONTROLLED], same.get_vocab_size())
    assert different.get_vocab_size() == same.get_vocab_size()
    with pytest.raises(ValueError, match="overwrit"):
        different.save(directory)
    assert content == {path.name: path.read_bytes() for path in directory.iterdir()}

    manifest_path = directory / "training_manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    assert manifest["sampling_policy"]["tokenizer_behavior"]["mode"] == "bpe"
    byte_path = directory / "token_bytes.pt"
    lengths = torch.load(BytesIO(content[byte_path.name]), weights_only=True)
    lengths[0] = 7
    torch.save(lengths, byte_path)
    with pytest.raises(ValueError, match="byte weights do not match"):
        RustBPETokenizer.from_directory(directory)
    blob = byte_path.read_bytes()
    manifest["outputs"][byte_path.name] = {"sha256": sha256(blob).hexdigest(), "size": len(blob)}
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="differ from the bound vocabulary"):
        RustBPETokenizer.from_directory(directory)
    byte_path.unlink()
    with pytest.raises(FileNotFoundError):
        RustBPETokenizer.from_directory(directory)


@pytest.mark.parametrize("instruction_tokens", [False, True])
def test_multimodal_markers_reserve_vocab_slots_and_round_trip(tmp_path, instruction_tokens):
    data = tmp_path / "data"
    make_split(data, "train", CONTROLLED)
    output = tmp_path / "tokenizer"
    args = ["--dataset-path", str(data), "--output-dir", str(output),
            "--vocab-size", "280", "--multimodal-tokens"]
    if instruction_tokens:
        args.append("--instruction-tokens")
    assert train(args) == 0
    tokenizer = RustBPETokenizer.from_directory(output)
    assert tokenizer.registry_version == (4 if instruction_tokens else 3)
    assert tokenizer.get_vocab_size() == 280
    for token_id, marker in enumerate(MULTIMODAL_TOKENS, start=273):
        assert tokenizer.encode_special(marker) == token_id
        assert tokenizer.decode([token_id]) == marker
        assert token_id not in tokenizer.encode(marker)
    assert tokenizer.encode_special("<|bos|>") == 256
    if instruction_tokens:
        assert tokenizer.encode_special("<|execute|>") == 272


def test_invalid_training_sources_and_sizes(tmp_path):
    with pytest.raises(ValueError, match="nonempty"):
        RustBPETokenizer.train_from_iterator([""], 280)
    with pytest.raises(ValueError, match="string"):
        RustBPETokenizer.train_from_iterator(["前缀", None], 280)
    with pytest.raises(ValueError, match="surrogate"):
        RustBPETokenizer.train_from_iterator(["\ud800"], 280)
    with pytest.raises(ValueError, match="at least"):
        RustBPETokenizer.train_from_iterator(["正文"], 264)
    with pytest.raises(ValueError, match="Invalid tokenizer mode"):
        RustBPETokenizer.train_from_iterator(["正文"], 300, mode="character")
    root = tmp_path / "data"
    make_split(root, "train", ["", "", ""])
    directory = tmp_path / "never-published"
    with pytest.raises(SystemExit):
        train(["--dataset-path", str(root), "--output-dir", str(directory)])
    assert not directory.exists()


def test_only_ours_evaluation_counts_all_batches_and_supports_empty_inputs(tmp_path, monkeypatch, capsys):
    original = RustBPETokenizer.train_from_iterator(CONTROLLED, 384)
    directory, data, report = (tmp_path / name for name in ("tokenizer", "data", "report.json"))
    original.save(directory)
    rows = ["你好  ", "", "第二个段落"]
    make_split(data, "train", rows)
    make_split(data, "val", ["", ""])
    monkeypatch.setattr(RustBPETokenizer, "from_pretrained",
                        lambda *_: pytest.fail("offline evaluation tried to load an external tokenizer"))
    monkeypatch.setenv("NANOCHAT_TOKENIZER_DIR", str(tmp_path / "unrelated"))
    assert evaluate(["--only-ours", "--dataset-path", str(data), "--tokenizer-dir", str(directory),
                     "--tokenizer-sha256", tokenizer_sha256(original), "--output", str(report)]) == 0
    rendered = capsys.readouterr().out
    assert "Bytes/token" in rendered and "dataset-train" in rendered and "Chinese gold" in rendered
    selected = json.loads(report.read_text())["tokenizers"]["ours"]
    assert selected["tokenizer_mode"] == "bpe"
    assert selected["documents"]["dataset-train"]["documents"] == 3
    assert selected["documents"]["dataset-train"]["tokens"] == sum(len(original.encode(t)) for t in rows)
    assert selected["documents"]["dataset-val"]["utf8_bytes_per_token"] is None
    assert selected["chinese"]["roundtrip_success_rate"] == 1.0
    assert document_metrics(original, [])["roundtrip_success_rate"] is None
    assert boundaries(original, [])["roundtrip_success_rate"] is None
