from dataclasses import replace
import hashlib
import json
import pytest
import torch
from torch.nn.functional import linear
from nanochat.gpt import GPT, GPTConfig
from nanochat.chat_protocol import chat_protocol_record
from nanochat.context_policy import resolve_context_policy
from nanochat.quantization import (
    QuantizationConfig as Policy,
    artifact,
    ptq,
    validation,
)
from nanochat.quantization.codec import encode, decode, activation, NF4, pack4, unpack4
from nanochat.quantization.linear import Packed, convert, selection
from nanochat.quantization.cache import PackedCache
from nanochat.quantization.qat import STE, FakeLinear
from tokenizer_test_helpers import make_tokenizer

C = Policy(enabled=True, method="rtn")


@pytest.mark.parametrize("kind", ["int4", "int8", "nf4", "e4m3", "e5m2"])
@pytest.mark.parametrize("gran", ["tensor", "channel", "group", "block"])
def test_reference(kind, gran):
    c = replace(C, weight_dtype=kind, granularity=gran)
    x = torch.linspace(-4, 4, 111).reshape(37, 3).T
    q, s, z = encode(x, c)
    assert q.shape == (3, 19 if kind in ("int4", "nf4") else 37)
    assert z is None and (s > 0).all()
    y = decode(q, s, z, 37, c)
    assert (x - y).abs().max() < dict(
        int4=0.29, int8=0.016, nf4=0.62, e4m3=0.16, e5m2=0.29
    )[kind]
    for val in [0.0, 1.0, -1.0, 1e-38, torch.finfo(torch.float32).max]:
        w = torch.full_like(x, val)
        a = decode(*encode(w, c), 37, c)
        assert a.isfinite().all()
        if abs(val) <= 1:
            torch.testing.assert_close(w, a)


@pytest.mark.parametrize("kind", ["int4", "int8"])
@pytest.mark.parametrize("mode", ["percentile", "mse", "minmax"])
def test_affine(kind, mode):
    c = replace(
        C, weight_dtype=kind, symmetric=False, zero_point=True, calibration_method=mode
    )
    x = torch.tensor([[-1.0, 0, 2.0], [0.0, 0, 0]])
    q, s, z = encode(x, c)
    assert z[0].item() == (5 if kind == "int4" else 85)
    assert (decode(q, s, z, 3, c) - x).abs().max() < 0.05
    if mode == "minmax":
        assert (unpack4(q, 3) if kind == "int4" else q)[0].tolist() == (
            [0, 5, 15] if kind == "int4" else [0, 85, 255]
        )


def test_codes():
    x = torch.arange(16, dtype=torch.uint8)
    assert pack4(x).tolist() == list(range(16, 256, 34))
    torch.testing.assert_close(unpack4(pack4(x), 16), x)
    c = replace(C, weight_dtype="nf4")
    torch.testing.assert_close(unpack4(encode(torch.tensor(NF4), c)[0], 16), x)
    a, s = activation(torch.tensor([[-1.0, 1.0], [0.0, 2.0]]))
    assert a.tolist() == [[-127, 127], [0, 127]]
    torch.testing.assert_close(s.flatten(), torch.tensor([1.0, 2.0]) / 127)


@pytest.mark.parametrize("val", [float("inf"), float("nan"), -float("inf")])
def test_nonfinite(val):
    with pytest.raises(ValueError):
        encode(torch.tensor([val]), C)
    with pytest.raises(ValueError):
        activation(torch.tensor([val]))


def model(kv=1, sequence_len=128, *, tied=False):
    torch.manual_seed(7)
    tok = make_tokenizer()
    cfg = GPTConfig(
        sequence_len=sequence_len,
        vocab_size=tok.get_vocab_size(),
        n_layer=1,
        n_head=2,
        n_kv_head=kv,
        n_embd=32,
        window_pattern="L",
        ffn_activation="swiglu",
        ffn_hidden_dim=35,
        compute_dtype="float32",
        tie_word_embeddings=tied,
    )
    m = GPT(cfg)
    m.init_weights()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "c_proj" in n:
                p.normal_(0, 0.02)
    m.configure_attention_backend(torch.device("cpu"), "sdpa")
    m.context_policy = resolve_context_policy(cfg)
    return m.eval(), tok


def test_int8_single_position_deployment_probe(tmp_path, monkeypatch):
    import sys

    from scripts import quantize

    m, tok = model(sequence_len=1)
    meta = dict(
        tokenizer=dict(sha256=hashlib.sha256(tok.to_snapshot_bytes()).hexdigest(),
                       versions=tok.get_encoding_versions()),
        checkpoint_id="a" * 64,
        checkpoint_manifest={"files": [dict(path="model_x", sha256="b" * 64)]},
    )
    monkeypatch.setattr(quantize, "source", lambda *_: (m, tok, meta))
    config = tmp_path / "config.json"
    config.write_text(json.dumps(replace(C, weight_dtype="int8").document()), encoding="utf-8")
    path = tmp_path / "int8"
    monkeypatch.setattr(sys, "argv", ["quantize", "convert", "--config", str(config), "--output", str(path)])
    converted = quantize.run(quantize.cli())
    monkeypatch.setattr(sys, "argv", ["quantize", "verify", "--artifact", str(path)])
    verified = quantize.run(quantize.cli())
    assert converted["layers"]
    for report in (converted, verified):
        assert report["probe_mode"] == "prefill" and report["prompt_tokens"] == 1
        assert report["tokens"] == [] and report["text"] == ""
    assert converted["logits_sha256"] == verified["logits_sha256"]
    with pytest.raises(ValueError, match="above context limit"):
        quantize.signature(m, tok, replace(C, weight_dtype="int8"), "explicit prompt", 1)


@pytest.mark.parametrize("fmt,dtype,terminal", [
    ("native", "float32", "bos"), ("native", "bfloat16", None), ("hf", "float32", "eos"),
])
def test_release_conversion_acceptance(tmp_path, monkeypatch, fmt, dtype, terminal):
    if fmt == "hf":
        pytest.importorskip("transformers")
        pytest.importorskip("safetensors")
    from scripts import convert_model

    source, tok = model(tied=True)
    if terminal:
        token = tok.get_bos_token_id() if terminal == "bos" else tok.encode_special("<|assistant_end|>")

        def force_terminal(head, states):
            logits = torch.zeros((*states.shape[:-1], head.out_features), device=states.device)
            logits[..., token] = 1
            return logits

        monkeypatch.setattr(type(source.lm_head), "forward", force_terminal)
    meta = dict(
        tokenizer=dict(sha256=hashlib.sha256(tok.to_snapshot_bytes()).hexdigest(),
                       versions=tok.get_encoding_versions()),
        checkpoint_id="a" * 32,
    )
    monkeypatch.setattr(convert_model, "load_model", lambda *args, **kwargs: (source, tok, meta))
    path = tmp_path / "export"
    receipt = convert_model.export("base", "test", fmt, dtype, path)
    cases = receipt["acceptance"]["cases"]
    assert set(cases) == {"chinese", "english", "multi_turn", "special_tokens"}
    if terminal:
        assert all(row["finish_reason"] == terminal and row["generated_tokens"] == 1 for row in cases.values())
    assert convert_model.verify(path, receipt["manifest_sha256"])["format"] == fmt


@pytest.mark.parametrize("kv", [1, 2])
@pytest.mark.parametrize("kind", ["int4", "int8", "e4m3", "e5m2"])
@torch.inference_mode()
def test_cache(kv, kind):
    m, _ = model(kv)
    convert(m, C)
    x = torch.arange(12)[None, :]
    cache = PackedCache(m, 1, 12, kind, block=kv == 2)
    expected = m(x, kv_cache=cache)
    cache.reset()
    m(x[:, :6], kv_cache=cache)
    m(x[:, 6:-1], kv_cache=cache)
    dest = PackedCache(m, 2, 12, kind, block=kv == 2)
    dest.prefill(cache)
    y = m(x[:, -1:].expand(2, -1), kv_cache=dest)
    torch.testing.assert_close(y, expected[:, -1:].expand(2, -1, -1))
    assert dest.validate_layout() == 12
    with pytest.raises((ValueError, RuntimeError)):
        m(x[:, :1].expand(2, -1), kv_cache=dest)


@pytest.mark.parametrize(
    "bad",
    [
        "tokenizer.json",
        "packed_weights.bin",
        "quantization_config.json",
        "manifest.json",
    ],
)
@torch.no_grad()
def test_artifact(tmp_path, bad):
    m, tok = model()
    c = replace(
        C,
        target_modules=(*C.target_modules, "lm_head", "transformer.wte"),
        weight_dtype="int4",
    )
    info = convert(m, c)
    meta = dict(
        tokenizer=dict(
            sha256=hashlib.sha256(tok.to_snapshot_bytes()).hexdigest(),
            versions=tok.get_encoding_versions(),
        ),
        checkpoint_id="a" * 64,
        checkpoint_manifest={"files": [dict(path="model_x", sha256="b" * 64)]},
    )
    path = tmp_path / "new"
    digest = artifact.publish(path, m, tok, meta, c, info)
    loaded, _, _ = artifact.load(path, expected=digest)
    x = torch.arange(8)[None, :]
    assert torch.equal(m(x), loaded(x))
    for k, v in m.state_dict().items():
        assert torch.equal(v, loaded.state_dict()[k])
    with pytest.raises(FileExistsError):
        artifact.publish(path, m, tok, meta, c, info)
    with (path / bad).open("ab") as f:
        f.write(b"X")
    with pytest.raises(ValueError):
        artifact.load(path, expected=digest)


def test_artifact_preserves_inference_policy_and_reads_legacy(tmp_path):
    m, tok = model(sequence_len=8)
    parameters = convert(m, C)
    meta = dict(
        tokenizer=dict(sha256=hashlib.sha256(tok.to_snapshot_bytes()).hexdigest(),
                       versions=tok.get_encoding_versions()),
        checkpoint_id="a" * 32,
        checkpoint_manifest={"files": [dict(path="model_x", sha256="b" * 64)]},
        context_policy={"runtime_max_len": 6},
        chat_protocol=chat_protocol_record(),
    )
    path = tmp_path / "packed"
    artifact.publish(path, m, tok, meta, C, parameters)
    packed, tokenizer, _ = artifact.load(path)
    packed.context_policy.check_request(4, 2, model=packed)
    with pytest.raises(ValueError, match="above context limit 6"):
        packed.context_policy.check_request(4, 3, model=packed)
    assert validation.benchmark(packed, C, 1, 4, steps=2, repeats=1, warmup=0)["status"] == "UNSUPPORTED"
    assert validation.benchmark(packed, C, 1, 4, steps=1, repeats=1, warmup=0)["steps"] == 1
    with pytest.raises(ValueError, match="above context limit 6"):
        validation.measure(packed, tokenizer, [[1] * 7])
    assert tokenizer.chat_protocol_version == meta["chat_protocol"]["version"]
    manifest_path = path / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    assert manifest["chat_protocol"] == meta["chat_protocol"]
    for update, message in [
        ({"context_policy": {"train_context_len": 8, "runtime_max_len": 9}}, "runtime_max_len"),
        ({"context_policy": {"train_context_len": 8, "runtime_max_len": True}}, "runtime_max_len"),
        ({"chat_protocol": {"version": 999}}, "chat protocol"),
        ({"chat_protocol": {**meta["chat_protocol"], "protocol_sha256": "0" * 64}}, "chat protocol"),
    ]:
        manifest_path.write_bytes(artifact.dump({**manifest, **update}))
        with pytest.raises(ValueError, match=message):
            artifact.load(path)
    legacy = dict(manifest, format_version=1)
    del legacy["context_policy"], legacy["chat_protocol"]
    manifest_path.write_bytes(artifact.dump(legacy))
    old, _, _ = artifact.load(path)
    assert old.context_policy.runtime_max_len == 8

    long_meta = {**meta, "context_policy": {"runtime_max_len": 12, "validated_context_len": 12,
                                          "validation_record": {}}}
    long_path = tmp_path / "long"
    m.context_policy = resolve_context_policy(m.config, long_meta)
    artifact.publish(long_path, m, tok, long_meta, C, parameters)
    long, _, _ = artifact.load(long_path)
    assert long.context_policy.runtime_max_len == 8


@pytest.mark.parametrize("field", ["ids", "text_hashes", None])
def test_quantize_checks_calibration_overlap_before_fitting(tmp_path, monkeypatch, field):
    from types import SimpleNamespace
    from scripts import quantize

    m, tok = model()
    c = replace(C, calibration_samples=1)
    calibration_path = tmp_path / "calibration.jsonl"
    monkeypatch.setattr(quantize, "ROOT", tmp_path)
    observed = []
    monkeypatch.setattr(ptq, "capture", lambda model, tokens: observed.append(tokens))
    for split, sample_id, sample in (
        ("calibration", "sample-c", "Hello calibration"),
        ("development", "sample-d", "Separate development"),
        ("final", "sample-c" if field == "ids" else "sample-f",
         "ＨＥＬＬＯ　calibration" if field == "text_hashes" else "Different final text"),
    ):
        (tmp_path / (split + ".jsonl")).write_text(
            json.dumps(dict(split=split, id=sample_id, text=sample)) + "\n", encoding="utf-8",
        )
    if field == "text_hashes":
        with pytest.raises(ValueError, match=f"calibration vs final: overlapping quantization data \\({field}\\)"):
            quantize.prepare(SimpleNamespace(calibration=calibration_path), c, m, tok, {})
        assert observed == []
    else:
        _, _, calibration, binding = quantize.prepare(SimpleNamespace(calibration=calibration_path), c, m, tok, {})
        assert len(observed) == 1
        assert calibration["ids"] == ["sample-c"] and len(calibration["text_hashes"]) == 1
        assert binding == {
            "development_sha256": artifact.sha(tmp_path / "development.jsonl"),
            "final_sha256": artifact.sha(tmp_path / "final.jsonl"),
            "normalization_version": "nfkc-casefold-no-whitespace-turns-v1",
        }
        with pytest.raises(ValueError, match="missing corpus identity evidence"):
            ptq.require_disjoint({"ids": ["legacy"]}, calibration, description="legacy")


def test_calibrated_artifact_requires_original_evaluation_files(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from scripts import quantize

    c = replace(C, method="awq", weight_dtype="int4", calibration_samples=1)
    config = tmp_path / "awq.json"
    config.write_bytes(artifact.dump(c.document()))
    paths = {}
    for split in ("calibration", "development", "final"):
        path = paths[split] = tmp_path / f"{split}.jsonl"
        path.write_bytes(artifact.dump({"id": split, "split": split, "text": f"Original {split} text."}) + b"\n")
    monkeypatch.setattr(quantize, "ROOT", tmp_path)
    reference, tok = model()
    meta = {
        "checkpoint_id": "a" * 32,
        "tokenizer": {"sha256": hashlib.sha256(tok.to_snapshot_bytes()).hexdigest(),
                      "versions": tok.get_encoding_versions()},
        "checkpoint_manifest": {"files": [{"path": "model_x", "sha256": "b" * 64}]},
    }
    monkeypatch.setattr(quantize, "source", lambda args, cfg: (model()[0], tok, meta))
    dest = tmp_path / "packed"
    args = SimpleNamespace(action="convert", device="cpu", artifact=None, config=config,
                           calibration=paths["calibration"], output=dest, steps=1, prompt="Ready.")
    converted = quantize.run(args)
    manifest_path = dest / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    assert manifest["evaluation_binding"] == {
        "development_sha256": artifact.sha(paths["development"]),
        "final_sha256": artifact.sha(paths["final"]),
        "normalization_version": "nfkc-casefold-no-whitespace-turns-v1",
    }
    compare = SimpleNamespace(**vars(args))
    compare.action, compare.artifact, compare.config = "compare", dest, None
    compare.expected = converted["manifest"]
    compare.split, compare.reference_dtype = "development", "float32"
    assert quantize.run(compare)["evaluation_binding"] == manifest["evaluation_binding"]

    def unexpected_measure(*args, **kwargs):
        pytest.fail("Scored an artifact without its original evaluation binding")

    monkeypatch.setattr(validation, "measure", unexpected_measure)
    for split in ("development", "final"):
        original = paths[split].read_bytes()
        # A byte-level change is rejected even when normalized text is identical.
        paths[split].write_bytes(original.rstrip(b"\n") + b" \n")
        with pytest.raises(ValueError, match=f"Evaluation binding mismatch: {split}_sha256"):
            quantize.run(compare)
        paths[split].write_bytes(original)

    for key in ("normalization_version", "final_sha256"):
        changed = dict(manifest["evaluation_binding"], **{key: "0" * 64})
        manifest_path.write_bytes(artifact.dump(dict(manifest, evaluation_binding=changed)))
        compare.expected = None
        with pytest.raises(ValueError, match=f"Evaluation binding mismatch: {key}"):
            quantize.run(compare)
    manifest.pop("evaluation_binding")
    manifest_path.write_bytes(artifact.dump(manifest))
    artifact.load(dest)
    with pytest.raises(ValueError, match="Missing historical evaluation binding"):
        quantize.run(compare)


def test_alias():
    m, _ = model()
    m.lm_head.weight = m.transformer.wte.weight
    assert not selection(m, Policy())
    with pytest.raises(ValueError):
        selection(m, replace(C, target_modules=("lm_head",)))


def test_fake():
    x = torch.tensor([1.0, 2.0], requires_grad=True)
    STE.apply(x, x.detach(), torch.tensor([False, True])).sum().backward()
    assert x.grad.tolist() == [0, 1]
    layer = FakeLinear(33, 7, bias=False)
    layer.policy, layer.update, layer.fixed = C, 1, None
    w = layer.weight.detach().clone()
    opt = torch.optim.AdamW(layer.parameters())
    x = torch.randn(2, 33)
    y = layer(x)
    torch.testing.assert_close(y, linear(x, decode(*encode(w, C), 33, C)))
    y.sum().backward()
    opt.step()
    assert layer.weight.dtype == torch.float32 and not torch.equal(layer.weight, w)


def test_backend():
    c = replace(C, weight_dtype="int4", backend="fused")
    w = torch.randn(10, 35)
    m = Packed(c, 35, encode(w, c)).eval()
    x = torch.randn(1, 35)
    with pytest.raises(ValueError):
        m(x)
    m.c = replace(c, allow_fallback=True)
    torch.testing.assert_close(m(x), linear(x, m.unpack()))
    assert m.reason and m.actual == "REFERENCE_DEQUANT"


@pytest.mark.parametrize("backend", ["native", "fused"])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda(backend):
    c = replace(
        C,
        backend=backend,
        **(
            dict(weight_dtype="int4")
            if backend == "fused"
            else dict(activation_dtype="int8", granularity="channel")
        ),
    )
    torch.manual_seed(8)
    w = torch.randn(37, 65, device="cuda")
    m = Packed(c, 65, encode(w, c)).eval()
    x = torch.randn(2, 13, 65, device="cuda")
    y = m(x)
    assert m.actual != "REFERENCE_DEQUANT"
    if backend == "native":
        a, s = activation(x)
        x = a.float() * s
    torch.testing.assert_close(y, linear(x.double(), m.unpack().double()).float())


@pytest.mark.parametrize("method", ["gptq", "awq", "smoothquant"])
def test_ptq(method):
    m, _ = model()
    c = replace(
        C, method=method, activation_dtype="int8" if method == "smoothquant" else "none"
    )
    with torch.no_grad():
        rows = convert(m, c, ptq.capture(m, [list(range(9))]))
        assert all(r["activation_mse"] >= 0 for r in rows.values())
        assert m(torch.arange(9)[None, :]).isfinite().all()


def test_search_and_gate():
    r = dict(
        protocol="a",
        split="development",
        bpb=1,
        loss=1,
        accuracy=1,
        eos=1,
        repeat=0,
        bytes=100,
        peak=50,
        decode=10,
    )
    s = dict(r, bytes=50)
    assert validation.pareto([r, s]) == [s]
    t = dict(
        bpb=0,
        loss=0,
        accuracy=0,
        eos=0,
        repeat=0,
        min_savings=0.5,
        max_peak=50,
        min_decode=10,
    )
    assert all(validation.gates(r, s, t).values())
    assert not all(validation.gates(r, dict(s, loss=2), t).values())
    with pytest.raises(ValueError):
        validation.gates(r, dict(s, protocol="b"), t)
    with pytest.raises(ValueError):
        validation.pareto([dict(s, split="final")])


@pytest.mark.parametrize("group", [32, 64, 128, 256])
def test_groups_and_frozen(group):
    w = torch.randn(3, 259)
    c = replace(C, group_size=group)
    q, s, z = encode(w, c)
    assert s.shape == (3, (259 + group - 1) // group, 1)
    assert torch.equal(q, encode(w, c, (s, z))[0])
    with pytest.raises(ValueError):
        encode(w, c, (s * 0, z))


@pytest.mark.parametrize(
    "raw",
    [
        "method: none\nmethod: rtn",
        "weight_dtype: bad",
        "wrong: true",
        "kv_cache_dtype: int8",
        "qat_enabled: true",
    ],
)
def test_bad_config(tmp_path, raw):
    f = tmp_path / "c.yaml"
    f.write_text(raw)
    with pytest.raises(ValueError):
        Policy.read(f)


@pytest.mark.parametrize(
    "option",
    ["cuda_graph", "parallel", "attention_backend", "ffn_sharding"],
)
def test_qat_protected(tmp_path, option):
    from types import SimpleNamespace
    from nanochat.quantization.qat import Schedule

    f = tmp_path / "c.yaml"
    f.write_text("enabled: true\nmethod: qat\nqat_enabled: true\nfreeze_from: 3")
    m, _ = model()
    a = SimpleNamespace(
        quant_config=f,
        parallel="single",
        attention_backend="sdpa",
        cuda_graph="off",
        ffn_sharding=False,
        continual_config=None,
    )
    setattr(a, option, "on")
    with pytest.raises(ValueError):
        Schedule(m, a, "cpt", 1)


def test_compile_guard():
    layer = FakeLinear(32, 32, bias=False)
    layer.policy, layer.update, layer.fixed = C, 1, None
    x = torch.ones(2, 32)
    assert torch.equal(torch.compile(layer, backend="eager")(x), layer(x))
    with pytest.raises(torch._dynamo.exc.Unsupported):
        torch.compile(lambda v: layer(v) + 1, backend="eager", fullgraph=True)(x)


def test_observer_restore(tmp_path):
    from types import SimpleNamespace
    from nanochat.quantization.qat import Schedule

    f = tmp_path / "c.yaml"
    f.write_text(
        "enabled: true\nmethod: qat\nqat_enabled: true\nfreeze_from: 3\nzero_point: true\nsymmetric: false"
    )
    a = SimpleNamespace(
        quant_config=f,
        parallel="single",
        attention_backend="sdpa",
        cuda_graph="off",
        ffn_sharding=False,
        continual_config=None,
    )
    m, _ = model()
    t = Schedule(m, a, "cpt", 1)
    t.begin(1)
    t.begin(2)
    state = t.state()
    new_model, _ = model()
    new = Schedule(new_model, a, "cpt", 1)
    new.restore(state, 2)
    new.begin(3)
    t.begin(3)
    assert torch.equal(m(torch.tensor([[1, 2]])), new_model(torch.tensor([[1, 2]])))
    for name, layer in new.layers.items():
        assert all(torch.equal(x, y) for x, y in zip(layer.fixed, t.layers[name].fixed))
    next(iter(state["observers"].values()))["amax"] = []
    with pytest.raises(ValueError):
        new.restore(state, 2)
