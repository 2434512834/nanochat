import os

import pytest
import torch
from torch.nn import functional as F

from nanochat.gpt import GPT, GPTConfig
from nanochat.multimodal.fusion import MODALITIES, Fusion, modality


def build():
    torch.manual_seed(7)
    device = torch.device(os.getenv("NANOCHAT_MEDIA_DEVICE", "cpu"))
    decoder = GPT(
        GPTConfig(
            n_layer=1,
            n_head=2,
            n_kv_head=1,
            n_embd=32,
            vocab_size=128,
            sequence_len=64,
            compute_dtype="float32",
            window_pattern="L",
        )
    )
    decoder.init_weights()
    decoder.configure_attention_backend(device, "sdpa")
    torch.nn.init.normal_(decoder.transformer.h[0].attn.c_proj.weight, std=0.02)
    net = Fusion(decoder, {k: modality(k).encoder(width=16) for k in MODALITIES}).to(
        device
    )
    images = torch.randn(1, 3, 32, 32, device=device)
    data = {
        "image": images,
        "vision": (images, torch.tensor([[3, 5]], device=device)),
        "video": torch.randn(1, 2, 3, 32, 32, device=device),
        "audio": torch.randn(1, 3, 64, device=device),
    }
    return net, torch.tensor([[1, 2, 3, 4]], device=device), data


def test_prefix_targets_gradients_and_kv():
    net, x, media = build()
    plain = net.decoder(x).detach()
    y = x.roll(-1, dims=1)
    y[0, 0] = -1
    loss = net(x, media, y)
    scores = net(x, dict(reversed(list(media.items()))))
    torch.testing.assert_close(
        loss, F.cross_entropy(scores[0, -x.size(1) :], y[0], ignore_index=-1)
    )
    loss.backward()
    for branch in [*net.projections.values(), *net.encoders.values(), net.decoder]:
        grads = [p.grad for p in branch.parameters() if p.grad is not None]
        assert (
            grads
            and all(g.isfinite().all() for g in grads)
            and any(g.count_nonzero() for g in grads)
        )
    torch.testing.assert_close(plain, net.decoder(x), rtol=0, atol=0)
    net.eval()
    with torch.inference_mode():
        generated = net.generate(x, media, 3)
        for token in generated:
            assert net(x, media)[0, -1].argmax().item() == token
            x = torch.cat((x, x.new_tensor([[token]])), dim=1)


def test_invalid_inputs_and_capacity():
    net, x, media = build()
    for bad in [{}, {"unknown": x}, {"audio": media["audio"] * torch.nan}]:
        with pytest.raises(ValueError):
            net(x, bad)
    with pytest.raises(ValueError):
        net(x, media, torch.full_like(x, -1))
    with pytest.raises(ValueError):
        net.decoder(x, media_embeddings=torch.zeros((1, 3, 32), device=x.device))
    with pytest.raises(ValueError):
        net.eval().generate(x, media, 64)


def test_fusion_training_restart_and_corruption(tmp_path):
    import json
    from argparse import Namespace

    from multimodal_cases import manifest, waves
    from test_checkpoint_manager import make_tokenizer

    from nanochat.checkpoint_manager import save_checkpoint
    from nanochat.model_config import bind_model_config
    from scripts.media_fusion import run

    tok = make_tokenizer()
    cfg = GPTConfig(
        n_layer=1,
        n_head=2,
        n_kv_head=1,
        n_embd=32,
        sequence_len=96,
        vocab_size=tok.get_vocab_size(),
        compute_dtype="float32",
    )
    model = GPT(cfg)
    model.init_weights()
    source = tmp_path / "source"
    save_checkpoint(
        source, 0, model.state_dict(), None, bind_model_config(cfg), tokenizer=tok
    )
    config = tmp_path / "conf.json"
    config.write_text(json.dumps({"audio": {"task": "sound", "width": 16}}))
    data = manifest(
        tmp_path,
        [
            {
                "prompt": "pitch",
                "response": "low",
                "media": {"audio": {"audio": waves(tmp_path)[0]["audio"]}},
            }
        ],
    )
    a = Namespace(
        source=source,
        step=0,
        config=config,
        data=data,
        epochs=2,
        max_tokens=2,
        device="cpu",
        resume=None,
        out=tmp_path / "long",
        load=None,
    )
    whole = run(a)
    a.epochs, a.out = 1, tmp_path / "first"
    assert run(a) == whole[:1]
    a.resume, a.out, a.config = a.out, tmp_path / "resumed", None
    assert run(a) == whole[1:]
    full, resumed = [
        torch.load(tmp_path / name / "joint.pt", weights_only=True)
        for name in ("long", "resumed")
    ]
    from test_base_four_step_resume import _exact

    _exact(full, resumed)
    a.load, a.resume, a.out = a.out, None, None
    assert len(run(a)) == 1
    with (a.load / "joint.pt").open("ab") as f:
        f.write(b"invalid")
    with pytest.raises(ValueError, match="changed"):
        run(a)
