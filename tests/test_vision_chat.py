import json
from types import SimpleNamespace

import torch

from nanochat.checkpoint_manager import build_model, save_checkpoint
from nanochat.engine import Engine
from nanochat.gpt import GPT, GPTConfig
from nanochat.model_config import bind_model_config
from nanochat.vision import image_prompt, load_image
from scripts.vision_chat import train, training_pair
from test_checkpoint_manager import make_tokenizer


def test_image_sft_and_prefill_round_trip(tmp_path, monkeypatch):
    try:
        from PIL import Image
    except ImportError:
        def synthetic(path, size):
            channel = 0 if path.name == "red.png" else 2
            pixels = torch.full((3, size, size), -1.)
            pixels[channel].fill_(1.)
            return pixels

        monkeypatch.setattr("scripts.vision_chat.load_image", synthetic)
        read_image = synthetic
    else:
        Image.new("RGB", (12, 16), "red").save(tmp_path / "red.png")
        Image.new("RGB", (12, 16), "blue").save(tmp_path / "blue.png")
        read_image = load_image
    tok = make_tokenizer()
    config = GPTConfig(n_layer=2, n_head=2, n_kv_head=2, n_embd=32, sequence_len=32,
                       vocab_size=tok.get_vocab_size(), compute_dtype="float32")
    text_model = GPT(config)
    text_model.init_weights()
    for block in text_model.transformer.h:
        torch.nn.init.normal_(block.attn.c_proj.weight, std=.04)
    device = torch.device("cpu")
    source, output = tmp_path / "text", tmp_path / "vision"
    save_checkpoint(source, 1, text_model.state_dict(), None, bind_model_config(config), tokenizer=tok)
    model, tokenizer, meta = build_model(source, 1, device, "train", attention_backend="sdpa")
    data = tmp_path / "data.jsonl"
    data.write_text(json.dumps(dict(image="red.png", prompt="color?", response="red")) + "\n", encoding="utf-8")
    args = SimpleNamespace(source_dir=source, output_dir=output, data=data, image_size=16,
                           patch_size=8, epochs=1, lr=.001, freeze_text=True, max_video_frames=1)
    train(args, model, tokenizer, meta)
    loaded, tokenizer, _ = build_model(output, 1, device, "eval", attention_backend="sdpa")
    assert model.num_scaling_params() == loaded.num_scaling_params()
    assert loaded.vision.patch_count == 4

    inputs, labels = training_pair(tokenizer, "color?", "red", loaded.vision.patch_count)
    prompt = image_prompt(tokenizer.render_next_turn("color?"), tokenizer, loaded.vision.patch_count)
    assert inputs[:len(prompt)] == prompt
    assert labels[:len(prompt) - 1] == [-1] * (len(prompt) - 1)
    pixels = [read_image(tmp_path / name, 16).unsqueeze(0) for name in ("red.png", "blue.png")]
    ids = torch.tensor([prompt])
    engine = Engine(loaded, tokenizer)
    with torch.inference_mode():
        scores = [loaded(ids, images=p, logits_mode="last") for p in pixels]
        assert not torch.equal(scores[0], scores[1])
        generated = list(engine.generate_steps(prompt, images=pixels[0], max_tokens=2, temperature=0,
                                               enable_tools=False, stop_on_terminal=False))
        first = generated[0].token_ids[0]
        assert first == scores[0].argmax()
        next_logits = loaded(torch.tensor([prompt + [first]]), images=pixels[0], logits_mode="last")
        assert generated[1].token_ids[0] == next_logits.argmax()
        video_prompt = image_prompt(tokenizer.render_next_turn("color?"), tokenizer, 2 * loaded.vision.patch_count)
        video_tokens = torch.tensor([video_prompt])
        clip = torch.stack(pixels, dim=1)
        assert not torch.equal(loaded(video_tokens, images=clip, logits_mode="last"),
                               loaded(video_tokens, images=clip.flip((1,)), logits_mode="last"))
    ordinary = torch.tensor([[1, 2, 3]])
    torch.testing.assert_close(loaded(ordinary), text_model.eval()(ordinary), rtol=0, atol=0)
