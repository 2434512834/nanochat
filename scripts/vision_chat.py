"""Train on RGB image question-answer pairs or generate an image-conditioned reply."""

import argparse
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path

import torch

from nanochat.assistant_response import AssistantResponseParser
from nanochat.checkpoint_manager import build_model, save_checkpoint
from nanochat.engine import Engine
from nanochat.model_config import bind_model_config
from nanochat.training_routes.experts import finish_routing
from nanochat.vision import VisionEncoder, image_prompt, load_image


def training_pair(tokenizer, prompt, response, patch_count):
    if any(not isinstance(text, str) or not text.strip() for text in (prompt, response)):
        raise ValueError("prompt and response must be nonempty strings")
    conversation = {"messages": [{"role": "user", "content": prompt},
                                 {"role": "assistant", "content": response}]}
    tokens, mask = tokenizer.render_conversation(conversation)
    tokens = image_prompt(tokens, tokenizer, patch_count)
    mask = [mask[0], *([0] * patch_count), *mask[1:]]
    return tokens[:-1], [token if use else -1 for token, use in zip(tokens[1:], mask[1:], strict=True)]


def read_visual(row, root, size, max_frames):
    if "frames" not in row:
        return load_image(root / row["image"], size).unsqueeze(0)
    frames = row["frames"]
    if ("image" in row or not isinstance(frames, list) or not 1 <= len(frames) <= max_frames
            or any(not isinstance(path, str) or not path for path in frames)):
        raise ValueError("Supply either image or an ordered frames list within --max-video-frames")
    return torch.stack([load_image(root / path, size) for path in frames])


def train(args, model, tokenizer, meta):
    if args.output_dir.resolve() == args.source_dir.resolve():
        raise ValueError("Use a separate output directory for image SFT")
    if args.epochs < 1 or not 0 < args.lr < math.inf:
        raise ValueError("epochs and learning rate must be positive")
    if model.vision is None:
        model.config = replace(model.config, vision_image_size=args.image_size or 64,
                               vision_patch_size=args.patch_size or 16)
        bind_model_config(model.config)
        model.vision = VisionEncoder(model.config).to(model.get_device())
        model.vision.reset_parameters()
    elif ((args.image_size is not None and args.image_size != model.vision.size)
          or (args.patch_size is not None and args.patch_size != model.vision.patch_size)):
        raise ValueError("The requested image geometry differs from the checkpoint")
    if args.freeze_text:
        model.requires_grad_(False)
        model.vision.requires_grad_(True)
    if args.freeze_text:
        optimizer = torch.optim.AdamW(model.vision.parameters(), lr=args.lr)
    else:
        from nanochat.training_routes.mixed_optimizer import mixed_optimizer
        optimizer = mixed_optimizer(model, lr=args.lr)
    capacity = model.context_policy.runtime_max_len
    step = 0
    digest = hashlib.sha256()
    for epoch in range(args.epochs):
        with args.data.open(encoding="utf-8") as stream:
            for line in filter(str.strip, stream):
                row = json.loads(line)
                frames = len(row["frames"]) if isinstance(row.get("frames"), list) else 1
                if frames > args.max_video_frames:
                    raise ValueError("Frame sequence exceeds --max-video-frames")
                inputs, targets = training_pair(tokenizer, row["prompt"], row["response"],
                                                frames * model.vision.patch_count)
                if len(inputs) > capacity:
                    raise ValueError(f"Image example exceeds the {capacity}-token context")
                pixels = read_visual(row, args.data.parent, model.vision.size, args.max_video_frames)
                if epoch == 0:
                    digest.update(line.encode("utf-8"))
                    digest.update(pixels.contiguous().numpy().tobytes())
                device = model.get_device()
                ids = torch.tensor([inputs], device=device)
                labels = torch.tensor([targets], device=device)
                optimizer.zero_grad(set_to_none=True)
                loss = model(ids, labels, images=pixels.unsqueeze(0).to(device))
                if not torch.isfinite(loss):
                    raise ValueError(f"Non-finite image SFT loss before step {step + 1}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                if model.config.experts:
                    # Visual gradients still cross the router when text weights are frozen.
                    finish_routing(model, discard=args.freeze_text)
                step += 1
                print(json.dumps({"step": step, "loss": loss.item()}), flush=True)
        if step == 0:
            raise ValueError("The image training set is empty")
    fields = {k: meta[k] for k in ("precision_policy", "context_policy", "chat_protocol") if k in meta}
    fields.update(bind_model_config(model.config), step=step, vision_parent=meta["checkpoint_id"],
                  vision_data_sha256=digest.hexdigest(), vision_freeze_text=args.freeze_text,
                  vision_max_frames=args.max_video_frames)
    save_checkpoint(args.output_dir, step, model.state_dict(), None, fields, tokenizer=tokenizer)


def generate(args, model, tokenizer):
    if model.vision is None:
        raise ValueError("The checkpoint has no image encoder")
    if args.frame:
        visual = read_visual({"frames": args.frame}, Path("."), model.vision.size, args.max_video_frames)
    else:
        visual = load_image(args.image, model.vision.size).unsqueeze(0)
    tokens = image_prompt(tokenizer.render_next_turn(args.prompt), tokenizer, len(visual) * model.vision.patch_count)
    visual = visual.unsqueeze(0).to(model.get_device())
    engine = Engine(model, tokenizer)
    response = AssistantResponseParser(tokenizer, enable_tools=False, stream=False, answer_mode="chat")
    for step in engine.generate_steps(tokens, max_tokens=args.max_new_tokens, temperature=0,
                                      enable_tools=False, images=visual):
        response.feed(step)
    response.close()
    print(response.response.content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--source-step", type=int, required=True)
    parser.add_argument("--device", default="cpu")
    commands = parser.add_subparsers(dest="mode", required=True)
    sft = commands.add_parser("train")
    sft.add_argument("--output-dir", type=Path, required=True)
    sft.add_argument("--data", type=Path, required=True, help="JSONL with image, prompt and response fields")
    sft.add_argument("--image-size", type=int)
    sft.add_argument("--patch-size", type=int)
    sft.add_argument("--epochs", type=int, default=1)
    sft.add_argument("--lr", type=float, default=1e-4)
    sft.add_argument("--freeze-text", action="store_true")
    sft.add_argument("--max-video-frames", type=int, default=1,
                     help="Enable training with ordered video frames by setting a value above one")
    chat = commands.add_parser("generate")
    visual = chat.add_mutually_exclusive_group(required=True)
    visual.add_argument("--image", type=Path)
    visual.add_argument("--frame", action="append", help="Repeat in chronological order for video")
    chat.add_argument("--max-video-frames", type=int, default=1)
    chat.add_argument("--prompt", required=True)
    chat.add_argument("--max-new-tokens", type=int, default=128)
    args = parser.parse_args()
    if args.max_video_frames < 1:
        parser.error("--max-video-frames must be positive")
    if args.mode == "train" and any(size is not None and size < 1 for size in (args.image_size, args.patch_size)):
        parser.error("image and patch sizes must be positive")
    phase = "train" if args.mode == "train" else "eval"
    model, tokenizer, meta = build_model(args.source_dir, args.source_step, torch.device(args.device), phase)
    if not hasattr(model, "vision"):
        parser.error("An image command requires a native nanochat model")
    if args.mode == "train":
        train(args, model, tokenizer, meta)
    else:
        generate(args, model, tokenizer)


if __name__ == "__main__":
    main()
