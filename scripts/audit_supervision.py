"""Explicit offline token audit using the same renderer, packer and worker as SFT."""
import argparse
import json
from pathlib import Path

from nanochat.chat_protocol import render_complete_supervised_prefix, render_supervised_conversation
from nanochat.local_recipe import _source
from nanochat.prefetch_worker import Supervised, arrays
from nanochat.supervised_loss import REGION_NAMES, resolve_region_weights, valid_region_ids
from nanochat.tokenizer import get_tokenizer
from scripts.chat_sft_core import ConversationPacker


def roles(tok, ids, regions):
    markers = {tok.encode_special(f"<|{role}_{side}|>"): (role, side)
               for role in ("user", "assistant", "python", "output") for side in ("start", "end")}
    role = "bos"
    result = []
    for i, (token, region) in enumerate(zip(ids, regions)):
        marker, side = markers.get(token, (None, None))
        if side == "start":
            role = marker
            if role == "user" and ((i and ids[i-1] == token) or ids[i+1:i+2] == [token]):
                role = "system"
        name = REGION_NAMES[region]
        ignored = role in ("user", "system", "bos", "output") or (marker, side) == ("assistant", "start")
        if ignored != (name == "ignore") or (
                (name == "tool_call") != (role == "python")) or (
                (name == "end") != ((marker, side) == ("assistant", "end"))):
            raise ValueError(f"role/region mismatch at {i}: {role}/{name}")
        if token == tok.get_bos_token_id() and i:
            raise ValueError("unexpected BOS")
        result.append(role)
        if marker in ("python", "output") and side == "end":
            role = "assistant"
    return result


def audit(data, tok, capacity, weights, detail=False):
    if type(capacity) is not int or capacity < 2:
        raise ValueError("audit capacity must include an input and a target")
    end = tok.encode_special("<|assistant_end|>")
    valid, metadata = [], []
    for i in range(len(data)):
        row = data[i]
        info = dict(sample_id=i, source_id="local")
        reason = "invalid_record"
        try:
            if not isinstance(row, dict):
                raise ValueError("expected a conversation object")
            info.update(sample_id=row.get("sample_id", i), source_id=row.get("source_id", "local"))
            rendered = render_complete_supervised_prefix(tok, row, capacity, end)
            if rendered is None:
                # Diagnose only rejected records. Keep the SFT admission decision unchanged.
                _, full_mask, _ = render_supervised_conversation(tok, row)
                if not any(full_mask):
                    reason = "zero_supervision"
                elif not any(full_mask[:capacity]):
                    reason = "prompt_too_long"
                else:
                    reason = "incomplete_reply"
                raise ValueError(f"{reason} at capacity {capacity}")
            ids, mask, regions, cut = rendered
            if len(ids) != len(mask) or not valid_region_ids(mask, regions):
                raise ValueError("inconsistent token, mask or region alignment")
            token_roles = roles(tok, ids, regions)
        except (KeyError, TypeError, ValueError) as exc:
            yield dict(info, error=str(exc), supervised_tokens=0, truncation_reason="rejected",
                       rejection_reason=reason)
            continue
        valid.append(rendered)
        metadata.append((info, token_roles, row["messages"]))
    if not valid:
        return
    packer = ConversationPacker(valid, lambda x: x, tok.get_bos_token_id(), capacity, 2)
    for packed in packer:
        x, y, docs, reg = arrays(Supervised(packed.rows, packed.masks, packed.document_ids, packed.region_ids))
        for r, row in enumerate(packed.document_ids):
            pos = 0
            while pos < capacity and row[pos] >= 0:
                doc = row[pos]
                index = packed.item_ids[doc]
                info, token_roles, raw = metadata[index]
                ids, mask, regions, cut = valid[index]
                stop = pos + len(ids)
                if (row[pos:stop] != [doc]*len(ids) or packed.rows[r][pos:stop] != ids or
                        packed.masks[r][pos:stop] != mask or packed.region_ids[r][pos:stop] != regions):
                    raise ValueError(f"packing mismatch for {info}")
                tokens = []
                for j, token in enumerate(ids):
                    col = pos + j
                    target = token if mask[j] else -1
                    if col and (y[r, col-1] != target or reg[r, col-1] != regions[j]):
                        raise ValueError(f"shift mismatch {info} token {j}")
                    if col < capacity-1 and (docs[r, col] != doc or x[r, col] != token):
                        raise ValueError(f"input mismatch {info} token {j}")
                    if detail:
                        tokens.append(dict(token_id=token, token_text=tok.decode([token]),
                                           token_bytes_hex=tok.decode_single_token_bytes(token).hex(),
                                           role=token_roles[j], region=REGION_NAMES[regions[j]], loss_mask=mask[j],
                                           target_id=target, target_column=col-1 if col else None,
                                           loss_weight=weights[regions[j]]))
                summary = dict(info, supervised_tokens=sum(mask), ignored_tokens=len(ids)-sum(mask),
                               supervision_ratio=sum(mask)/len(ids), cropped_tokens=cut,
                               truncation_reason="complete_reply_prefix" if cut else None)
                if detail:
                    summary.update(messages=raw, tokens=tokens)
                yield summary
                pos = stop
            if (any(v != -1 for v in row[pos:]) or any(packed.masks[r][pos:]) or
                    any(packed.region_ids[r][pos:]) or (y[r, max(0, pos-1):] != -1).any()):
                raise ValueError("supervised padding")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["lccc", "jsonl", "verifiable", "reasoning"])
    parser.add_argument("path")
    parser.add_argument("output", type=Path)
    parser.add_argument("--capacity", type=int, default=2049)
    parser.add_argument("--limit", type=int, default=128)
    parser.add_argument("--detail", action="store_true")
    parser.add_argument("--weight", action="append", default=[])
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("positive limit required")
    source = _source(vars(args), "train")
    weights = resolve_region_weights("token_weighted", overrides=args.weight)
    data = [source[i] for i in range(min(args.limit, len(source)))]
    errors = 0
    with args.output.open("x", encoding="utf-8") as f:
        for i, row in enumerate(audit(data, get_tokenizer(), args.capacity, weights, args.detail)):
            errors += "error" in row
            print(json.dumps(row, ensure_ascii=False), file=f)
            if i < 8:
                print(row["sample_id"], row.get("error") or
                      f"{row['supervised_tokens']} supervised ({row['supervision_ratio']:.1%})")
    raise SystemExit(int(errors > 0))
