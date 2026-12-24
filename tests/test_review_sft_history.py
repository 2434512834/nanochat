"""Two-turn SFT boundaries using the production region-aware renderer and packer."""

from functools import partial

import pytest

from nanochat.chat_protocol import render_complete_supervised_prefix
from nanochat.reasoning.protocol import REGION_IDS
from nanochat.tokenizer import RustBPETokenizer
from scripts.chat_sft_core import ConversationPacker


@pytest.mark.parametrize("boundary", ["exact", "missing_last_end", "missing_first_end"])
def test_sft_preserves_only_complete_turns_and_their_target_regions(boundary):
    tok = RustBPETokenizer.train_from_iterator(["蓝队两人，红队三人。\n" * 30], 275)
    first = [
        {"role": "user", "content": "蓝队两人，红队三人。总共几人？"},
        {"role": "assistant", "content": [
            {"type": "python", "text": "2+3"}, {"type": "python_output", "text": "5"},
            {"type": "text", "text": "五人"},
        ]},
    ]
    row = {"messages": first + [
        {"role": "user", "content": "哪一队人更多？"},
        {"role": "assistant", "content": [{"type": "final", "text": "红队"}]},
    ]}
    end = tok.encode_special("<|assistant_end|>")
    # Derive the budget independently of the SFT truncation path.
    history, _ = tok.render_conversation({"messages": first})
    full = tok.render_for_completion(row) + tok.encode("红队") + [end]
    capacity = {"exact": len(full), "missing_last_end": len(full) - 1,
                "missing_first_end": len(history) - 1}[boundary]
    render = partial(render_complete_supervised_prefix, tok, max_tokens=capacity, assistant_end=end)
    packer = ConversationPacker([row], render, tok.get_bos_token_id(), capacity, 1)
    if boundary == "missing_first_end":
        assert list(packer) == []
        assert packer.rejected == {"no_complete_reply": 1}
        assert packer.supervised_targets == 0
        return

    batch, = packer
    kept = full if boundary == "exact" else history
    assert batch.rows[0][:len(kept)] == kept
    assert packer.cropped_tokens == len(full) - len(kept)
    assert packer.padding_tokens == capacity - len(kept)
    call = [tok.encode_special("<|python_start|>"), *tok.encode("2+3"), tok.encode_special("<|python_end|>")]
    expected = [(token, REGION_IDS["tool_call"]) for token in call]
    expected += [(token, REGION_IDS["general"]) for token in tok.encode("五人")]
    expected.append((end, REGION_IDS["end"]))
    if boundary == "exact":
        expected += [(token, REGION_IDS["answer"]) for token in tok.encode("红队")]
        expected.append((end, REGION_IDS["end"]))
    targets = zip(batch.rows[0][1:], batch.masks[0][1:], batch.region_ids[0][1:], strict=True)
    assert [(token, region) for token, active, region in targets if active] == expected
    assert batch.item_target_counts == (len(expected),)
