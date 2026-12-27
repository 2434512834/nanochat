"""Common CPT, distillation and preference examples."""

from .admission import distill_messages, preference_trajectories, rlvr_messages


def hf_completion_prefix(tokenizer, history):
    """Use the same non-thinking assistant prefix as Qwen inference."""
    return tokenizer.apply_chat_template(
        history, tokenize=True, add_generation_prompt=True, enable_thinking=False,
    )


def _hf_reply(tokenizer, messages):
    prefix = hf_completion_prefix(tokenizer, messages[:-1])
    reply = tokenizer.encode(messages[-1]["content"], add_special_tokens=False)
    if not prefix or not reply or tokenizer.eos_token_id is None:
        raise ValueError("Expected a chat prefix, reply and EOS token")
    if set(reply).intersection(tokenizer.all_special_ids):
        raise ValueError("Unexpected control token in assistant reply")
    # Keep the complete template (including any prior assistant turns) out
    # of the loss. Train the final response and its terminator only.
    ids = prefix + reply + [tokenizer.eos_token_id]
    return ids, [0] * len(prefix) + [1] * (len(reply) + 1)


def encode_row(row, mode, tokenizer, limit, *, overlap=None, validation=False, stride_overlap=0):
    from .admission import validate_declared_split

    validate_declared_split(row, validation)
    if mode == "cpt":
        content = row["text"]
        if not isinstance(content, str) or not content.strip():
            raise ValueError("text must be a nonempty string")
        if hasattr(tokenizer, "get_bos_token_id"):
            bos = tokenizer.get_bos_token_id()
            tokens = tokenizer.encode(content)
        else:
            bos = tokenizer.bos_token_id
            if bos is None:
                # Qwen3's tokenizer leaves BOS unset. Its model starts at <|endoftext|>.
                bos = (tokenizer.convert_tokens_to_ids("<|endoftext|>")
                       if "<|endoftext|>" in tokenizer.all_special_tokens else tokenizer.eos_token_id)
            if bos is None:
                raise ValueError("CPT requires a document boundary token")
            tokens = tokenizer.encode(content, add_special_tokens=False)
        if overlap is not None:
            overlap.check(tokens, validation)
        if not tokens:
            raise ValueError("text produced no tokens")
        if not 0 <= stride_overlap < limit:
            raise ValueError("Expected overlap smaller than the context window")
        start = 0
        while start < len(tokens):
            chunk = tokens[start:start + limit]
            previous = bos if start == 0 else tokens[start - 1]
            labels = chunk if not start else [-100] * stride_overlap + chunk[stride_overlap:]
            yield (([previous] + chunk[:-1], labels),)
            if start + limit >= len(tokens):
                break
            start += limit - stride_overlap
        return

    trajectory = mode == "dpo" and isinstance(row.get("chosen"), list)
    if mode == "dpo":
        prompt = row["prompt"]
        if isinstance(prompt, str):
            prompt = [{"role": "user", "content": prompt}]
        if not isinstance(prompt, list) or not prompt or not isinstance(prompt[-1], dict) or prompt[-1].get("role") != "user":
            raise ValueError("prompt must be user text or messages ending with a user turn")
        if trajectory:
            if not hasattr(tokenizer, "render_conversation"):
                raise ValueError("Trajectory preferences require the native nanochat chat protocol")
            conversations = [{"messages": prompt + branch} for branch in preference_trajectories(row)]
        else:
            chosen, rejected = row["chosen"], row["rejected"]
            if any(not isinstance(reply, str) or not reply.strip() for reply in (chosen, rejected)) or chosen == rejected:
                raise ValueError("chosen and rejected must be distinct nonempty strings")
            conversations = [{"messages": prompt + [{"role": "assistant", "content": reply}]}
                             for reply in (chosen, rejected)]
    else:
        conversations = [{"messages": rlvr_messages(row) if mode == "rlvr" else distill_messages(row)}]

    example = []
    agent = "agent_metadata" in row
    stats = {}
    for conversation in conversations:
        native = hasattr(tokenizer, "render_conversation")
        if agent:
            from .agent_examples import agent_mask, attach_metadata, clean_messages
            if not native:
                raise ValueError("Agent trajectories require the native nanochat chat protocol")
            messages, skip = clean_messages(conversation["messages"], mode)
            conversation = {"messages": messages}
        if native:
            ids, mask = tokenizer.render_conversation(conversation)
        else:
            ids, mask = _hf_reply(tokenizer, conversation["messages"])
        if len(ids) - 1 > limit:
            raise ValueError(f"conversation exceeds {limit} input tokens")
        final_only = row.get("supervise_final_only", False)
        if type(final_only) is not bool or (final_only and (mode != "distill" or agent)):
            raise ValueError("supervise_final_only requires a plain distillation conversation")
        if native and (mode in ("dpo", "rlvr") or final_only):
            # The common prefix is never a target. For trajectories retain all
            # assistant actions after it, leaving observation labels masked.
            first = {"messages": conversation["messages"][:len(prompt)+1]} if trajectory else conversation
            begin = len(tokenizer.render_for_completion(first))
            mask = [0] * begin + mask[begin:]
        if agent:
            for key, value in agent_mask(tokenizer, messages, ids, mask, skip, mode).items():
                stats[key] = stats.get(key, 0) + value
        targets = [token if active else -100 for token, active in zip(ids[1:], mask[1:])]
        if not any(token != -100 for token in targets):
            raise ValueError("conversation has no supervised tokens")
        example.append((ids[:-1], targets))
    if mode == "dpo" and example[0] == example[1]:
        raise ValueError("chosen and rejected tokenize identically")
    if "safety_metadata" in row:
        from .agent_examples import attach_metadata
        if agent or row.get("split") != ("validation" if validation else "train"):
            raise ValueError("Invalid safety partition or mixed protocols")
        yield attach_metadata({"agent_metadata": row["safety_metadata"]}, example, stats)
        return
    yield attach_metadata(row, example, stats) if agent else tuple(example)
