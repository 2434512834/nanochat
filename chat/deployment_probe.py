"""Shared numeric smoke check for native and quantized deployment loaders."""


def validate_prefill_decode(model, tokenizer):
    import torch

    from chat.engine import KVCache

    config = model.config
    device = model.get_device()
    can_decode = config.sequence_len > 1
    prefill_limit = min(16, config.sequence_len - int(can_decode))
    tokens = [tokenizer.get_bos_token_id(), *tokenizer.encode("NanoChat")][:prefill_limit]
    expected_pos = len(tokens) + int(can_decode)
    cache = KVCache(1, config.n_kv_head, expected_pos, config.n_embd // config.n_head,
                    config.n_layer, device, model.compute_dtype)
    with torch.inference_mode():
        logits = model(torch.tensor([tokens], device=device), kv_cache=cache)
        if not bool(logits.isfinite().all()) or cache.get_pos() != len(tokens):
            raise RuntimeError("Deployment prefill validation failed")
        if can_decode:
            decoded = model(logits[:, -1:].argmax(dim=-1), kv_cache=cache)
            if not bool(decoded.isfinite().all()) or cache.get_pos() != expected_pos:
                raise RuntimeError("Deployment cached decode validation failed")
    return can_decode
