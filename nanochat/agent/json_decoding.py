"""Optional JSON object prefix constraint. Never propose tool names or values."""
import codecs
from functools import lru_cache


@lru_cache(maxsize=1)
def _grammar():
    # regex is also a dependency of tiktoken. Match bytes, not a succession
    # of decoded strings: a BPE token may stop part way through a character.
    import regex
    return regex.compile(rb"""
        (?(DEFINE)
          (?P<ws>[\x20\t\r\n]*)
          (?P<string>"(?:[^"\\\x00-\x1f]|\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4}))*")
          (?P<number>-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)
          (?P<value>(?&string)|(?&number)|true|false|null|(?&object)|(?&array))
          (?P<item>(?&string)(?&ws):(?&ws)(?&value)(?&ws))
          (?P<object>\{(?&ws)(?:(?&item)(?:,(?&ws)(?&item))*)?\})
          (?P<array>\[(?&ws)(?:(?&value)(?&ws)(?:,(?&ws)(?&value)(?&ws))*)?\])
        )
        (?&ws)(?&object)(?&ws)
    """, regex.VERBOSE)


def json_prefix(raw: bytes) -> bool:
    try:
        codecs.utf_8_decode(raw, "strict", False)
    except UnicodeDecodeError:
        return False
    return _grammar().fullmatch(raw, partial=True) is not None


class ObjectDecoder:
    """Apply a grammar to real logits. The runtime still checks the complete action."""

    def __init__(self, tokenizer):
        special = {tokenizer.encode_special(name) for name in tokenizer.get_special_tokens()}
        self.stop = tokenizer.encode_special("<|assistant_end|>")
        self.pieces = {i: tokenizer.decode_single_token_bytes(i)
                       for i in range(tokenizer.get_vocab_size()) if i not in special}

    def generate(self, model, prefix, budget, *, temperature, seed):
        import torch
        from nanochat.generation.sampling import sample_next_token

        model.context_policy.check_request(len(prefix), budget, model=model)
        device = model.get_device()
        rng = torch.Generator(device=device).manual_seed(seed) if temperature else None
        ids = torch.tensor([prefix], dtype=torch.long, device=device)
        raw = b""
        for _ in range(budget):
            logits = model.forward(ids, logits_mode="last")[:, -1, :]
            peak, best = logits[0].float().max(dim=0)
            if not torch.isfinite(peak):
                raise ValueError("Invalid model logits before JSON constraint")
            if _grammar().fullmatch(raw):
                if not torch.isfinite(logits[0, self.stop]):
                    raise ValueError("Invalid model logits after JSON constraint")
                yield self.stop
                break
            if not temperature:
                candidate = best.item()
                token = candidate
                if candidate not in self.pieces or not json_prefix(raw + self.pieces[candidate]):
                    # Only rank the vocabulary when the greedy candidate is disallowed.
                    order = logits[0].float().argsort(descending=True, stable=True).tolist()
                    token = next((i for i in order if i != candidate and i in self.pieces
                                  and json_prefix(raw + self.pieces[i])), None)
                    if token is None:
                        raise ValueError("Tokenizer cannot continue the current JSON prefix")
                    if not torch.isfinite(logits[0, token]):
                        raise ValueError("Invalid model logits after JSON constraint")
                choice = ids.new_tensor([[token]])
            else:
                allowed = [i for i, piece in self.pieces.items() if json_prefix(raw + piece)]
                if not allowed:
                    raise ValueError("Tokenizer cannot continue the current JSON prefix")
                keep = torch.tensor(allowed, device=device, dtype=torch.long)
                choice = keep[sample_next_token(logits.index_select(1, keep), rng, temperature=temperature)]
                token = choice.item()
            yield token
            raw += self.pieces[token]
            ids = torch.cat((ids, choice), dim=1)
