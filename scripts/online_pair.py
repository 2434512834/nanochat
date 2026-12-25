"""Two fresh plain text completions ranked by a fixed source-model readout."""
import math

import torch

from scripts.reward_train import feature


@torch.no_grad()
def sample_reply(model, tok, prefix, limit, rng, reference=None, weight=None, *,
                 max_tokens=256, attempts=4):
    budget = min(max_tokens, limit - len(prefix))
    if budget < 2 or attempts < (2 if reference is not None else 1):
        raise ValueError("Insufficient online sampling budget for a terminated response or pair")
    stop = tok.encode_special("<|assistant_end|>")
    specials = {tok.encode_special(s) for s in tok.get_special_tokens()}
    choices = {}
    for _ in range(attempts):
        reply = []
        for token in model.generate(prefix, budget, temperature=0.9,
                                    seed=rng.randrange(2**31)):
            if token == stop:
                text = tok.decode(reply).strip()
                if text and "\ufffd" not in text and text not in choices:
                    seq = prefix + reply + [stop]
                    encoded = (seq[:-1], [-100] * (len(prefix)-1) + reply + [stop])
                    if reference is None:
                        return (encoded,)
                    score = (feature(reference, seq, len(prefix)) @ weight).item()
                    if not math.isfinite(score):
                        raise ValueError("Nonfinite ranking reward")
                    choices[text] = (score, encoded)
                break
            if token in specials:
                break
            reply.append(token)
        if len(choices) >= 2:
            ranked = sorted(choices.values(), key=lambda item: item[0])
            worst, best = ranked[0], ranked[-1]
            if best[0] > worst[0]:
                return best[1], worst[1]
    if reference is None:
        raise ValueError("No valid student completion for on-policy KD")
    raise ValueError("Online DPO needs two distinct, complete responses with unequal rewards")
