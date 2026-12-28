"""Validate greedy MTP verification against full-prefix greedy generation."""
import json
from pathlib import Path
import random
import time

import torch
from nanochat.training_routes.mixed_optimizer import mixed_optimizer
from experiments.architecture_promotion import batches, OUT
from nanochat.gpt import GPT, GPTConfig


@torch.no_grad()
def decode(model, prompt, limit, *, perturb_draft=False, stop=None):
    ids = prompt.clone()
    accepted = proposed = 0
    while ids.size(1) < prompt.size(1) + limit:
        hidden = model(ids, logits_mode="hidden")
        first = model._project_logits(hidden[:, -1:]).argmax(-1)
        remaining = prompt.size(1) + limit - ids.size(1)
        if remaining == 1 or first.item()==stop:
            ids = torch.cat((ids,first),1)
            break
        teacher_ids = torch.cat((ids[:,1:],first),1)
        features = model.mtp_layer(hidden,model.transformer.wte(teacher_ids),
                                   torch.zeros_like(ids),model.cos[:,:ids.size(1)],model.sin[:,:ids.size(1)])
        draft = model._project_logits(features[:,-1:]).argmax(-1)
        if perturb_draft:
            draft = (draft+1)%model.config.vocab_size
        pair = torch.cat((ids,first,draft),1)
        next_ids = model(pair)[:,-2:].argmax(-1)
        proposed += 1
        ids = torch.cat((ids,first,next_ids[:,:1]),1)
        if next_ids[0,0].item()==stop:
            break
        if torch.equal(draft,next_ids[:,:1]):
            accepted += 1
            if remaining >= 3:
                ids = torch.cat((ids,next_ids[:,1:]),1)
                if next_ids[0,1].item()==stop:
                    break
    return ids[0,prompt.size(1):].tolist(), accepted, proposed


def main():
    torch.manual_seed(41)
    docs = sorted({json.loads(s)["text"] for s in Path("data/mid_reviewed/knowledge.jsonl").read_bytes().splitlines()})
    random.Random(2026).shuffle(docs)
    model = GPT(GPTConfig(sequence_len=64,vocab_size=256,n_layer=4,n_embd=64,n_head=4,n_kv_head=4,
                          compute_dtype="float32",mtp_attention=True)).cuda()
    model.init_weights()
    model.configure_attention_backend("cuda","sdpa")
    opt = mixed_optimizer(model, lr=.001)
    for b in batches(docs[480:],40,41):
        opt.zero_grad(set_to_none=True)
        loss = model(b[:,:-1],targets=b[:,1:],loss_reduction="sum",mtp_depth=2,mtp_bos=-2)/256
        loss.backward()
        opt.step()
    model.eval()
    prompts = batches(docs[:240],5,991)
    rows = []
    for i,b in enumerate(prompts):
        for p in b:
            prompt = p[:16].unsqueeze(0)
            torch.cuda.synchronize()
            start = time.perf_counter()
            reference = list(model.generate(prompt[0].tolist(),24,temperature=0))
            torch.cuda.synchronize()
            middle = time.perf_counter()
            output,accepted,proposed = decode(model,prompt,24)
            torch.cuda.synchronize()
            duration = time.perf_counter()-middle
            if output != reference:
                raise ValueError("MTP returned a different greedy sequence")
            if not i:
                rejected,a,n = decode(model,prompt,7,perturb_draft=True)
                stopped,_,_ = decode(model,prompt,5,stop=reference[0])
                if a==n or rejected!=reference[:7] or stopped!=reference[:1]:
                    raise ValueError("MTP rejected-draft or stop-token mismatch")
            if i:
                rows.append(dict(accepted=accepted,proposed=proposed,reference_seconds=middle-start,
                                 mtp_seconds=duration))
    (OUT/"mtp-decode.json").write_text(json.dumps(rows,indent=2))


if __name__=="__main__":
    main()
