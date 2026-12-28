"""Short feasibility test of existing token calibration with local sources."""
from collections import Counter, defaultdict
import json
import random

import torch
from nanochat.training_routes.mixed_optimizer import mixed_optimizer
from torch.nn.functional import cross_entropy
import pyarrow.parquet as pq
from nanochat.gpt import GPT, GPTConfig
from nanochat.mix_calibration import calibrate_mixture, sampling_recipe, weighted_index_map
from .diagnose import RustBPETokenizer, BPE, LCCC, tasks


def main():
    tok = RustBPETokenizer.from_directory(BPE)
    sources = defaultdict(list)
    train = pq.ParquetFile(LCCC/"train/part-00000.parquet")
    for turns in next(train.iter_batches(batch_size=512, columns=["turns"]))["turns"].to_pylist():
        if len(turns)>=2 and turns[0].strip() and turns[1].strip():
            sources["lccc"].append([dict(role="user",content=turns[0]),dict(role="assistant",content=turns[1])])
        if len(sources["lccc"])==128:
            break
    for row in tasks.generate_split("train",128,42)[0]:
        sources[row["task"]].append(row["messages"])
    names=sorted(sources)
    assert len(names)==7 and all(len(sources[k])==128 for k in names)
    fingerprint=tasks.digest(sources)
    corpus=[[tok.render_conversation(dict(messages=m)) for m in sources[name]] for name in names]
    limit=max(len(ids) for records in corpus for ids,mask in records)
    assert limit<=512

    def updates(mapping):
        random.Random(42).shuffle(mapping)
        torch.manual_seed(42)
        cfg=GPTConfig(n_layer=2,n_head=4,n_kv_head=2,n_embd=128,sequence_len=limit,
                      vocab_size=tok.get_vocab_size(),compute_dtype="bfloat16",embedding_precision="C",
                      ffn_activation="swiglu",position=dict(mode="hprope",base=1000000,partial_rotary_factor=.5))
        model=GPT(cfg).cuda()
        model.init_weights()
        model.configure_attention_backend("cuda","sdpa")
        opt=mixed_optimizer(model, lr=.001)
        counts,exposures=Counter(),Counter()
        before=model.lm_head.weight.detach().clone()
        for offset in range(0,len(mapping),8):
            batch=mapping[offset:offset+8]
            width=max(len(corpus[k][j][0]) for k,j in batch)-1
            xs,ys=[],[]
            for k,j in batch:
                ids,mask=corpus[k][j]
                assert len(ids)==len(mask) and not mask[0] and any(mask)
                pad=width+1-len(ids)
                xs.append(ids[:-1]+[0]*pad)
                ys.append([t if m else -1 for t,m in zip(ids[1:],mask[1:])]+[-1]*pad)
            x,y=[torch.tensor(rows,device="cuda") for rows in (xs,ys)]
            opt.zero_grad(set_to_none=True)
            states=model(x,logits_mode="hidden")
            logits=model._project_logits(states[y!=-1])
            loss=cross_entropy(logits.float(),y[y!=-1])
            assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            for (k,j),labels in zip(batch,ys):
                counts[names[k]]+=sum(t!=-1 for t in labels)
                exposures[names[k]]+=1
        assert not torch.equal(before,model.lm_head.weight)
        print(json.dumps(dict(counts=counts,exposures=exposures,steps=(len(mapping)+7)//8,
                              unique=len(set(mapping)),max_repetition=max(Counter(mapping).values()),
                              max_share_error=max(abs(c/counts.total()-1/7) for c in counts.values()))))
        return counts

    actual=updates([(k,j) for k in range(7) for j in range(128)])
    result=calibrate_mixture(actual,{k:1 for k in names})
    recipe=sampling_recipe(result,field="task",source_fingerprint=fingerprint)
    mapping=weighted_index_map([128]*7,names,recipe,source_fingerprint=fingerprint)
    updates(mapping)


if __name__=="__main__":
    main()
