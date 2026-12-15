"""WSL isolated audit. Run with PYTHONPATH=. TORCH_COMPILE_DISABLE=1."""
import tempfile, time, json, hashlib, statistics, dataclasses, os
from pathlib import Path
import torch
import pyarrow as pa
import pyarrow.parquet as pq
from nanochat.gpt import GPT, GPTConfig
from nanochat.engine import KVCache, Engine
from nanochat.tokenizer import RustBPETokenizer
from nanochat.checkpoint_manager import save_checkpoint, load_checkpoint
from scripts.tok_train import main
from scripts.chat_sft_core import lr_multiplier

torch.manual_seed(1215)
tmp = tempfile.TemporaryDirectory()
root = Path(tmp.name)
r = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
         hashes={str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                 for folder in ("nanochat", "scripts") for p in Path(folder).glob("*.py")})
for split in ("train", "val"):
    (root/split).mkdir()
    pq.write_table(pa.table({"text":["  ", ""]}), root/split/"a.parquet")
try:
    main(["--dataset-path",str(root),"--output-dir",str(root/"empty"),"--vocab-size","13000"])
    r["empty_vocab"] = RustBPETokenizer.from_directory(root/"empty").get_vocab_size()
except SystemExit as e:
    r["empty_exit"] = e.code

def now():
    torch.cuda.synchronize()
    return time.perf_counter()

def timing(fn):
    values = []
    for _ in range(7):
        t = now()
        fn()
        values.append(1000*(now()-t))
    return statistics.median(values[2:])

text = "你好，世界！ 1234 🐱 Hello world.\n"
tok = RustBPETokenizer.train_from_iterator(iter([text]*32),512)
v = tok.get_vocab_size()
ids = tok.encode(text)
assert tok.decode(ids)==text and min(ids)>=0 and max(ids)<v
r.update(vocab=v, tokens=len(ids)*128, encode_ms=timing(lambda:tok.encode([text]*128)))
cfg = GPTConfig(sequence_len=512,n_layer=2,n_head=4,n_kv_head=2,n_embd=256,
                vocab_size=v,window_pattern="L",compute_dtype="bfloat16")
m = GPT(cfg).cuda()
m.init_weights()
m.configure_attention_backend("cuda","sdpa")
r["cfg"] = dataclasses.asdict(cfg)
r["zero"] = [g["lr"] for g in m.setup_optimizer(0,0,0,0,0).param_groups]
o = m.setup_optimizer(.008/32,.3/32,.02/32,.01,.5/32)
groups = o.param_groups
params = [p for g in groups for p in g["params"]]
assert len(set(params))==len(params)==sum(p.requires_grad for p in m.parameters())
r["epoch"] = [lr_multiplier(i/10,0,.5,0) for i in range(4)]
chat = {"messages":[{"role":"user","content":"你好"} ,{"role":"assistant","content":"世界！"}]}
seq, mask = tok.render_conversation(chat)
r["chat"] = [seq,mask]
torch.cuda.reset_peak_memory_stats()
@torch.inference_mode()
def evaluate():
    m.eval()
    result = {}
    for answer in ["你好", "1234"]:
        tokens, labels = tok.render_conversation({"messages":[chat["messages"][0],{"role":"assistant","content":answer}]})
        prefix = tokens[:labels.index(1)]
        z = torch.tensor(tokens, device="cuda")[None]
        y = z[:,1:].masked_fill(~torch.tensor(labels[1:],device="cuda").bool(),-1)
        acts = []
        hooks = [block.register_forward_hook(lambda mod, inp, out: acts.append(out.abs().max().item()))
                 for block in m.transformer.h]
        val = m(z[:,:-1],y).item()
        for hook in hooks:
            hook.remove()
        out,_,meta = Engine(m,tok).generate_batch(prefix,max_tokens=16,temperature=0,return_metadata=True)
        gen = out[0][len(prefix):]
        result[answer] = [val,acts,gen,meta[0]["finish_reason"],gen==tokens[len(prefix):-1]]
    m.train()
    return result

for phase in ("base","sft"):
    a,b = (ids,[1]*len(ids)) if phase=="base" else (seq,mask)
    def batch():
        z = torch.tensor((a*513)[:513],device="cuda")[None]
        valid = torch.tensor((b*513)[1:513],device="cuda").bool()
        return z[:,:-1],z[:,1:].masked_fill(~valid,-1)
    rows = r[phase] = []
    cpu,wall = time.process_time(),now()
    for i in range(8):
        mult = min((i+1)/2,1) if phase=="base" else .8*lr_multiplier(i/8,0,.5,0)
        for g in groups:
            g["lr"] = g["initial_lr"]*mult
            if phase=="sft":
                g["weight_decay"]=0.
        before = [p.detach().float().clone() for p in params]
        t = now()
        m.zero_grad(set_to_none=True)
        x,y = batch()
        u = now()
        loss = m(x,y)
        f = now()
        loss.backward()
        h = now()
        o.step()
        end = now()
        def norm(ps):
            return torch.stack([p.detach().float().norm() for p in ps]).norm().item()
        grad = norm([p.grad for p in params])
        delta = norm([p-q for p,q in zip(params,before)])
        assert torch.isfinite(torch.tensor([loss.item(),grad,delta])).all()
        rows.append(dict(loss=loss.item(),grad=grad,delta=delta,ratio=delta/norm(before),
                         lr=[g["lr"] for g in groups],wd=[g["weight_decay"] for g in groups],
                         ms=[1000*(j-k) for j,k in [(u,t),(f,u),(h,f),(end,h),(end,t)]]))
    r[phase+"_cpu"] = (time.process_time()-cpu)/(now()-wall)
    r[phase+"_ms"] = [statistics.median(c) for c in zip(*(row["ms"] for row in rows[2:]))]
    r[phase+"_eval"] = evaluate()
r["peak"] = torch.cuda.max_memory_allocated()
m.eval()
torch.cuda.reset_peak_memory_stats()
r["baseline"] = torch.cuda.memory_allocated()
with torch.inference_mode():
    engine = Engine(m,tok)
    prompt = x[0,:128].tolist()
    r["ttft"] = timing(lambda:engine.generate_batch(prompt,max_tokens=1,temperature=0))
    def cache():
        return KVCache(1,2,512,64,2,"cuda",m.compute_dtype)
    for n in [1,128,511]:
        k = cache()
        m(x[:,:n],kv_cache=k,logits_mode="last")
        z = m(x[:,n:n+1],kv_cache=k,logits_mode="last")
        ref = m(x[:,:n+1],logits_mode="last")
        r[str(n)] = [(z-ref).abs().max().item(),z.argmax().item()==ref.argmax().item()]
    r["logits"] = [ref.min().item(),ref.max().item()]
    r["prefill"] = timing(lambda:m(x[:,:128],kv_cache=cache(),logits_mode="last"))
    k = cache()
    m(x[:,:128],kv_cache=k,logits_mode="last")
    def decode(cached):
        for j in range(128,144):
            m(x[:,j:j+1] if cached else x[:,:j+1],kv_cache=k if cached else None,logits_mode="last")
    times = []
    for _ in range(7):
        k = cache()
        m(x[:,:128],kv_cache=k,logits_mode="last")
        t = now()
        decode(True)
        times.append(1000*(now()-t))
    r["decode16"] = statistics.median(times[2:])
    r["full16"] = timing(lambda:decode(False))
r["inference_with_optimizer"] = torch.cuda.max_memory_allocated()
steps = iter(range(7))
r["save"] = timing(lambda:save_checkpoint(root,next(steps),m.state_dict(),o.state_dict(),
                                          dict(model_config=r["cfg"]),tokenizer=tok))
r["load"] = timing(lambda:load_checkpoint(root,6,"cuda",True))
print("RESULT",json.dumps(r,allow_nan=False))
