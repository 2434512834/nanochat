"""Compare eager and captured BF16 updates from the same initial state."""
import json
import torch
from scripts.bench_precision_training import build, update

torch.manual_seed(42026)
tokens=torch.randint(8192,(2,2049),device="cuda")
eager,eopt,_,_=build("bf16")
graphed,gopt,_,_=build("bf16")
for _ in range(10):
    update(eager,eopt,None,tokens,graph=True)
    update(graphed,gopt,None,tokens,graph=True)
graph=torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    gl=update(graphed,gopt,None,tokens,graph=True)
el=update(eager,eopt,None,tokens,graph=True)
torch.cuda.synchronize()
def compare():
    ea=list(eager.parameters()); ga=list(graphed.parameters())
    return dict(loss_eager=float(el),loss_graph=float(gl),
                max_param_abs=max((a-b).abs().max().item() for a,b in zip(ea,ga)),
                max_grad_abs=max((a.grad-b.grad).abs().max().item() for a,b in zip(ea,ga) if a.grad is not None and b.grad is not None))
rows=[dict(step=11,**compare())]
for i in range(40):
    el=update(eager,eopt,None,tokens,graph=True)
    graph.replay()
    torch.cuda.synchronize()
    if i in (0, 4, 9, 19, 29, 39):
        rows.append(dict(step=12+i,**compare()))
print(json.dumps(rows,indent=2))
