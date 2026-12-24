"""Compare a fixed-template auxiliary training step with the generic API in patch 05."""
from evidence import train_step
from binding import torch, build, random, batch
from nanochat.training_routes.evidence import Link, evidence_loss

if __name__=="__main__":
    torch.set_num_threads(1)
    m=build('base',42)
    x,y=batch(random.Random(2501),8,False)
    labels=torch.full_like(x,-1)
    labels[:,-1]=y
    links=[]
    for r,row in enumerate(x.tolist()):
        for q,k in ((3,1),(7,5),(10,9)):
            links.append(Link(0,0,r,q,k,k+1))
        src=3 if row[1]==row[9] else 7
        links.append(Link(2,0,r,10,src,src+1))
    expected=train_step(m,x,y,"links",.5)
    expected.backward()
    grads={n:p.grad.clone() for n,p in m.named_parameters() if p.grad is not None}
    m.zero_grad(set_to_none=True)
    total,ce,alignment=evidence_loss(m,x,labels,links,weight=.5)
    total.backward()
    torch.testing.assert_close(total,expected,rtol=1e-5,atol=1e-6)
    for n,p in m.named_parameters():
        if p.grad is not None or n in grads:
            torch.testing.assert_close(p.grad,grads[n],rtol=1e-4,atol=1e-6)
    print("Forward and gradients agree on one CPU FP32 batch.",len(grads),"tensors.")
