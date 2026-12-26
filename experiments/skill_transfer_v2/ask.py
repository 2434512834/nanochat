"""Load a V2 weight with the frozen tokenizer and position hook. No targets accepted."""
from score import *

if __name__=="__main__":
    root=Path(sys.argv[1])
    job=(root/sys.argv[2]).resolve()
    assert job.is_relative_to(root.resolve())
    meta=json.loads((job/'plan.json').read_text())
    assert digest(job/'model.pt')==json.loads((job/'done.json').read_text())["sha256"]
    assert meta['identity'].startswith(bind(root))
    codec=Codec(root)
    net=model_for(codec,meta['flags'],meta['seed'])
    net.load_state_dict(torch.load(job/"model.pt",weights_only=True,map_location='cpu'))
    net.eval()
    assert sys.argv[3:]
    for q in sys.argv[3:]:
        answer,eos,ids=generate(net,codec,meta['flags'],[q],144)[0]
        print(json.dumps(dict(q=q,output=answer,eos=eos,ids=ids),ensure_ascii=False))
