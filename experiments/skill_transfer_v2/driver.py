import gc,sys
from pathlib import Path
from engine_v2 import *

def bind(root):
    files=[*sorted((root/"frozen").rglob("*.py")),root/"d32_formal.json",root/"tokenizer/tokenizer.json",
           root/"tokenizer/training_manifest.json",*sorted((root/"data").glob("*.jsonl"))]
    ids={str(p.relative_to(root)):digest(p) for p in files}
    for name in ("engine_v2.py","driver.py","corpus.py"):
        ids[name]=digest(Path(__file__).with_name(name))
    p=root/"input_manifest.json"
    if p.exists():assert ids==json.loads(p.read_text()),"input drift"
    else:save(p,ids)
    return digest(p)

if __name__=="__main__":
    root=Path(sys.argv[1])
    ident=bind(root)
    codec=Codec(root)
    data=rows(root/"data/train.jsonl")
    for seed in [73,127,211]:
        for name in sys.argv[2:] or "A0 A5 A7 A1 A2 A3 A4 A6".split():
            train(root/"main"/f"{name}-s{seed}",codec,data,ident,3072,seed,name)
            gc.collect()
