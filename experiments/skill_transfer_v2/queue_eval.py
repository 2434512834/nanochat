import time
from score import *
root=Path(sys.argv[1])
ident=bind(root)
codec=Codec(root)
pending=[root/'main'/f'A{a}-s{s}' for s in [73,127,211] for a in [0,5,7,1,2,3,4,6]]
while pending:
    waiting=[]
    for folder in pending:
        if not (folder/'done.json').exists():
            waiting.append(folder)
            continue
        assert json.loads((folder/'plan.json').read_text())['identity']==ident
        bench(root,codec,folder)
        gc.collect()
    if not waiting:break
    if len(waiting)==len(pending):
        if (root/"logs/main1.exit").exists():raise RuntimeError(waiting)
        time.sleep(5)
    pending=waiting
