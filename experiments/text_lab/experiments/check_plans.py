"""Check all proposals on meta device without training or using a real tokenizer."""
from pathlib import Path
import sys, json, csv, contextlib, io
sys.path.insert(0,str(Path.cwd()))
from scripts.scaling_law import plan
from scripts.training_cli import base_parser
from scripts.model_scale import preview_model
from nanochat.model_config import bind_model_config,parse_model_config

root=Path(__file__).resolve().parents[1]
parser=base_parser()
writer=csv.writer(sys.stdout,lineterminator='\n')
writer.writerow(['plan','run','d','layers','assumed_vocab','parameters','effective_matmul_uses','est_train_flops_per_input_token'])
for name,n in [('architecture',9),('depth_init',9)]:
    spec=json.loads((root/'recipes'/(name+'.json')).read_text())
    jobs=list(plan(spec,True))
    assert len(jobs)==len(dict(jobs))==n
    for trial,options in jobs:
        a=parser.parse_args(options)
        assert a.independent_documents is True
        assert a.window_pattern == "L"
        with contextlib.redirect_stdout(io.StringIO()):
            m=preview_model(a,13000,'bfloat16')
        c=m.config
        assert c.n_embd==768 and c.n_head==12 and c.n_kv_head==2
        assert parse_model_config(bind_model_config(c),require_digest=True)==c
        params=m.num_scaling_params()['total']
        if trial.startswith('baseline'):
            base=params
        expected=0 if name=='depth_init' or trial.startswith('baseline') else 6*768**2
        assert params-base==expected
        writer.writerow([name,trial,c.n_embd,c.n_layer,c.vocab_size,params,m.num_matmul_params(),m.estimate_flops()])
