"""Run from the pinned nanochat root. Offline native integration test. Temporary files deleted."""
import json, sys, subprocess, tempfile, os, platform, re
from pathlib import Path

lab=Path(__file__).resolve().parents[1]
root=Path.cwd()
if not (root/'nanochat'/'gpt.py').is_file():
    raise SystemExit('Run from the pinned nanochat root')
sys.path[:0]=[str(root),str(root/'tests')]
os.environ.update(NANOCHAT_OFFLINE="1",NANOCHAT_DTYPE='float32',WANDB_MODE='disabled',TORCH_COMPILE_DISABLE='1',
                  TORCHDYNAMO_DISABLE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUTF8='1')
import torch
from test_checkpoint_manager import make_tokenizer
from nanochat.gpt import GPT,GPTConfig
from nanochat.model_config import bind_model_config
from nanochat.checkpoint_manager import save_checkpoint
from nanochat.training_routes.encoding import encode_row
from nanochat.training_routes.admission import parse_training_row

def call(*args):
    res=subprocess.run([sys.executable,'-B',*map(str,args)],encoding='utf8',capture_output=True)
    if res.returncode:
        sys.stderr.write(res.stdout+res.stderr)
        raise RuntimeError('child process failed')
    return res.stdout.strip()

def main():
    torch.set_num_threads(1)
    torch.manual_seed(123)
    tok=make_tokenizer()
    cfg=GPTConfig(sequence_len=4096,vocab_size=tok.get_vocab_size(),n_layer=1,n_head=2,n_kv_head=1,n_embd=32,compute_dtype='float32')
    net=GPT(cfg);net.init_weights()
    report={'python':platform.python_version(),'torch':str(torch.__version__),'device':'cpu',
            'description':'Single layer d=32, byte-level test tokenizer, random weights. Interface tests only.',
            'tests':{},'paths':{},'training':{}}
    for folder in ['writing','agent','control','induction','compare']:
        r=subprocess.run([sys.executable,'-B','-m','unittest','discover','-s',str(lab/folder)],capture_output=True,encoding='utf8')
        if r.returncode: raise RuntimeError(r.stdout+r.stderr)
        report['tests'][folder]=int(re.search(r'Ran (\d+) tests?',r.stderr).group(1))
        if not report['tests'][folder]:raise RuntimeError(folder)
    with tempfile.TemporaryDirectory() as d:
        temp=Path(d)
        src=temp/'seed'
        save_checkpoint(src,0,net.state_dict(),None,bind_model_config(cfg),tokenizer=tok)
        for label,mode,train,dev in (
            ('write','distill','writing/sft.jsonl','smoke/dev_sft.jsonl'),
            ('prefer','dpo','writing/preference.jsonl','smoke/dev_dpo.jsonl'),
            ('requirements','distill','agent/examples/sft.jsonl','smoke/dev_sft.jsonl'),
            ('induction','distill','induction/sample/train.jsonl','induction/sample/validation.jsonl')):
            for f in (train,dev):
                counts=[]
                for line in (lab/f).read_text(encoding='utf8').splitlines():
                    if line.strip():
                        pair,=encode_row(parse_training_row(line),mode,tok,4096)
                        counts.append(max(len(x) for x,y in pair))
                report['paths'][f]={'rows':len(counts),'max_input_tokens':max(counts)}
            dpo=mode=='dpo'
            o=call('-m','scripts.chat_dpo' if dpo else 'scripts.distill_train',
                   '--source-dir',temp/'write' if dpo else src,'--source-step',2 if dpo else 0,
                   '--output-dir',temp/label,'--train',lab/train,'--validation',lab/dev,
                   '--steps',2,'--device','cpu','--optimizer','cpu-adamw','--cuda-graph','off')
            if not (temp/label/'meta_000002.json').exists():raise RuntimeError(label)
            metrics={k:v for l in o.splitlines() if l.startswith(('{"before"', '{"after"')) for k,v in json.loads(l).items()}
            if set(metrics)!=set(['before','after']):raise RuntimeError(o)
            report['training'][label]=dict(steps=2,**metrics)
        adapter=temp/'ctrl.pt'
        args=['--source-dir',src,'--source-step',0]
        ctl=lab/'control/text_control.py'
        report['control']=json.loads(call(ctl,'fit',*args,'--adapter',adapter,'--steps',12).splitlines()[-1])
        out=json.loads(call(ctl,'answer',*args,'--adapter',adapter,'--level',1,'--tone','温和','--prompt','改写一封通知','--max-new',3).splitlines()[-1])
        report['control'].update(stop=out['stop'],roundtrip=True)
        agent=json.loads(call(lab/'agent/run_model.py',*args,'--case','conflict','--max-new',3))
        report['random_agent']={k:agent[k] for k in ['passed','reason']}
    print(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2))
    if len(sys.argv)==2:
        with open(sys.argv[1],'x',encoding='utf8') as f:
            json.dump(report,f,ensure_ascii=False,allow_nan=False,indent=2)
            f.write('\n')
if __name__=='__main__': main()
