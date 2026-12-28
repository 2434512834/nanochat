"""Controlled miniature task. Train the native GPT and the adapter together from scratch."""
from pathlib import Path
import argparse, json, sys
sys.path.insert(0, str(Path.cwd()))
import torch
import torch.nn.functional as F
from nanochat.gpt import GPT, GPTConfig
from text_control import Control

SUBJECTS = '奶奶 爷爷 姐姐 妹妹 妈妈 爸爸 弟弟 哥哥'.split()
OBJECTS = '葡萄 苹果 西瓜 草莓 甜瓜 梨子 樱桃 桃子'.split()
PHRASES = ['自家院子里种的甜','自家种的甜','甜','']
ITEMS = []
for i,subject in enumerate(SUBJECTS):
    for j,fruit in enumerate(OBJECTS):
        answers = [subject+'最爱吃'+modifier+fruit+'。' for modifier in PHRASES]
        ITEMS.append((i,j,'改写'+answers[0]+'答',answers))
ALPHABET = sorted(set(''.join(s for _,_,q,ys in ITEMS for s in [q,*ys])))
def ids(s): return [ALPHABET.index(c)+1 for c in s]  # 0 = end of reply
MODES = ['blind','embed','linear','silu','confounded']
def split():
    # Two held-out objects per subject. Each fruit occurs with each level during full training.
    train, test = [], []
    for i,j,q,ys in ITEMS:
        for k,y in enumerate(ys):
            r=(ids(q),k,ids(y)+[0],i,j)
            (test if (j-i)%8 in (0,3) else train).append(r)
    return train,test

def run(mode, seed, steps):
    torch.manual_seed(seed)
    model=GPT(GPTConfig(sequence_len=48,n_layer=2,n_head=4,n_kv_head=2,n_embd=64,
                        ffn_activation='swiglu',ffn_hidden_dim=176,vocab_size=len(ALPHABET)+1,
                        compute_dtype='float32'))
    model.init_weights()
    model.configure_attention_backend('cpu','sdpa')
    ctrl=Control(64,32)
    # Do not use tone or classifiers. For embed, remove the entire projection pair.
    params=list(model.parameters())+list(ctrl.up.parameters())+list(ctrl.down.parameters())+list(ctrl.level.parameters())
    if mode=='embed':
        ctrl.level=torch.nn.Embedding(4,64)
        torch.nn.init.normal_(ctrl.level.weight,std=.1)
        params=list(model.parameters())+list(ctrl.level.parameters())
    opt=model.setup_optimizer(unembedding_lr=.003,embedding_lr=.003,matrix_lr=.003,
                              scalar_lr=.003,weight_decay=.01,adamw_weight_decay=.01)
    extra=params[len(list(model.parameters())):]
    if extra:
        opt.add_param_group(dict(kind='adamw',params=extra,lr=.003,initial_lr=.003,
                                 betas=(.9,.95),eps=1e-8,weight_decay=.01))
    def logits(x,levels):
        h=model(x,logits_mode='hidden')
        c=ctrl.level(levels if mode!='blind' else torch.zeros_like(levels))[:,None,:]
        if mode=='embed': return model._project_logits(h+c)
        a=ctrl.down(h)+c
        return model._project_logits(h+ctrl.up(a if mode=='linear' else F.silu(a)))
    train,test=split()
    # Same (subject,object) draw order, one repeated level per subject in this arm only.
    if mode=='confounded':
        train=[train[n-n%4+(r[3]%4)] for n,r in enumerate(train)]
    qlen=len(train[0][0])
    assert all(len(q)==qlen for q,*_ in train+test)
    length=qlen+max(len(y) for _,_,y,*_ in train)-1
    X=[]; Y=[]; K=[]
    for q,k,y,_,_ in train:
        pad=length-len(q)-len(y)+1
        X.append(q+y[:-1]+[0]*pad); K.append(k)
        Y.append(y+[-100]*pad)
    X,Y,K=map(torch.tensor,(X,Y,K))
    batch=torch.randint(len(X),(steps,24),generator=torch.Generator().manual_seed(seed+713))
    for indices in batch:
        opt.zero_grad(set_to_none=True)
        pred=logits(X[indices],K[indices])[:,qlen-1:]
        loss=F.cross_entropy(pred.flatten(0,1),Y[indices].flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
    model.eval()
    with torch.no_grad():
        x=torch.tensor([q for q,*_ in test])
        ctl=torch.tensor([k for _,k,*_ in test])
        for _ in range(max(len(y) for _,_,y,*_ in test)):
            token=logits(x,ctl)[:,-1].argmax(-1,keepdim=True)
            x=torch.cat([x,token],dim=1)
        correct=[]; subject_ok=[]; fruit_ok=[]; breakdown=[]
        for (_,k,y,i,j),generated in zip(test,x[:,qlen:].tolist()):
            g=generated[:generated.index(0)+1] if 0 in generated else generated
            s=''.join(ALPHABET[c-1] for c in g if c)
            correct.append(g==y)
            subject_ok.append(s.startswith(SUBJECTS[i]+'最爱吃'))
            fruit_ok.append(s.endswith(OBJECTS[j]+'。'))
        for k in range(4): breakdown.append(sum(correct[k::4]))
    return dict(mode=mode,seed=seed,steps=steps,n=len(correct),exact=sum(correct),by_level=breakdown,
        all_four=sum(all(correct[i:i+4]) for i in range(0,len(test),4)),subject_and_action=sum(subject_ok),
        fruit_at_end=sum(fruit_ok),unique_training_examples=len(set((i,j,k) for _,k,_,i,j in train)),
        trainable=sum(p.numel() for p in params))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--steps',type=int,default=320)
    p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33])
    p.add_argument('--modes',nargs='+',choices=MODES,default=MODES)
    args=p.parse_args()
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    with args.out.open('x',encoding='utf8') as out:
        for seed in args.seeds:
            for mode in args.modes:
                row=json.dumps(run(mode,seed,args.steps))
                print(row,flush=True);print(row,file=out,flush=True)
