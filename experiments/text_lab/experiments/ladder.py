"""Six size proposals for configuration and counting. No allocations of training weights."""
import contextlib,csv,io,sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from nanochat.gpt import GPT,GPTConfig
from nanochat.model_config import bind_model_config
from experiments.text_lab.experiments.refinement import RefinedGPT
import torch
w=csv.writer(sys.stdout,lineterminator="\n")
w.writerow(["recipe","layers","width","q","kv","ffn","vocab","sequence","all_params",
            "without_input_and_output_tables","kv_bytes_per_token","delta_refine_once","delta_refine_pct"])
for l,d,q,k,h in [(6,768,12,2,2048),(12,1024,16,4,2816),(24,1536,12,4,4096),
                  (32,2048,16,4,5504),(36,3072,24,4,8192),(48,4096,32,4,11008)]:
    def build(refine):
        cfg=GPTConfig(sequence_len=12288,n_layer=l,n_embd=d,n_head=q,n_kv_head=k,ffn_hidden_dim=h,
             ffn_activation='swiglu',vocab_size=13000,compute_dtype='bfloat16',embedding_precision='C',
             depth_init="legacy")
        bind_model_config(cfg)
        with torch.device('meta'), contextlib.redirect_stdout(io.StringIO()):
            return RefinedGPT(cfg, ffn_refine_dim=d//2) if refine else GPT(cfg)
    m=build(False)
    counts=m.num_scaling_params()
    base=counts['total']
    delta=build(True).num_scaling_params()['total']-base
    assert delta==l*d*d
    w.writerow(['d'+str(l),l,d,q,k,h,13000,12288,base,base-counts['wte']-counts['lm_head'],
                m.kv_bytes_per_token(),delta,round(100*delta/base,3)])
