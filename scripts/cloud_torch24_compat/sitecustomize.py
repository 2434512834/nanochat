import torch
if not hasattr(torch.nn.Module, 'register_load_state_dict_pre_hook'):
    def hook(self, fn): return self._register_load_state_dict_pre_hook(fn, with_module=True)
    torch.nn.Module.register_load_state_dict_pre_hook = hook
    original = torch.mm
    def mm(a,b,*,out_dtype=None,**kwargs):
        return original(a.to(out_dtype),b.to(out_dtype),**kwargs) if out_dtype is not None else original(a,b,**kwargs)
    torch.mm = mm
if torch.__version__.startswith('2.4.'):
    if not hasattr(torch.compiler, 'set_stance'):
        class _ForceEagerStance:
            def __init__(self, stance):
                if stance != 'force_eager':
                    raise ValueError('Only the strict eager stance is supported by this Torch 2.4 shim')
                import torch._dynamo
                self.previous = torch._dynamo.config.disable
                torch._dynamo.config.disable = True

            def __enter__(self):
                return self

            def __exit__(self, *_):
                torch._dynamo.config.disable = self.previous

        def _force_eager_stance(stance):
            return _ForceEagerStance(stance)
        torch.compiler.set_stance = _force_eager_stance
    import torch.nn.functional as F
    _original_sdpa = F.scaled_dot_product_attention
    def _sdpa_with_gqa(q, k, v, *args, enable_gqa=False, **kwargs):
        if enable_gqa and q.shape[-3] != k.shape[-3]:
            if q.shape[-3] % k.shape[-3] or k.shape[-3] != v.shape[-3]:
                raise ValueError('invalid GQA head ratio')
            ratio = q.shape[-3] // k.shape[-3]
            k = k.repeat_interleave(ratio, dim=-3)
            v = v.repeat_interleave(ratio, dim=-3)
        return _original_sdpa(q, k, v, *args, **kwargs)
    F.scaled_dot_product_attention = _sdpa_with_gqa
