"""Log precision transitions at test boundaries without changing pytest expectations."""
import sys,torch,pytest
prior=None
def log(key):
    global prior
    x=(torch.get_float32_matmul_precision(),torch.backends.cuda.matmul.allow_tf32,
       torch.are_deterministic_algorithms_enabled(),torch.get_default_dtype())
    if x!=prior:
        print('precision transition',key,x,flush=True)
        prior=x
def pytest_runtest_setup(item):log('before '+item.nodeid)
def pytest_runtest_teardown(item):log('after '+item.nodeid)
if __name__=='__main__':
    log('entry')
    if sys.argv[1]=='high':
        torch.set_float32_matmul_precision("high")
    sys.exit(pytest.main(["-s","--tb=short","-q"]+sys.argv[2:],plugins=[sys.modules[__name__]]))
