"""Linux-only isolated function tests. A missing sandbox is a configuration error."""
import functools
import json
import subprocess

COMMAND = ["/usr/bin/bwrap", "--unshare-all", "--unshare-user", "--disable-userns", "--new-session",
           "--die-with-parent", "--clearenv", "--cap-drop", "ALL", "--ro-bind", "/usr", "/usr",
           "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64", "--chdir", "/",
           "/usr/bin/prlimit", "--cpu=1", "--as=134217728", "--nproc=1", "--fsize=0", "--nofile=16",
           "--core=0", "--", "/usr/bin/python3", "-I", "-S", "-B", "-c"]

RUNNER = """
import ast, json, sys
source, name, args = json.load(sys.stdin)
tree = ast.parse(source)
if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef) or tree.body[0].name != name:
    sys.exit(2)
allowed = {f.__name__: f for f in (abs, all, any, bool, dict, enumerate, float, int, len, list,
           max, min, range, reversed, round, set, sorted, str, sum, tuple, zip)}
for n in ast.walk(tree):
    if isinstance(n, (ast.Import, ast.ImportFrom, ast.Attribute, ast.ClassDef, ast.Global, ast.Nonlocal)):
        sys.exit(2)
    if isinstance(n, ast.Name) and n.id.startswith('_'):
        sys.exit(2)
    if isinstance(n, ast.Call) and (not isinstance(n.func, ast.Name) or n.func.id not in allowed.keys() | {name}):
        sys.exit(2)
scope = {'__builtins__': allowed}
exec(compile(tree, '<submission>', 'exec'), scope)
out = json.dumps(scope[name](*args), allow_nan=False)
if len(out) > 16384:
    sys.exit(2)
print(out)
"""


@functools.lru_cache(maxsize=1)
def check_runtime():
    subprocess.run(COMMAND + ["print(1)"], check=True, timeout=5, stdin=subprocess.DEVNULL,
                   stdout=subprocess.DEVNULL)


def passes(source, env):
    check_runtime()
    if len(source) > 8192:
        return False
    for test in env["tests"]:
        result = subprocess.run(COMMAND + [RUNNER], text=True, timeout=3,
                                input=json.dumps([source, env["function"], test["args"]]),
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        if result.returncode or json.dumps(json.loads(result.stdout), sort_keys=True) != json.dumps(test["expected"], sort_keys=True):
            return False
    return bool(env["tests"])
