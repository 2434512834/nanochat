"""Chunked SHA-256 for resuming the frozen runner on memory-constrained WSL."""
import hashlib,sys
from pathlib import Path
import engine_v2,driver,score,supplement,ladder

def chunked(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda:f.read(1024*256),b""):
            h.update(part)
    return h.hexdigest()

if __name__=="__main__":
    for m in [engine_v2,driver,score,supplement,ladder]:
        m.digest=chunked
    if sys.argv[2]=="ladder":ladder.run(Path(sys.argv[1]))
    else:supplement.run(Path(sys.argv[1]),sys.argv[2:])
