"""Local archives. The weights overlay and research archive share the same relative paths."""
from audit import *
from zipfile import ZipFile,ZIP_STORED,ZIP_DEFLATED
import shutil
root=Path(sys.argv[1])
source=Path(__file__).parent
summary=read(root/"summary.json")
weights=sorted([p for category in ('main','aux') for p in (root/category).glob('*/model.pt')])
assert len(weights)==len(summary["jobs"])==76
if sys.argv[2]=='weights':
    archive=root/"weights.zip"
    assert not archive.exists()
    with ZipFile(archive,'x',compression=ZIP_STORED) as z:
        for path in weights:
            for file in ('model.pt','plan.json','done.json'):
                p=path.parent/file
                z.write(p,p.relative_to(root))
    with ZipFile(archive) as z:
        for p in weights:
            reference=summary["jobs"][p.parent.name]["sha256"]
            assert hashlib.sha256(z.read(p.relative_to(root).as_posix())).hexdigest()==reference
    print('verified weights',len(weights),archive.stat().st_size)
else:
    archive=root/"research.zip"
    assert not archive.exists()
    files=[p for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ('.zip','.pt','.partial','.tmp') and p.name!='SHA256SUMS']
    files.extend((root/"tokenizer").glob("*.pt"))
    with ZipFile(archive,'x',compression=ZIP_DEFLATED,compresslevel=3) as z:
        for p in sorted(files):z.write(p,p.relative_to(root))
        for p in sorted(source.iterdir()):
            if p.is_file():z.write(p,'code/'+p.name)
    with ZipFile(archive) as z:assert z.testzip() is None
    print('verified research',archive.stat().st_size)
    (root/'SHA256SUMS').write_text(''.join(sha(root/k)+'  '+k+'\n' for k in ('weights.zip','research.zip','REPORT.md','compare.html','summary.json','runs.csv')))
