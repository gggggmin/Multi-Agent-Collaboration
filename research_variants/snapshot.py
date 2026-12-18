"""One-time immutable archives. Abort rather than replace any existing archive."""
from parallel import ROOT,NAMES
import hashlib,json,zipfile,shutil
import importlib.metadata as meta
def sha(data):
    return hashlib.sha256(data).hexdigest()
records={}
for name in NAMES:
    d=ROOT/name
    path=ROOT/(name+'.zip')
    if path.exists():raise FileExistsError(path)
    for f in ('使用说明.md','实验对比报告.md'):
        shutil.copy2(ROOT/f,d/f)
    deps=['stable-baselines3','numpy','torch','flask','playwright','gymnasium','pytest','scikit-learn','pandas']
    (d/'study/versions.txt').write_text(''.join(f'{dep}=={meta.version(dep)}\n' for dep in deps),encoding='utf8')
    files={}
    with zipfile.ZipFile(path,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for f in sorted(d.rglob('*')):
            if not f.is_file() or '__pycache__' in f.parts or '.pytest_cache' in f.parts:continue
            assert not f.is_symlink() and (not f.name.startswith('.env') or f.name=='.env.example')
            key=f.relative_to(ROOT).as_posix()
            data=f.read_bytes()
            files[key]=sha(data)
            z.writestr(key,data)
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None and set(z.namelist())==set(files)
        assert all(sha(z.read(k))==v for k,v in files.items())
    records[name]={'archive_sha256':sha(path.read_bytes()),'files':files}
    print(path.name,len(files),path.stat().st_size)
(ROOT/'SHA256.json').write_text(json.dumps(records,ensure_ascii=False,indent=1),encoding='utf8')
