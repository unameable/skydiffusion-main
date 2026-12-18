"""Verify files, field separation, dimensions and CRCs without scoring the model."""
import hashlib
import json
import zipfile
from pathlib import Path
from numpy.lib.format import read_magic,read_array_header_1_0

HERE=Path(__file__).resolve().parent
labels=dict(full=(96,192),validfull=(96,192),tar=(3,96,192))
features=set(('images K c2w target_K target_c2w target_hw centers params rgb scales '
              'pixel splat weights alpha z h inside bg orig curve signals').split())
report={}
audit=json.loads((HERE/'audit.json').read_bytes())
for group in ['next2','next3']:
    path=HERE/(group+'.json')
    assert audit['manifests'][group]['sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
    data=json.loads(path.read_bytes())['samples']
    folder=HERE/'cache'/group
    want={s['sample_id']+suffix+'.npz' for s in data for suffix in ('','_label')}
    assert len(want)==80 and {p.name for p in folder.glob('*.npz')}==want
    for filename in sorted(want):
        p=folder/filename
        with zipfile.ZipFile(p) as f:
            assert not f.testzip()
            fields={Path(v).stem for v in f.namelist()}
            if filename.endswith('_label.npz'):
                assert fields==set(labels)
                for k,hw in labels.items():
                    with f.open(k+'.npy') as stream:
                        assert read_magic(stream)==(1,0)
                        assert read_array_header_1_0(stream)[0]==hw
            else:
                assert features<=fields and not fields.intersection(labels)
        report[group+'/'+filename]=hashlib.sha256(p.read_bytes()).hexdigest()
    print(group,'40 observations and 40 separate reference archives checked')
content=json.dumps(report,indent=2,sort_keys=True).encode()+b'\n'
hashes=HERE/'cache_sha256.json'
if hashes.exists():
    assert hashes.read_bytes()==content
else:
    with hashes.open('xb') as f:
        f.write(content)
