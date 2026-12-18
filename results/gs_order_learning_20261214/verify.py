"""Reconcile saved arrays with scalar reports. Run after all three evaluations."""
import csv,hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image
root=Path(__file__).resolve().parent
u=root/'union'
def read(p):
    with open(p,encoding='utf8') as f:return list(csv.DictReader(f))
assert all(hashlib.sha256(Path(f).read_bytes()).hexdigest()==digest for f,digest in json.loads((root/'checkpoints.json').read_text()).values())
assert len(list((root/'cache').glob('*/*_label.npz')))==264
for folder in [root,u]:
    scores=read(folder/'per_image.csv')
    assert len(scores)==136*4
    table=read(folder/'metrics.csv')
    for row in table:
        if row['group'] not in ['holdout','area2','area3','new2','new3']:continue
        selected=[r for r in scores if r['split']==row['group'] and r['arm']==row['arm']]
        for k in ['pos','neg','TP','FP','missing']:assert sum(int(r[k]) for r in selected)==int(row[k])
    assert len(read(folder/'seeds.csv'))==11*20
for group in ['holdout','area2','area3','new2','new3']:
    for p in (root/'scores'/group).glob('*.npy'):
        np.testing.assert_array_equal(np.load(p)[:2],np.load(u/'scores'/group/p.name)[:2])
pfix=read(root/'precision_fix.csv')
assert len(pfix)==2347
for p in (u/'pairs').glob('*.npz'):
    orig=np.load(root/'pairs'/p.name)
    fixed=np.load(p)
    n=int(fixed['n'])
    old=np.unpackbits(orig['packed'][2],axis=-1,count=n)
    new=np.unpackbits(fixed['packed'][2],axis=-1,count=n)
    np.testing.assert_array_equal(orig['seed'],fixed['seed'])
    assert (new>=old).all()
    for r in [r for r in pfix if r['sid']==p.stem]:
        j=int(r['index'])
        assert int(r['seed'])==fixed['seed'][j]
        assert int(r['new_order_pixels'])==int(r['new_changed_pixels_8bit'])==0
        assert np.flatnonzero(old[j]!=new[j]).tolist()==[int(i) for i in r['added_ids'].split()]
print('264 scenes, all checkpoint hashes, per-image counts and 2347 closure masks verified')
for mode,methods in [('trial',6),('confirm',7)]:
    folder=u/mode
    rows=read(folder/'per_image.csv')
    assert len(rows)==80*methods
    images=sorted(folder.glob('*.npz'))
    assert len(images)==80
    for p in images:
        records=[r for r in rows if r['sid']==p.stem]
        assert len(records)==methods
        with np.load(p) as d:final,h,masks,ids=[d[k] for k in ['final','height','masks','ids']]
        with np.load(root/'cache'/records[0]['area']/(p.stem+'_label.npz')) as l:
            gt=l['full'];valid=l['validfull']&(gt>=700)&(gt<=850)&(ids[0]>=0)
            psnr=-10*np.log10(np.mean((final.astype(float)-l['tar'][None])**2,axis=(1,2,3)))
            mae=np.abs(h[:,valid]-gt[valid]).mean(1)
        for j,r in enumerate(records):
            assert int(r['moved'])==masks[j].sum()
            np.testing.assert_allclose([mae[j],psnr[j]],[float(r['height_mae']),float(r['psnr'])],atol=1e-9)
            image=folder/(p.stem+'_'+r['method']+'.png')
            if image.exists():
                np.testing.assert_array_equal(np.array(Image.open(image)),np.rint(final[j].clip(0,1)*255).astype(np.uint8).transpose(1,2,0))
        if mode=='confirm':
            assert (masks[1:].sum(1)==(int(records[0]['candidates'])+4)//5).all()
    for row in read(folder/'summary.csv'):
        sel=[r for r in rows if r['method']==row['method'] and r['area'] in [row['area'],'extra2' if row['area']=='both' else '', 'extra3' if row['area']=='both' else '','new2' if row['area']=='both' else '','new3' if row['area']=='both' else '']]
        assert len(sel)==int(row['images'])
        for k in ['spoiled','better','worse','moved','correct','valid']:assert int(row[k])==sum(int(r[k]) for r in sel)
        for k in ['height_mae','psnr']:np.testing.assert_allclose(float(row[k]),np.mean([float(r[k]) for r in sel]),atol=1e-10)
    print(mode,len(rows),'outputs checked',len(list(folder.glob('*.png'))),'PNGs, max original render residual',max(float(r['check_max']) for r in rows))
print('PASS')
