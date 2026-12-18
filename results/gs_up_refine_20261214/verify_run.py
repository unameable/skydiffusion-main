"""Independent check of signed movement budgets, all image metrics and a fresh three-image replay."""
from run_fresh import *
from labels import truth
from frozen_bev import load_inputs,export_scene
from PIL import Image

def check():
    assert metadata()==json.loads(LOCK.read_bytes())
    with (OUT/'per_image.csv').open() as fp:
        records={(a['sid'],a['method']):a for a in csv.DictReader(fp)}
    cases=OUT/'cases'
    cases.mkdir(exist_ok=True)
    digest=json.loads((OUT/'predictions.json').read_bytes())
    count=0; peak=0.
    for group,p in scenes():
        path=OUT/'predictions'/p.name
        assert fingerprint(path)==digest[p.name]
        with np.load(path) as f:a={k:f[k] for k in f.files}
        d=scene(p)
        ids=a['ids'][a['chosen']]
        old=decide(d,a,'seven',threshold())
        chosen=ids[old[ids]>0]
        np.testing.assert_array_equal(chosen,a['up_up_ids'])
        accepted=a['up_votes'].sum(1)>=2
        check=np.column_stack([a['up_texture'],a['up_depth'],a['up_neighbor']])>0
        np.testing.assert_array_equal(a['up_votes'],check)
        ranking=sorted(range(len(chosen)),key=lambda j:-a['up_predicted'][j])
        gt,valid=truth(p)
        with np.load(p.with_name(p.stem+'_label.npz')) as f:tar=f['tar'].astype(float)
        for j,m in enumerate(METHODS):
            delta=np.minimum(old,0)
            if j==0:delta[:]=0
            if j==1:delta=old
            if j==3:delta[chosen[accepted]]=old[chosen[accepted]]
            if j==4:
                take=chosen[ranking[:sum(accepted)]]
                delta[take]=old[take]
            np.testing.assert_array_equal(delta,a['delta'][j])
            r=render(d,delta)
            ix=a['index'][j]
            np.testing.assert_array_equal(r['height'],a['height'][ix])
            y=fuse(d,r['rgb'])
            peak=max(peak,float(abs(y-a['final'][ix]).max()))
            ok=valid & (r['ids'].ravel()>=0)
            err=abs(r['height'].ravel()[ok]-gt[ok])
            if j==0:ref=err
            metrics=records[p.stem,m]
            assert int(metrics['spoiled'])==int(((ref<=1.5625)&(err>1.5625)).sum())
            assert int(metrics['better'])==int((err<ref-1e-6).sum())
            assert int(metrics['worse'])==int((err>ref+1e-6).sum())
            np.testing.assert_allclose(float(metrics['mae']),err.mean(),atol=1e-9,rtol=0)
            np.testing.assert_allclose(float(metrics['psnr']),-10*np.log10(np.mean((tar-y)**2)),atol=1e-6,rtol=0)
            count+=1
            if p.stem in ('area2_2474','area3_2391'):
                png(cases/(p.stem+'_'+m+'.png'), y)
                with Image.open(cases/(p.stem+'_'+m+'.png')) as im:
                    np.testing.assert_array_equal(np.array(im),np.clip(y*255,0,255).round().astype('uint8').transpose(1,2,0))
    assert count==400 and peak<1e-5
    print('PASS',count,'renders, metrics and 10 case PNGs, max RGB difference',peak,flush=True)
    return peak


def replay():
    name='area3_2391'
    manifest=HERE/'fresh/next3.json'
    i=[s['sample_id'] for s in json.loads(manifest.read_bytes())['samples']].index(name)
    sample=export_scene(load_inputs(i,manifest))
    dest=HERE/'example'
    if not dest.exists():infer(sample,dest)
    with np.load(dest/'output.npz') as result,np.load(OUT/'predictions'/(name+'.npz')) as old:
        assert np.array_equal(result['delta'],old['delta'][3])
        diff=np.abs(result['final']-old['final'][old['index'][3]])
        print('Source replay',name,'max difference',diff.max(),'mean',diff.mean(),flush=True)
        return dict(id=name,maximum=float(diff.max()),mean=float(diff.mean()))
if __name__=='__main__':
    result=dict(check=check(),example=replay())
    (OUT/'verified.json').write_text(json.dumps(result,indent=2))
