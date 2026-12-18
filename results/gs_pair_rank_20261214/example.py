"""First training example where lowering helps, and first where keeping helps."""
from common import *
from audit_rgb import model,render,order_changes,rgb_changes,torch
from PIL import Image
@torch.no_grad()
def export(r,head,name):
    sid=r['sid']
    with np.load(here/'role/train'/(sid+'.npz')) as p:
        seed=int(r['seed']);j=np.flatnonzero(p['seed']==seed)[0];pixel=int(p['pix'][j])
        m=torch.as_tensor(np.unpackbits(p['packed'][2,j],count=int(p['n'])).astype(bool))
        lam=float(p['lam'])
    with np.load(old/'cache/train'/(sid+'.npz')) as d:
        C,P,rgb,T,K,bg=[torch.from_numpy(d[k]).double() for k in ['centers','params','rgb','target_c2w','target_K','bg']]
    with np.load(old/'cache/train'/(sid+'_label.npz')) as d:gt=float(d['full'].ravel()[pixel])
    origin=T[:3,3]
    args=rgb,T[:3,:3],origin,K,bg,False
    base=render(head,C,P,args)
    moved,par=C.clone(),P.clone()
    moved[m]=origin+lam*(C[m]-origin)
    size=(lam*base['z'][m]/(K[0,0]*K[1,1]).abs().sqrt()).clamp_min(head.voxel_size)
    par[m,3:6]=torch.atanh(P[m,3:6].tanh()+(lam*base['size'][m]/size).log()[:,None])
    other=render(head,moved,par,args)
    assert order_changes(base,other)==(0,0) and not rgb_changes(base['rgb'],other['rgb'])[0]
    dest=here/'examples'/name
    dest.mkdir(parents=True,exist_ok=True)
    digests=[]
    for label,d in zip(['original','lower'],[base,other]):
        img=(d['rgb'].clip(0,1)*255).round().byte().permute(1,2,0).numpy()
        out=dest/(label+'.png')
        Image.fromarray(img).save(out)
        digests.append(hashlib.sha256(out.read_bytes()).hexdigest())
    assert digests[0]==digests[1]
    h0=float(C[seed,2]);h1=float(moved[seed,2])
    np.testing.assert_allclose(abs(h0-gt)-abs(h1-gt),float(r['error_reduction']))
    np.savez_compressed(dest/'geometry.npz',ids=torch.where(m)[0].numpy(),xyz0=C[m].numpy(),
                        xyz1=moved[m].numpy(),scales0=base['scales'][m].numpy(),scales1=other['scales'][m].numpy())
    return dict(prefer=name,scene=sid,id=seed,pixel_xy=[pixel%192,pixel//192],count=int(m.sum()),lam=lam,
                gt=gt,original=h0,lower=h1,error_before=abs(h0-gt),error_after=abs(h1-gt),sha256=digests[0])
if __name__=='__main__':
    torch.set_num_threads(1);head=model()
    rows=read_rows('role/train_pairs_audit')
    cases=[export(next(r for r in rows if r['better']==v),head,n) for v,n in [('1','lower'),('0','stay')]]
    write_csv('examples/values',cases)
    print(cases)
