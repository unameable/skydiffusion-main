"""Export the first audited training pair, without running the learned model again."""
from audit_rgb import HERE, model, render, order_changes, rgb_changes, torch, np
from PIL import Image
import hashlib, json

@torch.no_grad()
def export():
    sid='area1_3138'
    folder=HERE/'same_view_pair'
    folder.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    head=model()
    with np.load(HERE/'union/pairs'/f'{sid}.npz') as p:
        seed,lam=int(p['seed'][0]),float(p['lam'])
        members=np.unpackbits(p['packed'][2,0],count=int(p['n'])).astype(bool)
    with np.load(HERE/'cache/train'/f'{sid}.npz') as data:
        C,P,rgb,T,K,bg,Ts,Ks=[torch.from_numpy(data[k]).double() for k in
          ['centers','params','rgb','target_c2w','target_K','bg','c2w','K']]
    mask=torch.from_numpy(members)
    O=T[:3,3]
    args=rgb,T[:3,:3],O,K,bg,False
    before=render(head,C,P,args)
    moved,params=C.clone(),P.clone()
    moved[mask]=O+lam*(C[mask]-O)
    focal=(K[0,0]*K[1,1]).abs().sqrt().clamp_min(1e-6)
    size=(lam*before['z'][mask]/focal).clamp_min(head.voxel_size)
    adj=P[mask,3:6].tanh()+(lam*before['size'][mask]/size).log()[:,None]
    assert adj.abs().max()<1
    params[mask,3:6]=torch.atanh(adj)
    after=render(head,moved,params,args)
    changes,peak=rgb_changes(before['rgb'],after['rgb'])
    assert order_changes(before,after)==(0,0) and changes==0
    digests=[]
    for name,frame in [('reference',before),('shifted',after)]:
        pixels=(frame['rgb'].clamp(0,1)*255).round().byte().permute(1,2,0).numpy()
        fp=folder/(name+'.png')
        Image.fromarray(pixels).save(fp)
        digests.append(hashlib.sha256(fp.read_bytes()).hexdigest())
    assert digests[0]==digests[1]
    sources=[]
    for pose,cam in zip(Ts,Ks):
        xyz=torch.stack([C[seed],moved[seed]])-pose[:3,3]
        q=xyz@torch.linalg.inv(pose[:3,:3]).T@cam.T
        uv=q[:,:2]/q[:,2:]
        ok=((uv[:,0]>=0)&(uv[:,0]<192)&(uv[:,1]>=0)&(uv[:,1]<96)&(q[:,2]>0))
        sources.append(dict(uv=uv.tolist(),in_frame=ok.tolist(),shift_px=float((uv[1]-uv[0]).norm())))
    np.savez_compressed(folder/'centers_scales.npz',ids=np.flatnonzero(members),before=C[mask].numpy(),
        after=moved[mask].numpy(),scales_before=before['scales'][mask].numpy(),scales_after=after['scales'][mask].numpy())
    result=dict(scene=sid,seed=seed,group_size=int(mask.sum()),scale_ratio=lam,
        height=[float(C[seed,2]),float(moved[seed,2])],change_pixels=changes,peak_delta_255=peak,
        png_sha256=digests,source_reprojection=sources)
    (folder/'evidence.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(result)
if __name__=='__main__':export()
