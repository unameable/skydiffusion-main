"""Read only the unlabelled scene. Project fixed-size world ellipsoids into source rays."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'
import numpy as np
from scipy.ndimage import map_coordinates

H,W=96,192
yy,xx=np.mgrid[-3:4,-3:4]
OX,OY=xx.ravel(),yy.ravel()

def representatives(d):
    pix=d['pixel'].astype(int); w=d['weights']; k=(pix//W//2)*(W//2)+(pix%W//2)
    peaks=np.zeros(H*W//4);np.maximum.at(peaks,k,w)
    idx=np.full(len(peaks),len(pix))
    winners=np.where(w==peaks[k])[0]
    np.minimum.at(idx,k[winners],winners)
    invalid=idx==len(pix)
    idx[invalid]=0
    return d['splat'][idx],pix[idx],peaks

def projection(C,K,T):
    R=np.linalg.inv(T[:3,:3])
    Q=(C-T[:3,3])@R.T@K.T
    uv=Q[:,:2]/Q[:,2,None]
    P=K@R
    J=(P[None,:2,:]-uv[:,:,None]*P[2])/Q[:,2,None,None]
    return uv,Q[:,2],J

def source_table(C,K,T,params,scales):
    uv,z,J=projection(C,K,T)
    x,y,v=J.transpose(2,0,1)
    a=np.pi*np.tanh(params[:,6,None])
    cs,sn=np.cos(a),np.sin(a)
    L=np.stack([cs*x+sn*y,-sn*x+cs*y,v],axis=-1)*scales[:,None]
    cov=L@L.transpose(0,2,1)+.04*np.eye(2)
    cov*=np.minimum(1,(3.5/3)**2/np.maximum(cov[:,0,0],cov[:,1,1]))[:,None,None]
    X,Y,B=cov[:,0,0,None],cov[:,1,1,None],cov[:,0,1,None]
    u,t=np.rint(uv).astype(int).T
    px=u[:,None]+OX;py=t[:,None]+OY
    dx=px-uv[:,0,None];dy=py-uv[:,1,None]
    d2=(Y*dx**2+X*dy**2-2*B*dx*dy)/np.maximum(X*Y-B**2,1e-12)
    i,j=np.where((d2<=9)&(z[:,None]>0)&(px>=0)&(px<W)&(py>=0)&(py<H))
    opacity=1/(1+np.exp(-params[i,7]-1.4))
    return (py[i,j]*W+px[i,j],i,np.minimum(.999,opacity*np.exp(-d2[i,j]*.5)),z),uv,J

def sample_ray(table,ids,query,mask,rgb,image=None):
    # Select an original or shifted kernel for every neighbor. Sorting the union
    # then masking yields the same exclusive transmittance as sorting the subset.
    pix,gi,alpha,z,shift=table
    n=len(ids);target=image is None
    if len(pix)==0:return np.zeros((n,10 if target else 13))
    assert (pix[1:]>=pix[:-1]).all()
    good=query>=0;safe=np.maximum(0,query)
    start=np.searchsorted(pix,safe);end=np.searchsorted(pix,safe,side='right')
    col=start[:,None]+np.arange(np.max(end-start,initial=1))[None,:]
    valid=(col<end[:,None])&good[:,None]
    col=np.minimum(col,len(pix)-1)
    G=gi[col]
    if mask is not None:valid &= mask[np.arange(n)[:,None],G]==shift[col]
    A=np.where(valid,alpha[col],0.)
    T=np.cumprod(1-A,axis=1)
    weight=A*np.column_stack([np.ones(n),T[:,:-1]])
    own=G==ids[:,None]
    depth=z[col];center=(own&valid)
    seeddepth=(depth*center).sum(1)
    real=center.any(1)
    delta=depth-seeddepth[:,None]
    coverage=weight.sum(1)
    contribution=(weight*own).sum(1)
    strength=(A*own).sum(1)
    before=contribution/(strength+1e-8)
    near=(weight*(delta< -3.125)).sum(1)
    after=(weight*(delta>3.125)).sum(1)
    freed=after*strength/(1-strength+1e-8)
    mix=(weight*np.clip(delta/6.25,-2,2)).sum(1)
    color=np.einsum('ij,ijk->ik',weight,rgb[G])/(coverage[:,None]+1e-6)
    cols=[real,coverage,contribution,before,near,after,freed,mix,
          (weight*np.minimum(np.abs(delta/6.25),2)).sum(1),
          np.abs(color-rgb[ids]).mean(1)]
    if not target:
        obs=image.reshape(3,-1)[:,safe].T
        without=(color*coverage[:,None]-contribution[:,None]*rgb[ids])/np.maximum(coverage-contribution,.0001)[:,None]
        error=np.abs(color-obs).mean(1)
        cols.extend([error,np.abs(rgb[ids]-obs).mean(1),np.where(coverage-contribution>.01,np.abs(without-obs).mean(1)-error,0)])
    return np.column_stack(cols)*real[:,None]

def sorted_table(base,changed=None):
    if changed is None:
        p,i,a,z=base
        order=np.lexsort((i,z[i],p))
        return p[order],i[order],a[order],z[i[order]],None
    p,i,a,z=[np.concatenate(t) for t in zip(base[:3]+(base[3][base[1]],),changed[:3]+(changed[3][changed[1]],))]
    shift=np.arange(len(i))>=len(base[0])
    order=np.lexsort((i,z,p))
    return tuple(col[order] for col in [p,i,a,z,shift])

def patches(uv,J,img):
    # First-order projection of a 3 x 3 patch on the local horizontal plane.
    off=np.mgrid[-1:2,-1:2].reshape(2,-1)*.4
    P=uv[:,:,None]+J[:,:,:2]@off
    x,y=P[:,0],P[:,1]
    ok=((x>=0)&(x<W-1)&(y>=0)&(y<H-1)).all(1)
    gray=img.mean(0)
    raw=map_coordinates(gray,[y,x],order=1,mode='nearest')
    unit=raw-raw.mean(1,keepdims=True)
    norm=np.linalg.norm(unit,axis=1)
    return unit/(norm[:,None]+1e-6),ok&(norm>.004)

def features(d,ids,pixels,lam=None,mask=None):
    C=d['centers'].astype(float);par=d['params'].astype(float);scale=d['scales'].astype(float)
    colors=d['rgb'].astype(float)
    origin=d['target_c2w'][:3,3].astype(float)
    synth=mask is not None
    if synth: shifted=origin+lam*(C-origin)
    main=tuple(d[k] for k in ['pixel','splat','alpha'])+(d['z'].astype(float),)
    table=sorted_table(main,main[:3]+(main[3]*lam,) if synth else None)
    target=sample_ray(table,ids,pixels,mask,colors)
    obs=[];patch=[]
    for K,T,img in zip(d['K'].astype(float),d['c2w'].astype(float),d['images']):
        original,uv,J=source_table(C,K,T,par,scale)
        moved=None
        if synth:
            moved,uv1,J1=source_table(shifted,K,T,par,scale*lam)
            moved_ids=ids[mask[np.arange(len(ids)),ids]]
            uv[moved_ids]=uv1[moved_ids]
            J[moved_ids]=J1[moved_ids]
        table=sorted_table(original,moved)
        u,v=np.rint(uv[ids]).astype(int).T
        q=np.where((u>=0)&(u<W)&(v>=0)&(v<H),u+v*W,-1)
        obs.append(sample_ray(table,ids,q,mask,colors,img))
        patch.append(patches(uv[ids],J[ids],img))
    obs=np.stack(obs)
    sim=[]
    for a,b in [(0,1),(0,2),(1,2)]:
        valid=patch[a][1]&patch[b][1]
        sim.append(np.where(valid,(patch[a][0]*patch[b][0]).sum(1),-1.1))
    feat=np.column_stack([target,obs.mean(0),obs.min(0),obs.max(0),np.sort(np.stack(sim,1),axis=1)])
    assert np.isfinite(feat).all()
    return feat.astype(np.float32)
