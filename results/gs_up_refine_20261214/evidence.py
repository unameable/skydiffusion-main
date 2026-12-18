"""Image-only evidence for signed upward moves. Original, up and mirrored down share views."""
from common import *
from scipy.ndimage import map_coordinates
from rays import projection

def patch_score(d,ids,delta):
    # Same physical 7 x 7 neighborhood as seen by each source. Compare all three
    # hypotheses with the same set of complete textured patches.
    c=d['centers'][ids].astype(float)
    o=d['target_c2w'][:3,3].astype(float)
    lam=1.+np.stack([0.*delta,delta,-delta],1)/(c[:,2:3]-o[2])
    points=o+(c[:,None,:]-o)*lam[:,:,None]
    flat=points.reshape(-1,3)
    offset=np.mgrid[-3:4,-3:4].reshape(2,-1)*.4
    patches=[]
    for K,T,img in zip(d['K'].astype(float),d['c2w'].astype(float),d['images']):
        uv,z,J=projection(flat,K,T)
        x,y=(uv[:,:,None]+J[:,:,:2]@offset).transpose(1,0,2)
        mask=((x>=0)&(x<191)&(y>=0)&(y<95)).all(1)&(z>1e-6)
        gray=map_coordinates(img.mean(0),[y,x],order=1,mode='nearest')
        centered=gray-gray.mean(1,keepdims=True)
        norm=np.linalg.norm(centered,axis=1)
        mask &= norm>.01
        patches.append((centered/np.maximum(norm[:,None],1e-8),mask))
    sims=[]
    for i,j in [(0,1),(0,2),(1,2)]:
        common=(patches[i][1]&patches[j][1]).reshape(-1,3).all(1)
        corr=(patches[i][0]*patches[j][0]).sum(-1).reshape(-1,3)
        sims.append(np.where(common[:,None],corr,np.nan))
    arr=np.stack(sims,axis=1)
    n=np.isfinite(arr[:,:,0]).sum(1)
    avg=np.nansum(arr,1)/np.maximum(1,n[:,None])
    return avg,n

def local_support(d,ids,pixel,delta):
    # Each member of the 2x2 grid estimates an altitude in the same world frame.
    # Use a neighborhood median so one extreme roof or road sample cannot dominate.
    y=pixel//192//2; x=pixel%192//2
    dy,dx=np.mgrid[-2:3,-2:3].reshape(2,-1)
    off=(dy!=0)|(dx!=0)
    y=y[:,None]+dy[off]; x=x[:,None]+dx[off]
    ok=(x>=0)&(x<96)&(y>=0)&(y<48)
    y=np.clip(y,0,47);x=np.clip(x,0,95)
    z=d['h'][3,y,x]
    valid=ok&d['inside'][y,x]
    center=d['centers'][ids,2].astype(float)
    enough=valid.sum(1)>=4
    mid=np.full(len(ids),np.nan)
    if enough.any():
        mid[enough]=np.nanmedian(np.where(valid,z,np.nan)[enough],axis=1)
    return mid-center

def source_depth(d,ids,delta):
    c=d['centers'][ids].astype(float)
    o=d['target_c2w'][:3,3].astype(float)
    lam=1.+np.stack([0.*delta,delta,-delta],1)/(c[:,2:3]-o[2])
    point=(o+(c[:,None,:]-o)*lam[:,:,None]).reshape(-1,3)
    axis=d['depth_axis'].astype(float)
    views=[]
    for K,T,prob in zip(d['K'].astype(float),d['c2w'].astype(float),d['prior']):
        uv,z,_=projection(point,K,T)
        x,y=((uv+.5)/2-.5).T
        dep=(z-axis[0])/(axis[1]-axis[0])
        v=map_coordinates(prob,[dep,y,x],order=1,mode='constant',cval=np.nan).reshape(-1,3)
        views.append(np.where(np.isfinite(v).all(1)[:,None],v,np.nan))
    v=np.stack(views,1)
    n=np.isfinite(v[:,:,0]).sum(1)
    return np.nansum(v,1)/np.maximum(n[:,None],1),n
