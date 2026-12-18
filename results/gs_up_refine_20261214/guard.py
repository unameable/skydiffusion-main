"""Selective confirmation of upward motion, with image-only scoring."""
from evidence import *
from frozen_bev import fuse
from predict import png,overlay
METHODS=('stay','seven','down_only','guard','matched')

def check_up(d,t,delta):
    ids=t['ids'][t['chosen']]
    row=np.flatnonzero(delta[ids]>0)
    g=ids[row]
    p=t['pixels'][t['chosen'][row]]
    step=delta[g]
    if not len(row):
        return dict(up_ids=g,pixels=p,shift=step,votes=np.empty((0,3),dtype=bool),
                    texture=np.empty(0),depth=np.empty(0),neighbor=np.empty(0),predicted=np.empty(0))
    similarity,n=patch_score(d,g,step)
    mass,m=source_depth(d,g,step)
    dz=local_support(d,g,p,step)
    # Both reference positions must be in front of the target camera.
    origin_z=d['target_c2w'][2,3]
    center=d['centers'][g,2]
    visible=np.abs(center-origin_z)>step
    texture=np.where((n>0)&visible,similarity[:,1]-similarity[:,[0,2]].max(1),np.nan)
    depth=np.where((m>=2)&visible,mass[:,1]-mass[:,[0,2]].max(1),np.nan)
    neighbor=dz-step/2
    votes=np.column_stack([texture,depth,neighbor])>0
    action=(SHIFTS[None,:]==step[:,None]).argmax(1)
    return dict(up_ids=g,pixels=p,shift=step,votes=votes,texture=texture,depth=depth,
                neighbor=neighbor,predicted=t['scores'][row,action])


def policies(d,t,tau):
    old=decide(d,t,'seven',tau)
    evidence=check_up(d,t,old)
    g=evidence['up_ids']
    keep=evidence['votes'].sum(1)>=2
    down=np.minimum(old,0.)
    guarded=down.copy()
    guarded[g[keep]]=old[g[keep]]
    order=np.argsort(-evidence['predicted'],kind='stable')
    top=g[order[:int(keep.sum())]]
    matched=down.copy()
    matched[top]=old[top]
    return np.stack([np.zeros_like(old),old,down,guarded,matched]),evidence


def infer(d,out):
    heads=load_heads()
    t,_=score(d,heads)
    delta,ev=policies(d,t,threshold())
    out.mkdir(parents=True,exist_ok=False)
    result=[]
    for i in (0,1,3):
        recovered=render(d,delta[i])
        image=fuse(d,recovered['rgb'])
        png(out/(METHODS[i]+'.png'),image)
        result.append(image)
    np.savez_compressed(out/'output.npz',**t,shifts=SHIFTS,delta=delta[3],previous=delta[1],
                        risk_map=overlay(d,t,delta[3]),centers=recovered['centers'],
                        scales=recovered['scales'],z=recovered['z'],height=recovered['height'],
                        initial=result[0],seven=result[1],final=result[2],
                        **{'audit_'+k:v for k,v in ev.items()})
    print('up before, after, down',int((delta[1]>0).sum()),int((delta[3]>0).sum()),int((delta[3]<0).sum()))


if __name__=='__main__':
    import argparse
    from frozen_bev import load_inputs,export_scene,SHAPES
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--index',type=int,help='WHU replica2 index, default 0')
    group.add_argument('--inputs',type=Path,help='unbatched WHU 96x192 imagery and camera matrices')
    group.add_argument('--scene',type=Path,help='cached scene including prior and depth_axis')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.scene:
        d=scene(args.scene)
        with np.load(args.scene) as data:
            d.update(prior=data['prior'],depth_axis=data['depth_axis'])
    else:
        if args.inputs:
            with np.load(args.inputs) as data:inp={k:data[k] for k in SHAPES}
        else:inp=load_inputs(index=args.index or 0)
        d=export_scene(inp)
    infer(d,args.out)
