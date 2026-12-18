"""Pre-evaluation check of three candidate evidence sources, using train and calibration only."""
from evidence import *
def check(group):
    assert group in ['train','holdout']
    bank=load_heads()
    rows=[]
    for path in files(group):
        if group=='holdout':
            with np.load(HERE/'calibration'/path.name) as f:
                ids=f['ids'][f['chosen']]
                pix=f['pixels'][f['chosen']]
                active=f['base']>0
                action=np.argmax(SHIFTS[None,:]==f['base'][:,None],axis=1)
                gain=f['gain']
                pred=f['scores']
                ok=f['valid']
        else:
            with np.load(BASE/'gain_train'/path.name) as f:
                ids,pix=f['ids'],f['pixels']
                pred=bank[1].predict(f['x'])
                gain=f['gain'];ok=f['valid']
                pred[:,0]=0.
                action=np.where(ok,pred,-np.inf).argmax(1)
                active=(SHIFTS[action]>0)&(np.where(ok,pred,-np.inf).max(1)>.1)
        if not active.any():
            continue
        g=ids[active];p=pix[active];delta=SHIFTS[action[active]]
        with np.load(path) as data:
            d={k:data[k] for k in ['centers','K','c2w','images','target_c2w','inside','h','depth_axis','prior']}
        score,num=patch_score(d,g,delta)
        depth,views=source_depth(d,g,delta)
        offset=local_support(d,g,p,delta)
        for j,i in enumerate(np.flatnonzero(active)):
            s,u,b=score[j]
            r,v,t=depth[j]
            rows.append(dict(scene=path.stem,gaussian=int(ids[i]),estimated=pred[i,action[i]],actual=gain[i,action[i]],
                             texture=int(num[j]>0 and u>max(s,b)),depth=int(views[j]>=2 and v>max(t,r)),
                             neighbor=int(offset[j]>delta[j]/2),rgb_margin=u-max(b,s),depth_margin=v-max(r,t),dz=offset[j]))
    write_csv('screen_'+group+'.csv',rows)
    print(group)
    g=np.array([r['actual'] for r in rows])
    flags=np.array([[r[k] for r in rows] for k in ('texture','depth','neighbor')],dtype=bool)
    for name,m in zip(['old','texture','depth','neighbor','2_votes'],[np.ones(len(rows),bool),*flags,flags.sum(0)>=2]):
        print(name, int(m.sum()),int((g[m]>0).sum()),float(g[m].sum()),float(g[m].mean()) if m.any() else '-')
if __name__=='__main__':
    for s in ('train','holdout'):check(s)
