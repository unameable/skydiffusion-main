from common import *
from labels import local_mae,truth
def prepare():
    heads=load_heads()
    tau=threshold()
    out=HERE/'calibration'
    out.mkdir(exist_ok=True)
    for path in files('holdout'):
        d=scene(path)
        t,x=score(d,heads)
        chosen=t['ids'][t['chosen']]
        delta=decide(d,t,'seven',tau)
        gt,ok=truth(path)
        ok &= render(d,np.zeros(len(d['z'])))['ids'].ravel()>=0
        E,n=local_mae(d,chosen,gt,ok)
        np.savez(out/path.name,**t,x=x,gain=E[:,0:1]-E,n=n,base=delta[chosen],nvalid=ok.sum())
        print(path.stem,len(chosen),int((delta>0).sum()),int((delta<0).sum()),flush=True)
if __name__=='__main__':
    prepare()
