from rays import representatives, features, np
from pathlib import Path
import time
root=Path(__file__).resolve().parent
if __name__=='__main__':
    start=time.time()
    for group in ['train','holdout','area2','area3','new2','new3']:
        path=root/'features'/group
        path.mkdir(parents=True,exist_ok=True)
        for i,p in enumerate(sorted((root/'cache'/group).glob('*_label.npz'))):
            f=p.with_name(p.name.replace('_label',''))
            with np.load(f) as d:
                ids,pix,w=representatives(d)
                X=features(d,ids,pix)
                X[w==0]=0
                assert (X[w>0,0]==1).all()
                np.savez(path/f.name,x=X,ids=ids,pix=pix,w=w)
                print(group,i,f.stem,'empty',sum(w==0),round(time.time()-start,2),flush=True)
