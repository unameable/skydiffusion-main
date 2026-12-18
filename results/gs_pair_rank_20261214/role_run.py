"""Reuse the unchanged feature, MLP and rendering code with separate paths."""
import common as c
import sys,time
from common import np,json,hashlib
first=c.here
role=first/'role'
arms='ARQUNL'
groups=['role2','role3']
assert hashlib.sha256((role/'plan.md').read_bytes()).hexdigest()=='4b3a112c3aa9ca5d65111e5e0e16fd341b18f16bc822eb1937084c5dbd28c0af'
def file_for(a,seed):
    folder={'A':c.old/'union','R':first}.get(a,role)
    return folder/'models'/f'{a}_{seed}.pt'
def configure():
    c.here=role;c.groups=groups;c.arms=arms
def extract():
    import candidate
    candidate.here=role
    rows=[]
    for group in groups:
        for i,sid in enumerate(c.sids(group)):
            wait=time.time()
            p=role/'cache'/group/(sid+'_label.npz')
            while not p.exists():
                if time.time()-wait>120:raise FileNotFoundError(sid)
                time.sleep(1)
            rows.append(candidate.build(group,sid,i%8==0))
            if i%10==9:print(group,'features',i+1,flush=True)
    c.write_csv('candidate_audit',rows)

def infer_role():
    import learn,infer
    learn.model_file=file_for;learn.arms=arms
    infer.here=role;infer.arms=arms
    bank=learn.load_heads()
    for group in groups:
        infer.natural(group,bank)
        print(group,'all scored',flush=True)
    for group in groups:
        for i,sid in enumerate(c.sids(group)):
            infer.render(group,sid,i==0)
            if i%10==9:print(group,'rendered',i+1,flush=True)
if __name__=='__main__':
    configure()
    if sys.argv[1]=='extract':extract()
    elif sys.argv[1]=='score':infer_role()
    else:raise ValueError(sys.argv[1])
