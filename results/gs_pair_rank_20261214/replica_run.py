"""Last replication. Only weights saved before this batch are used."""
from role_run import arms,file_for,first,role
import common as c
import sys,time,hashlib,json
folder=first/'replica'
assert hashlib.sha256((folder/'plan.md').read_bytes()).hexdigest()=='934ebd03dc9bee3a66d11b663a1f91a670f63cca1c04d6ecb5560d7df8fceae2'
c.groups=['replica2','replica3'];c.here=folder;c.arms=arms
def hashes():
    return {str(file_for(a,seed)):hashlib.sha256(file_for(a,seed).read_bytes()).hexdigest() for a in arms for seed in c.seeds}
def run():
    h=hashes();f=folder/'fixed_weights.json'
    if f.exists():assert h==json.loads(f.read_text())
    else:f.write_text(json.dumps(h,indent=2))
    import candidate,learn,infer
    candidate.here=folder
    learn.arms=arms;learn.model_file=file_for
    infer.here=folder;infer.arms=arms
    heads=learn.load_heads()
    audit=[]
    for g in c.groups:
        start=time.time()
        while not (folder/(g+'.json')).exists():
            if time.time()-start>180:raise FileNotFoundError(g)
            time.sleep(2)
        for j,sid in enumerate(c.sids(g)):
            start=time.time()
            while not (folder/'cache'/g/(sid+'_label.npz')).exists():
                if time.time()-start>200:raise FileNotFoundError(sid)
                time.sleep(2)
            audit.append(candidate.build(g,sid,j%8==0))
            if j%10==9:print(g,'extracted',j+1,flush=True)
        infer.natural(g,heads)
    c.write_csv('candidate_audit',audit)
    for g in c.groups:
        for j,sid in enumerate(c.sids(g)):
            infer.render(g,sid,j==0)
            if j%10==9:print(g,'rendered',j+1,flush=True)
    assert hashes()==h
if __name__=='__main__':run()
