"""Freeze WHU extension from poses, then generate separate anonymous scenes and evaluation-only labels."""
from pathlib import Path
from itertools import combinations
import sys,os,json,hashlib,time
sys.dont_write_bytecode=True
os.environ.update(MKL_THREADING_LAYER='SEQUENTIAL',OPENCV_IO_ENABLE_OPENEXR='1',
                  MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
HERE=Path(__file__).resolve().parent
RES=HERE.parents[1]
REPLICA=RES/'gs_pair_rank_20261214'/'replica'
BASE=RES/'gs_move_design_20261214'
sys.path[:0]=[str(REPLICA),str(BASE)]
from make_replica import (MANIFESTS,ROOT,AREA_SPLITS,WHUOMVSDataset,Z,freeze,index,shared,
                          read_records,pose_index,spread_targets,choose_sources,verify_files,footprint,compare)
import numpy as np

def freeze_next(area,old):
    base=ROOT/area
    records=read_records(base)
    cams,sizes=pose_index(base)
    nadir=sorted(i for i,f in records.items() if f['camera_id']==3)
    oblique=sorted(set(records)-set(nadir))
    xy=np.stack([cams[i][1][:2,3] for i in nadir])
    targets=spread_targets(nadir,xy,len(nadir))
    assert len(old)==220 and targets[:220]==[s['target']['id'] for s in old]
    used={i for a,i in index(old,'id')['all'] if a==area}
    names={f for a,f in index(old,'name')['all'] if a==area}
    canonical={i: Path(r['name']).as_posix().casefold() for i,r in records.items()}
    def fresh(i):
        return i not in used and canonical[i] not in names
    samples=[]; ranks=[]; skipped=[]
    for rank,t in enumerate(targets[220:],221):
        if not fresh(t):
            skipped.append([rank,t,'frame reused'])
            continue
        chosen,cov=choose_sources(t,[i for i in oblique if fresh(i)],records,cams,sizes,3,Z)
        if len(chosen)<3:
            skipped.append([rank,t,'fewer than three fresh sources'])
            continue
        for i in [t,*chosen]:
            assert fresh(i)
            used.add(i)
            names.add(canonical[i])
            verify_files(base,records[i],cams[i])
        ranks.append(rank)
        samples.append(dict(sample_id=f'{area}_{t:04d}',area=area,target=records[t],
                            target_hw=list(sizes[t]),sources=[records[i] for i in chosen],
                            source_plane_coverage=cov))
        if len(samples)==40:
            break
    assert len(samples)==40, (area,len(samples))
    assert len(index(samples,'id')['all'])==len(index(samples,'name')['all'])==160
    selection=dict(method='pose_plane_greedy',plane_height=Z,uses_target_rgb=False,
                   uses_gt_depth=False,uses_official_pairs=False,target_sampling='farthest_point_xy',
                   ranks_one_based=[ranks[0],ranks[-1]],selected_ranks=ranks,skipped=skipped,
                   excludes_previous_frame_ids=True,excludes_repeated_frame_ids=True,
                   excludes_previous_names=True,excludes_repeated_names=True,
                   geographic_independence_guaranteed=False)
    return dict(schema_version=1,split=AREA_SPLITS[area],selection=selection,
                camera_convention='OpenCV c2w, x-right y-down z-forward; original unit retained',samples=samples)

def manifests():
    prior=json.loads((REPLICA/'replica_audit.json').read_bytes())['manifests']
    paths=dict(MANIFESTS,replica2=REPLICA/'replica2.json',replica3=REPLICA/'replica3.json')
    assert set(paths)==set(prior)
    data={}; meta={}; spatial={}
    for key,path in paths.items():
        raw=path.read_bytes()
        digest=hashlib.sha256(raw).hexdigest()
        assert digest==prior[key]['sha256'],key
        data[key]=json.loads(raw)['samples']
        meta[key]=dict(sha256=digest,samples=len(data[key]))
    for num in ('2','3'):
        area='area'+num
        old=[s for group in ('area','new','extra','rank','role','replica') for s in data[group+num]]
        spec=freeze_next(area,old)
        key='next'+num
        dest=HERE/(key+'.json')
        digest=freeze(dest,spec)
        ds=WHUOMVSDataset(ROOT,dest,AREA_SPLITS[area],False,(96,192),3)
        assert ds.samples==spec['samples']
        data[key]=ds.samples
        meta[key]=dict(sha256=digest,samples=len(ds))
        spatial[area]=compare(*({s['sample_id']:footprint(s) for s in seq} for seq in [old,ds.samples]))
        print(key,digest,spec['selection']['ranks_one_based'],spec['selection']['skipped'],flush=True)
    conflicts={}
    for kind in ('id','name'):
        sets={k:index(rows,kind) for k,rows in data.items()}
        pairs={a+'_vs_'+b:shared(sets[a],sets[b])['count'] for a,b in combinations(sets,2)}
        assert not any(pairs.values()),pairs
        conflicts[kind]=pairs
    freeze(HERE/'audit.json',dict(manifests=meta,frame_reuse=conflicts,no_cross_manifest_reuse=True,
                                  geographic_independence_guaranteed=False,plane_z=Z,
                                  prior_target_overlaps=spatial))

def write(path,arrays):
    temp=path.with_suffix('.part')
    with temp.open('wb') as f:
        np.savez(f,**arrays)
    temp.replace(path)

def cache():
    import torch
    from frozen_bev import export_scene
    from bev_matching_visibility import load_matching_truth
    from evaluate_height_consistency import target_rgb
    torch.set_num_threads(3)
    start=time.time()
    for group in ('next2','next3'):
        folder=HERE/'cache'/group
        folder.mkdir(parents=True,exist_ok=True)
        path=HERE/(group+'.json')
        ds=WHUOMVSDataset(ROOT,path,json.loads(path.read_bytes())['split'],False,(96,192),3)
        for i,sample in enumerate(ds.samples):
            sid=sample['sample_id']
            target=folder/(sid+'.npz')
            label=folder/(sid+'_label.npz')
            if not target.exists():
                d=export_scene(ds[i]['inputs'])
                write(target,d)
            if not label.exists():
                full,valid,_=load_matching_truth(ds,i,(96,192))
                tar=target_rgb(ds,sample)[0]
                write(label,dict(full=full.numpy(),validfull=valid.numpy(),tar=tar.numpy()))
            if (i+1)%5==0 or i==0:
                print(group,i+1,round(time.time()-start,1),flush=True)

if __name__=='__main__':
    manifests()
    if '--manifest-only' not in sys.argv:
        cache()
