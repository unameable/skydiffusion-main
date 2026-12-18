from guard import *
def check():
    with (HERE/'screen_holdout.csv').open(encoding='utf8') as f:
        checks={(v['scene'],int(v['gaussian'])):v for v in csv.DictReader(f)}
    seen=kept=0
    for p in files('holdout'):
        with np.load(HERE/'calibration'/p.name) as a:
            t={k:a[k] for k in ('ids','pixels','scores','valid','chosen')}
            old=a['base']
        group=scene(p)
        with np.load(p) as f:
            group.update(prior=f['prior'],depth_axis=f['depth_axis'])
        delta,ev=policies(group,t,threshold())
        np.testing.assert_array_equal(delta[1,t['ids'][t['chosen']]],old)
        assert (delta[3]>0).sum()==(delta[4]>0).sum()
        for i in [2,3,4]:
            np.testing.assert_array_equal(np.minimum(delta[i],0),np.minimum(delta[1],0))
        for i,g in enumerate(ev['up_ids']):
            v=checks[p.stem,int(g)]
            bits=np.array([int(v[k]) for k in ['texture','depth','neighbor']])
            np.testing.assert_array_equal(ev['votes'][i],bits)
            assert (delta[3,g]>0)==(bits.sum()>=2)
            seen+=1
            kept+=int(bits.sum()>=2)
    assert (seen,kept)==(22,10)
    print('PASS 16 holdout tiles, 22 proposed, 10 kept, no downward action changed.')
if __name__=='__main__':check()
