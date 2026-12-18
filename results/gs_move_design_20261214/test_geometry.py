import numpy as np
from geometry import OLD, SHIFTS, scene, select, render, geometry, accept
from labels import truth, local_mae
from rays import projection

def check():
    path = OLD/'cache/train/area1_3138.npz'
    d = scene(path)
    gt, ok = truth(path)
    ids, pix = select(d)
    assert len(ids) == 579
    chosen = np.array([2636,3077,2998])
    assert np.isin(chosen, ids).all()
    E, counts = local_mae(d, chosen, gt, ok)
    np.testing.assert_array_equal(counts, [32,37,35])
    np.testing.assert_array_equal(E.argmin(1), [1,2,0])
    delta = np.zeros(len(d['z']))
    base = render(d, delta)
    np.testing.assert_allclose(base['rgb'], d['orig'], atol=1e-5, rtol=0)
    for row,i in enumerate(chosen):
        p = d['pixel'][d['splat'] == i]
        p = p[ok[p]]
        before = projection(d['centers'][[i]].astype(float),
                            d['target_K'].astype(float), d['target_c2w'].astype(float))
        for j, step in enumerate(SHIFTS):
            delta[i] = step
            out = render(d, delta)
            after = projection(out['centers'][[i]],d['target_K'].astype(float),
                               d['target_c2w'].astype(float))
            np.testing.assert_allclose(after[0], before[0], atol=1e-8, rtol=0)
            np.testing.assert_allclose(after[2]*out['scales'][i], before[2]*d['scales'][i], atol=1e-8)
            np.testing.assert_allclose(out['centers'][i,2], float(d['centers'][i,2])+step, atol=1e-8)
            np.testing.assert_allclose(np.mean(abs(out['height'].ravel()[p]-gt[p])), E[row,j], atol=1e-9)
            delta[i] = 0.
    for scores in (np.zeros((len(ids),7)), np.ones((len(ids),7))):
        assert not accept(d,ids,scores,np.ones_like(scores,dtype=bool)).any()
    s = np.random.default_rng(25).standard_normal((len(ids),7))
    valid = np.ones_like(s, dtype=bool)
    valid[:,5:] = False
    moved = accept(d,ids,s,valid)
    assert not np.any(abs(moved)>3.125) and np.any(moved>0) and np.any(moved<0)
    p = d['pixel'][moved[d['splat']]!=0.]
    assert len(p)==len(np.unique(p))
    moved_ids = np.flatnonzero(moved)
    mae,n = local_mae(d,moved_ids,gt,ok)
    act = np.argmax(moved[moved_ids,None]==SHIFTS, axis=1)
    expected = np.sum((mae[:,0]-mae[np.arange(len(n)),act])*n)
    after = render(d,moved)
    actual = np.sum(abs(base['height'].ravel()[ok]-gt[ok])-abs(after['height'].ravel()[ok]-gt[ok]))
    np.testing.assert_allclose(actual,expected,atol=1e-8)
    print('PASS: 21 individual moves +',len(moved_ids),'non-overlapping joint moves; joint error change',actual)
    print('PASS: original RGB max deviation',np.max(abs(base['rgb']-d['orig'])), 'local errors', E.round(6).tolist())
if __name__=='__main__':
    check()
