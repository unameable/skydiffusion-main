"""Offline audit. Only original training scenes and training references are read."""
import numpy as np
from geometry import D, OLD, render, scene, select
from rays import features
from risk_data import TRAIN, train_ids, load_risk_train, real_labels, double_rays, linked


def test_boundaries():
    err = np.array([0, D/2, -D/2, D, -D, D+1, -D-1, -D-1, -D-1])
    h = 750 + np.tile(err, (4, 1))
    h[3, -2] = 750
    valid = np.ones(len(err), bool)
    valid[-1] = False
    assert real_labels(h, np.full(len(err), 750.), valid).tolist() == [0,0,0,2,2,1,-1,2,2]


def test_full_dataset():
    data = load_risk_train()
    assert data['x'].shape == (12723, 52)
    assert data['bad'].shape == data['good'].shape == (30051, 52)
    assert np.array_equal(data['sign'] != 0, data['y'] == 1)
    assert np.bincount(1+data['sign']).tolist() == [180, 11398, 1145]
    assert np.bincount(1+data['action']).tolist() == [2257, 27290, 504]
    assert data['reused'].sum() == 3144
    assert (data['linked_size'] >= 1).all() and (abs(data['gap']) >= .5).all()
    for name in ('x', 'good', 'bad', 'y'):
        assert data[name].dtype == np.float32 and np.isfinite(data[name]).all()
    for sid in train_ids():
        rows = np.where(data['scene'] == sid)[0]
        pairs = np.where(data['pair_scene'] == sid)[0]
        d = scene(TRAIN / (sid+'.npz'))
        ids, pix = select(d)
        with np.load(TRAIN / (sid+'_label.npz')) as lab:
            q = data['cell'][rows]
            h = d['h'].reshape(4,-1)[:,q]
            assert lab['valid'].ravel()[q].all()
            err = h-lab['gt'].ravel()[q]
            sign = data['sign'][rows]
            assert (err[:,sign==1] > D).all() and (err[:,sign==-1] < -D).all()
            assert (abs(err[:,sign==0]) <= D/2).all()
            seeds = data['pair_seed'][pairs]
            pixels = data['pair_pixel'][pairs]
            assert (ids[np.searchsorted(ids, seeds)] == seeds).all()
            assert (pix[np.searchsorted(ids, seeds)] == pixels).all()
            assert lab['validfull'].ravel()[pixels].all()
            gt = lab['full'].ravel()[pixels].astype(float)
        dz = data['dz'][pairs]
        z = d['centers'][seeds, 2].astype(float)
        gain = abs(z-gt)-abs(z+dz-gt)
        np.testing.assert_allclose(gain, data['gap'][pairs], atol=1e-9)
        np.testing.assert_array_equal(np.sign(dz)*(gain>0), data['action'][pairs])
        # The original member must be exactly the archived query, whichever wins.
        with np.load(OLD / 'features' / 'train' / (sid+'.npz')) as f:
            cell = (pixels//192//2)*96 + pixels%192//2
            original = np.where((gain>0)[:,None], data['bad'][pairs], data['good'][pairs])
            np.testing.assert_array_equal(original, f['x'][cell])
            np.testing.assert_array_equal(data['x'][rows], f['x'][q])


def test_replay():
    """Recompose one scene both ways. Independently project the changed set."""
    data = load_risk_train()
    sid = 'area1_3138'
    d = scene(TRAIN / (sid+'.npz'))
    origin = d['target_c2w'][:3, 3].astype(float)
    base = render(d, np.zeros(len(d['z'])))
    for direction in (-1, 1):
        choose = (data['pair_scene']==sid) & (data['dz']*direction>0) & ~data['reused']
        j = np.flatnonzero(choose)[0]
        seed, pixel = data['pair_seed'][j:j+1], data['pair_pixel'][j:j+1]
        ratio = 1+direction*D/(750-origin[2])
        mask = linked(d, double_rays(d), seed, ratio)[0]
        assert mask.sum() == data['linked_size'][j]
        delta = (ratio-1)*(d['centers'][:, 2].astype(float)-origin[2])*mask
        out = render(d, delta)
        np.testing.assert_array_equal(base['rgb'], out['rgb'])
        np.testing.assert_array_equal(base['ids'], out['ids'])
        replay = features({**d, **out, 'rgb':d['rgb']}, seed, pixel)
        expected = data['good' if data['gap'][j]>0 else 'bad'][j]
        np.testing.assert_allclose(replay[0], expected, atol=2e-6, rtol=0)


if __name__ == '__main__':
    test_boundaries()
    test_full_dataset()
    test_replay()
    print('PASS 48 training scenes, 12723 real labels, 30051 GT ranks, two linked RGB and feature replays')
