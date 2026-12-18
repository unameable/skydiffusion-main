"""Two-sample smoke test replaying evaluate_center_matching's verification path."""
import json
import os

os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
import numpy as np
import torch
from torch.utils.data import default_collate

from compare_bev_height import digest
from diagnose_curve_tile_oracle import REFERENCE, ROOF_LINES, roof_mask
from diagnose_guided_roof import RESIDUAL_RUN, mask_numpy, rgb_numpy, score_group
from diagnose_guided_view_evidence import MODES
from evaluate_height_consistency import target_rgb
from evaluate_shared_volume import load_split
from roof_center_cohort import cell_diagnostics, verify_cohort
from roof_center_matching import compare_windows
from run_area3_final import RUNS
from bev.depth_feature_inference import install_depth_feature_residual
from bev.output_blend_model import OutputBlendModel

BASE_SCORES = RUNS / 'guided_view_evidence_area2_20261129_201347_660049' / 'base_scores.json'


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    ds, manifest = load_split('area2')
    ref = json.loads((REFERENCE / 'comparison.json').read_text(encoding='utf-8'))
    modes = json.loads((MODES / 'comparison.json').read_text(encoding='utf-8'))
    decomposition = json.loads(BASE_SCORES.read_text(encoding='utf-8'))
    ckpt = REFERENCE / ref['fused_checkpoint']
    residual = RESIDUAL_RUN / 'dav2.pt'
    ids = [r['sample_id'] for r in ds.samples]
    historical = {r['sample_id']: r for r in modes['samples']}
    cohorts = {r['sample_id']: r for r in decomposition['samples']}
    scenes = ('area2_2700', 'area2_2221')
    if (manifest != modes['manifest_sha256'] or manifest != decomposition['manifest_sha256']
            or decomposition['weights'] != modes['weights']
            or digest(ckpt) != modes['weights']['base_sha256']
            or digest(residual) != modes['weights']['residual_sha256']
            or len(ids) != 20 or ids != list(historical) or set(cohorts) != set(ROOF_LINES)
            or not set(scenes).issubset(ids)):
        raise ValueError('Smoke test inputs differ from the frozen center-matching protocol')
    model = OutputBlendModel.from_state(torch.load(ckpt, map_location='cpu')).to('cuda').eval()
    install_depth_feature_residual(model.guided, residual, ckpt)
    for i, sid in enumerate(ids):
        if sid not in scenes:
            continue
        record = ds.samples[i]
        inputs = {k: v.to('cuda') for k, v in default_collate([ds[i]])['inputs'].items()}
        rgb, fields = compare_windows(model, inputs, need_terms=sid in ROOF_LINES)
        images = {k: rgb_numpy(v) for k, v in rgb.items()}
        target = rgb_numpy(target_rgb(ds, record))
        regions = {'full': np.ones(target.shape[:2], bool)}
        if sid in ROOF_LINES:
            regions['roof'] = roof_mask(sid, ds.image_hw)[0].numpy()
        metrics = {region: score_group(images, list(images), target, mask)
                   for region, mask in regions.items()}
        for region in regions:
            for stage in ('guided', 'final'):
                old = historical[sid]['rgb'][region][stage]['psnr']['mean']
                new = metrics[region]['psnr'][stage + '_window']
                np.testing.assert_allclose(new, old, rtol=0, atol=.001, equal_nan=False,
                                           err_msg=f'{sid}: {region}/{stage} baseline PSNR')
        if sid not in ROOF_LINES:
            continue
        cache_path = MODES / (sid + '.npz')
        if digest(cache_path) != cohorts[sid]['cached_npz_sha256']:
            raise ValueError(f'{sid}: historical coarse fields changed')
        f = {k: mask_numpy(v) for k, v in fields.items()}
        with np.load(cache_path) as cache:
            for label, key in [('base_window', 'logits'), ('posterior_window', 'prob'),
                               ('mean_window', 'expected')]:
                np.testing.assert_allclose(f[label], cache[key], atol=2e-4, rtol=1e-5, equal_nan=False)
            np.testing.assert_array_equal(f['supported'], cache['supported'])
            stats, archive = cell_diagnostics(cache, f['terms_window'], f['base_center'],
                                              f['posterior_center'], f['mean_center'], f['count'])
        verify_cohort(stats, cohorts[sid])
        print(sid, 'cohort ok; fixed200 =', stats['fixed200']['cells'],
              '; cells hard/both_far =', stats['hard']['cells'], stats['both_far']['cells'],
              '; margin improves', stats['fixed200']['fixed_pair_margin_improves'], '/',
              stats['fixed200']['near_candidate_cells'], flush=True)
        for name in ('base_map', 'posterior_map', 'mean_height'):
            print(sid, name, stats['fixed200'][name], flush=True)
    print('SMOKE OK', flush=True)


if __name__ == '__main__':
    main()
