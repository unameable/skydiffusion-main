"""Predict from saved baseline using source RGB and calibrated geometry only."""
import os
os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
import argparse
import json
from hashlib import sha256
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from PIL import Image
import numpy as np
from bev.baseline import SingleViewBEV
from bev.height import PlaneHeightWarp
from bev.multiview import MultiViewHeightWarp
from bev.depth_fusion import SourceDepthFusion
from bev.height_consistency import DepthGuidedHeight
from bev.output_blend_model import CHECKPOINT_KINDS as OUTPUT_BLEND_KINDS, OutputBlendModel
from bev.dataset import WHUOMVSDataset


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True);p.add_argument('--manifest',required=True)
    p.add_argument('--split',required=True,choices=['train','val','test'])
    p.add_argument('--checkpoint',required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--source-depth-checkpoint',help='Enable depth-weighted three-view rendering')
    p.add_argument('--curve-dav2-dir', type=Path,
                   help='Replace curve RGB projection with source-depth projection from local DAV2')
    p.add_argument('--depth-feature-checkpoint', type=Path,
                   help='Trained matching-only or DAV2 feature residual for the frozen guided depth model')
    p.add_argument('--depth-feature-model-dir', type=Path,
                   help='Local DAV2 model directory if the one recorded during training has moved')
    p.add_argument('--guided-gaussian-checkpoint', type=Path,
                   help='Render the predicted guided surface with a trained voxel Gaussian head')
    p.add_argument('--cost-visibility-checkpoint', type=Path,
                   help='Weight fine-scale feature matches by calibrated source visibility')
    p.add_argument('--device',default='cuda');p.add_argument('--limit',type=int,default=0)
    args=p.parse_args()
    if args.output.exists():p.error('Use a new output directory')
    if args.depth_feature_model_dir and not args.depth_feature_checkpoint:
        p.error('--depth-feature-model-dir requires --depth-feature-checkpoint')
    torch.set_num_threads(4)
    state=torch.load(args.checkpoint,map_location='cpu')
    model_type={'height_warp':PlaneHeightWarp,'multiview_height':MultiViewHeightWarp}.get(state.get('kind'),SingleViewBEV)
    if state.get('kind') in OUTPUT_BLEND_KINDS:
        if args.source_depth_checkpoint:
            p.error('The output blend checkpoint already includes its source depth model')
        model=OutputBlendModel.from_state(state)
    elif state.get('kind') == 'depth_guided_height_v1':
        if args.source_depth_checkpoint:
            p.error('The depth-guided height checkpoint already includes its source depth model')
        model=DepthGuidedHeight.from_states(state['sweep'], state['depth'])
        model.strength=state['strength']
    elif args.source_depth_checkpoint:
        model=SourceDepthFusion.from_states(state,torch.load(args.source_depth_checkpoint,map_location='cpu'))
    else:
        model=model_type(**state['contract']['model'])
        model.load_state_dict(state['model'])
    if args.curve_dav2_dir is not None:
        if not isinstance(model, OutputBlendModel) or not model.support_weighted:
            p.error('--curve-dav2-dir requires a three-view support-weighted blend checkpoint')
        from bev.depth_anything_projection import install_dav2_projection
        install_dav2_projection(model.single, args.curve_dav2_dir)
    if args.depth_feature_checkpoint is not None:
        if not isinstance(model, OutputBlendModel) or not model.support_weighted:
            p.error('--depth-feature-checkpoint requires its original support-weighted blend checkpoint')
        from bev.depth_feature_inference import install_depth_feature_residual
        feature_info = install_depth_feature_residual(
            model.guided, args.depth_feature_checkpoint, Path(args.checkpoint), args.depth_feature_model_dir)
    if args.guided_gaussian_checkpoint:
        from bev.guided_voxel_gaussian import GuidedVoxelGaussian
        if not isinstance(model, (DepthGuidedHeight, OutputBlendModel)):
            p.error('--guided-gaussian-checkpoint requires a guided or output blend model')
        gaussian = torch.load(args.guided_gaussian_checkpoint, map_location='cpu')
        residual_hash = sha256(args.depth_feature_checkpoint.read_bytes()).hexdigest() if args.depth_feature_checkpoint else None
        if gaussian.get('kind') != 'guided_voxel_gaussian_v1':
            p.error('Expected a trained guided voxel Gaussian checkpoint')
        if (gaussian['base_sha256'] != sha256(Path(args.checkpoint).read_bytes()).hexdigest()
                or gaussian['depth_feature_sha256'] != residual_hash):
            p.error('Use the same base and depth feature checkpoints as Gaussian training')
        head = GuidedVoxelGaussian(**gaussian['config'])
        head.load_state_dict(gaussian['model'])
        if isinstance(model, OutputBlendModel):
            model.with_guided_voxel_gaussian(head)
        else:
            model.voxel_gaussian = head
    if args.cost_visibility_checkpoint:
        from bev.visibility_inference import install_visibility_gate
        depth_expert = model.guided if isinstance(model, OutputBlendModel) else model
        if not isinstance(depth_expert, SourceDepthFusion):
            p.error('--cost-visibility-checkpoint requires a multiscale source depth expert')
        visibility_info = install_visibility_gate(depth_expert.depth, args.cost_visibility_checkpoint)
    model.to(args.device).eval()
    dataset=WHUOMVSDataset(args.root,args.manifest,args.split,include_supervision=False,
                          image_hw=tuple(state['contract']['image_hw']),num_views=state['contract'].get('num_views',1))
    args.output.mkdir(parents=True)
    names=[]
    with torch.no_grad():
        for batch in DataLoader(dataset,batch_size=1,num_workers=0):
            inputs={k:v.to(args.device) for k,v in batch['inputs'].items()}
            pred=model(inputs)['rgb'][0].cpu().permute(1,2,0).numpy()
            sample_id=batch['sample_id'][0]
            # Do not turn a manifest ID into an arbitrary output path.
            filename='{:04d}.png'.format(len(names))
            Image.fromarray((pred.clip(0,1)*255).round().astype(np.uint8)).save(args.output/filename)
            names.append({'sample_id':sample_id,'file':filename})
            if args.limit>0 and len(names)>=args.limit:break
    manifest = {'checkpoint_step': state['step'], 'predictions': names,
                'source_depth_checkpoint': args.source_depth_checkpoint,
                'reads_target_rgb': False, 'reads_gt_depth': False}
    if args.curve_dav2_dir is not None:
        manifest['curve_dav2_dir'] = str(args.curve_dav2_dir.resolve())
        manifest['depth_alignment_plane_z'] = model.single.config['curve_plane_z']
    if args.depth_feature_checkpoint is not None:
        manifest['depth_feature_residual'] = feature_info
    if args.guided_gaussian_checkpoint:
        manifest['guided_gaussian_checkpoint'] = str(args.guided_gaussian_checkpoint.resolve())
    if args.cost_visibility_checkpoint:
        manifest['cost_visibility'] = visibility_info
    if state.get('kind') in OUTPUT_BLEND_KINDS:
        manifest['checkpoint_kind'] = state['kind']
        manifest['checkpoint_step_unit'] = state['step_unit']
    (args.output/'predictions.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('Saved',len(names),'predictions to',args.output)


if __name__=='__main__':main()
