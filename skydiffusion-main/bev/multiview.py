"""Order-invariant target-camera plane sweep; in-bounds support is not visibility."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .baseline import pixel_rays, scaled_intrinsics


def project_heights(inputs, heights):
    """Return normalized source pixels, in-frame mask, and camera Z for target heights."""
    images=inputs['images']
    b,v,_,hs,ws=images.shape
    if v < 1 or heights.ndim != 4 or heights.shape[0] != b:
        raise ValueError('Require sources and B,D,H,W heights')
    _,d,h,w=heights.shape
    sizes=inputs['target_hw']
    if not torch.all(sizes==sizes[0]):
        raise ValueError('Batch target sizes must match')
    th,tw=map(int,sizes[0].tolist())
    K=scaled_intrinsics(inputs['target_K'],(th,tw),(h,w))
    rays=(inputs['target_c2w'][:,:3,:3] @ pixel_rays(K,h,w)).reshape(b,3,h,w)
    dz=rays[:,2]
    t=(heights-inputs['target_c2w'][:,2,3,None,None,None])/torch.where(dz.abs()>1e-7,dz,torch.ones_like(dz))[:,None]
    world=inputs['target_c2w'][:,:3,3,None,None,None]+rays[:,:,None]*t[:,None]
    world=world.flatten(2)
    source_T=inputs['c2w']
    camera=torch.linalg.solve(source_T[:,:,:3,:3],world[:,None]-source_T[:,:,:3,3,None])
    q=inputs['K'] @ camera
    z=camera[:,:,2]
    denom=torch.where(z.abs()>1e-7,z,torch.ones_like(z))
    x,y=q[:,:,0]/denom,q[:,:,1]/denom
    grid=torch.stack([2*(x+.5)/ws-1,2*(y+.5)/hs-1],-1)
    valid=((z>1e-7)&(x>=-1e-4)&(x<=ws-1+1e-4)&(y>=-1e-4)&(y<=hs-1+1e-4))
    valid=valid.reshape(b,v,d,h,w)&(t[:,None]>0)&(dz[:,None,None].abs()>1e-7)
    valid=valid&torch.isfinite(grid).all(-1).reshape(b,v,d,h,w)
    grid=torch.where(torch.isfinite(grid),grid,torch.zeros_like(grid)).reshape(b*v,d*h,w,2)
    return grid,valid,z.reshape(b,v,d,h,w)


def sample_heights(inputs, heights):
    """Sample B,D,H,W world heights into B,V,D,3,H,W RGB and B,V,D,H,W support."""
    images=inputs['images']
    b,v,_,hs,ws=images.shape
    _,d,h,w=heights.shape
    grid,valid,_=project_heights(inputs,heights)
    rgb=F.grid_sample(images.reshape(b*v,3,hs,ws),grid,align_corners=False,padding_mode='border')
    rgb=rgb.reshape(b,v,3,d,h,w).permute(0,1,3,2,4,5)
    return rgb,valid


def multiview_render(inputs,height):
    colors,valid=sample_heights(inputs,height[:,None])
    colors,valid=colors[:,:,0],valid[:,:,0]
    count=valid.sum(1)
    rgb=(colors*valid[:,:,None]).sum(1)/count.clamp_min(1)[:,None]
    fill=inputs['images'].mean(dim=(1,3,4))[:,:,None,None]
    return {'rgb':torch.where(count[:,None]>0,rgb,fill),'in_bounds':count>0,
            'support_count':count}


def candidate_statistics(inputs,height_values,scale=2):
    b,v=inputs['images'].shape[:2]
    h,w=map(int,inputs['target_hw'][0].tolist())
    h,w=h//scale,w//scale
    if h<1 or w<1: raise ValueError('Matching resolution is empty')
    heights=height_values[None,:,None,None].expand(b,-1,h,w)
    rgb,valid=sample_heights(inputs,heights)
    count=valid.sum(1)
    mean=(rgb*valid[:,:,:,None]).sum(1)/count.clamp_min(1)[:,:,None]
    variance=((rgb-mean[:,None]).square()*valid[:,:,:,None]).sum(1)/count.clamp_min(1)[:,:,None]
    comparable=count>=2
    raw=variance.mean(2)
    # A masked local mean: missing comparisons never count as zero-cost matches.
    num=F.avg_pool2d((raw*comparable).flatten(0,1)[:,None],3,1,1)
    den=F.avg_pool2d(comparable.float().flatten(0,1)[:,None],3,1,1)
    cost=(num/den.clamp_min(1e-8)).reshape_as(raw)
    cost=torch.where(comparable,cost,torch.full_like(cost,float('inf')))
    return {'mean':mean,'variance':variance,'count':count,'cost':cost,'comparable':comparable}


class MultiViewHeightWarp(nn.Module):
    def __init__(self,plane_z=750.,z_min=700.,z_max=850.,height_bins=49,channels=12,
                 match_stride=2,temperature=.0025,candidate_policy='strict'):
        super().__init__()
        if candidate_policy not in ('strict','neutral_missing'):
            raise ValueError('Unknown candidate policy')
        if not (z_min<plane_z<z_max and height_bins>1 and channels>0 and match_stride in (1,2,4) and
                math.isfinite(temperature) and temperature>0):
            raise ValueError('Invalid sweep settings')
        self.config=dict(plane_z=plane_z,z_min=z_min,z_max=z_max,height_bins=height_bins,
                         channels=channels,match_stride=match_stride,temperature=temperature,
                         candidate_policy=candidate_policy)
        self.register_buffer('height_values',torch.linspace(z_min,z_max,height_bins))
        self.encoder=nn.Sequential(nn.Conv2d(8,channels,3,padding=1),nn.SiLU(),
                                   nn.Conv2d(channels,channels,3,padding=1),nn.SiLU())
        self.head=nn.Conv2d(channels,1,1)
        nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)

    def select(self,stats,learned=True,return_logits=False,single_supported=None):
        mean,var,count=stats['mean'],stats['variance'],stats['count']
        b,d,_,h,w=mean.shape
        normalized=(self.height_values-self.config['plane_z'])/50.
        height_feature=normalized[None,:,None,None,None].expand(b,d,1,h,w)
        # Counts are absolute evidence (capped only for >3-view future use).
        features=torch.cat([mean,var,count[:,:,None].clamp_max(3)/3.,height_feature],2)
        residual=self.head(self.encoder(features.reshape(b*d,8,h,w))).reshape(b,d,h,w) if learned else 0.
        has_matches=stats['comparable'].any(1,keepdim=True)
        any_source=count>0
        eligible=torch.where(has_matches,stats['comparable'],any_source)
        has_support=eligible.any(1,keepdim=True)
        # If no hypothesis has two-view evidence, retain the height prior + learned context.
        cost=torch.where(stats['comparable'],stats['cost'],torch.zeros_like(stats['cost']))
        cost=torch.where(has_matches,cost,torch.zeros_like(cost))
        if self.config['candidate_policy']=='neutral_missing':
            # Lack of overlap is not evidence that a surface height is impossible.
            # Missing comparisons use the ray's mean observed cost, never a fake zero.
            observations=stats['comparable'].sum(1,keepdim=True)
            neutral=cost.sum(1,keepdim=True)/observations.clamp_min(1)
            cost=torch.where(stats['comparable'],cost,neutral)
            eligible=torch.ones_like(eligible)
            has_support=any_source.any(1,keepdim=True)
        elif single_supported is not None:
            # A single camera supplies depth evidence but no pairwise color cost.
            reopen = single_supported & (count == 1) & ~eligible
            neutral = cost.sum(1,keepdim=True) / stats['comparable'].sum(1,keepdim=True).clamp_min(1)
            cost = torch.where(reopen, neutral, cost)
            eligible = eligible | reopen
        prior=-.5*((self.height_values-self.config['plane_z'])/25.).square()
        logits=prior[None,:,None,None]-cost/self.config['temperature']+residual
        logits=logits.masked_fill(~eligible,-1e4)
        probs=logits.softmax(1)
        height=(probs*self.height_values[None,:,None,None]).sum(1)
        height=torch.where(has_support[:,0],height,torch.full_like(height,self.config['plane_z']))
        entropy=-(probs*probs.clamp_min(1e-8).log()).sum(1)
        return (height,probs,entropy,logits) if return_logits else (height,probs,entropy)

    def forward(self,inputs,learned=True):
        stats=candidate_statistics(inputs,self.height_values,self.config['match_stride'])
        low,probs,entropy,logits=self.select(stats,learned,return_logits=True)
        h,w=map(int,inputs['target_hw'][0].tolist())
        height=F.interpolate(low[:,None],(h,w),mode='bilinear',align_corners=False)[:,0]
        result=multiview_render(inputs,height)
        plane=multiview_render(inputs,torch.full_like(height,self.config['plane_z']))
        return {**result,'height':height,'plane_rgb':plane['rgb'],'plane_in_bounds':plane['in_bounds'],
                'probabilities':probs,'entropy':entropy,'height_log_probs':logits.log_softmax(1),
                'height_evidence':stats['count'].any(1),
                'multi_support_fraction':stats['comparable'].any(1).float().mean()}
