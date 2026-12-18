"""Source-only dataset: never opens target images, target depth, or target cameras."""
import numpy as np
from PIL import Image
from .dataset import WHUOMVSDataset, load_frame
from .geometry import resize_intrinsics


def sample_native_depth(depth, valid, output_hw):
    h,w = output_hw
    ih,iw = depth.shape
    yy = np.minimum(((np.arange(h)+.5)*ih/h).astype(np.int64),ih-1)
    xx = np.minimum(((np.arange(w)+.5)*iw/w).astype(np.int64),iw-1)
    value = depth[yy[:,None],xx[None,:]]
    mask = valid[yy[:,None],xx[None,:]] & np.isfinite(value) & (value>0)
    return np.where(mask,value,0).astype(np.float32),mask


class SourceDepthDataset(WHUOMVSDataset):
    def __init__(self, root, manifest, split, image_hw=(96,192), feature_stride=2,
                 include_supervision=True):
        if (feature_stride not in (1,2,4) or len(image_hw)!=2 or
                min(image_hw)<1 or any(s%feature_stride for s in image_hw)):
            raise ValueError('Invalid image size or feature stride')
        super().__init__(root,manifest,split,include_supervision,image_hw,num_views=3)
        self.output_hw = tuple(s//feature_stride for s in image_hw)

    def __getitem__(self,index):
        sample=self.samples[index]
        images, cameras, poses, labels, masks = [],[],[],[],[]
        for rec in sample['sources'][:3]:
            frame=load_frame(self.root/sample['area'],rec,self.include_supervision)
            old_hw=frame['rgb'].shape[:2]
            image=Image.fromarray(frame['rgb']).resize(self.image_hw[::-1],Image.Resampling.BILINEAR)
            images.append(np.asarray(image).transpose(2,0,1).astype(np.float32)/255)
            cameras.append(resize_intrinsics(frame['K'],old_hw,self.image_hw).astype(np.float32))
            poses.append(frame['c2w'].astype(np.float32))
            if self.include_supervision:
                depth,valid=sample_native_depth(frame['depth'],frame['depth_valid'],self.output_hw)
                labels.append(depth);masks.append(valid)
        result=dict(sample_id=sample['sample_id'],area=sample['area'],inputs=dict(images=np.stack(images),
                    K=np.stack(cameras),c2w=np.stack(poses)))
        if self.include_supervision:
            result['supervision']=dict(source_depth=np.stack(labels),source_depth_valid=np.stack(masks))
        return result
