import sys
import os
from pathlib import Path
os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import unittest
import torch
from check_bev_render_limits import color_medoid


class RenderControlTests(unittest.TestCase):
    def test_color_outlier_and_permutation(self):
        colors=torch.tensor([.2,.3,.9]).reshape(1,3,1,1,1).expand(1,3,3,2,2)
        valid=torch.ones(1,3,2,2,dtype=torch.bool);fill=torch.zeros(1,3,1,1)
        out=color_medoid(colors,valid,fill)
        torch.testing.assert_close(out,torch.full_like(out,.3))
        torch.testing.assert_close(out,color_medoid(colors[:,[2,0,1]],valid[:,[2,0,1]],fill))

    def test_invalid_view_two_way_tie_and_empty(self):
        colors=torch.tensor([.2,.8,0.]).reshape(1,3,1,1,1).expand(1,3,3,2,2)
        valid=torch.ones(1,3,2,2,dtype=torch.bool);valid[:,2]=False
        fill=torch.full((1,3,1,1),.4)
        out=color_medoid(colors,valid,fill)
        torch.testing.assert_close(out,torch.full_like(out,.5))
        valid[:]=False
        torch.testing.assert_close(color_medoid(colors,valid,fill),torch.full_like(out,.4))


if __name__=='__main__':unittest.main()
