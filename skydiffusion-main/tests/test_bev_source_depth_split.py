"""Spatial split, held-out evaluation, and synthetic checkpoint round-trip checks."""
import json
from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault('MKL_THREADING_LAYER','SEQUENTIAL')
os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR','1')
import cv2
import numpy as np
from PIL import Image
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.prepare_source_depth_split import box_gap, choose_partition, audit_partition
from bev.source_depth import SourceDepthNet
import bev_source_depth_train as entry


def group(index):
    return dict(sample_id='area1_%d'%index,area='area1',
                sources=[dict(id=index*3+j,camera_id=j+4,name='%d_%d.png'%(index,j)) for j in range(3)],
                target=dict(id=1000+index,camera_id=3,name='missing_%d.png'%index))


def geometry(samples,centers):
    return {(s['area'],r['name']):dict(xy_box=[x-2,0,x+2,4])
            for s,x in zip(samples,centers) for r in s['sources']}


class SpatialSplitTests(unittest.TestCase):
    def test_rectangle_distance_and_touching(self):
        self.assertEqual(box_gap([0,0,2,2],[2,1,4,2]),0)
        self.assertEqual(box_gap([0,0,2,2],[5,6,7,8]),5)

    def test_buffer_groups_are_removed_without_losing_holdout(self):
        samples=[group(i) for i in range(5)]
        footprints=geometry(samples,[0,6,12,18,24])
        train,holdout,buffer,_=choose_partition(samples,footprints,1,5)
        self.assertEqual((len(train),len(holdout),len(buffer)),(3,1,1))
        audit_partition(train,holdout,footprints,5)
        self.assertEqual(len({s['sample_id'] for s in train+holdout+buffer}),5)

    def test_shared_source_file_cannot_pass_even_with_zero_requested_gap(self):
        a,b=group(0),group(1)
        b['sources'][0]=a['sources'][0]
        footprints=geometry([a,b],[0,100])
        with self.assertRaisesRegex(ValueError,'leakage'):
            audit_partition([a],[b],footprints,0)

    def test_no_independent_training_data_is_an_error(self):
        samples=[group(i) for i in range(4)]
        with self.assertRaisesRegex(ValueError,'No spatially separated'):
            choose_partition(samples,geometry(samples,[0,1,2,3]),1,20)

    def test_deterministic_under_manifest_reordering(self):
        samples=[group(i) for i in range(8)]
        footprints=geometry(samples,list(range(0,800,100)))
        first=choose_partition(samples,footprints,2,20)
        second=choose_partition(samples[::-1],footprints,2,20)
        for a,b in zip(first[:3],second[:3]):
            self.assertEqual([s['sample_id'] for s in a],[s['sample_id'] for s in b])


class EvaluationEntryTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        s=group(0)
        self.train=self.root/'train.json'
        entry.write_json(self.train,dict(schema_version=1,split='train',samples=[s],partition=dict(role='train')))
        self.holdout=self.root/'holdout.json'
        entry.write_json(self.holdout,dict(schema_version=1,split='train',samples=[s],
            partition=dict(role='holdout',expected_train_manifest_sha256=entry.digest(self.train))))
        model=SourceDepthNet(4,12,5,4,1)
        self.checkpoint=self.root/'untrained_fixture.pt'
        torch.save(dict(kind='source_depth_v1',step=0,model_config=model.config,model=model.state_dict(),
                        contract=dict(image_hw=[8,12],manifest_sha256=entry.digest(self.train),root=str(self.root.resolve()))),self.checkpoint)
        for folder in ('images','cams','depths'):(self.root/'area1'/folder).mkdir(parents=True)
        camera='Twc XrightYup\n1 0 0 0\n0 1 0 0\n0 0 1 10\n0 0 0 1\n8 0 5.5\n0 8 3.5\n0 0 1\n'
        for r in s['sources']:
            name=Path(r['name'])
            Image.new('RGB',(12,8),(40,80,120)).save(self.root/'area1'/'images'/name)
            (self.root/'area1'/'cams'/name.with_suffix('.txt')).write_text(camera)
            self.assertTrue(cv2.imwrite(str(self.root/'area1'/'depths'/name.with_suffix('.exr')),np.full((8,12),8,np.float32)))

    def command(self,mode,manifest,output,checkpoint=True):
        args=['bev_source_depth_train.py',mode,'--root',str(self.root),'--manifest',str(manifest),
              '--output',str(output),'--device','cpu','--limit','0']
        if checkpoint:args+=['--checkpoint',str(self.checkpoint)]
        return args

    def test_evaluation_reads_labels_only_for_metrics_and_never_backpropagates(self):
        out=self.root/'evaluation'
        original=SourceDepthNet.forward
        def check_inputs(model,inputs):
            self.assertEqual(set(inputs),{'images','K','c2w'})
            self.assertFalse(torch.is_grad_enabled())
            return original(model,inputs)
        with patch.object(sys,'argv',self.command('evaluate',self.holdout,out)), \
             patch.object(SourceDepthNet,'forward',check_inputs), \
             patch.object(torch.Tensor,'backward',side_effect=AssertionError('No training allowed')):
            entry.main()
        metrics=json.loads((out/'evaluation.json').read_text())
        self.assertEqual(metrics['valid_pixels'],3*8*12)
        self.assertEqual(set(metrics['by_area']),{'area1'})
        self.assertFalse(metrics['gt_depth_in_model_inputs'])
        self.assertTrue((out/'evaluation_step_0000'/'0000.png').is_file())

    def test_wrong_training_manifest_rejected(self):
        spec=json.loads(self.holdout.read_text());spec['partition']['expected_train_manifest_sha256']='wrong'
        entry.write_json(self.holdout,spec)
        out=self.root/'rejected'
        with patch.object(sys,'argv',self.command('evaluate',self.holdout,out)),self.assertRaises(SystemExit):
            entry.main()
        self.assertFalse(out.exists())

    def test_holdout_cannot_be_used_to_train(self):
        out=self.root/'rejected'
        with patch.object(sys,'argv',self.command('train',self.holdout,out,False)),self.assertRaises(SystemExit):
            entry.main()
        self.assertFalse(out.exists())

    def test_multiscale_checkpoint_roundtrip_through_cli(self):
        # A disposable synthetic run exercises the real trainer and resume path.
        out = self.root / 'multiscale'
        common = self.command('train', self.train, out, checkpoint=False)
        common += ['--architecture', 'multiscale', '--height', '8', '--width', '12',
                   '--channels', '4', '--depth-bins', '5', '--depth-min', '4', '--depth-max', '12']
        self.checkpoint = out / 'last.pt'
        for args in (common + ['--steps', '1'],
                     common + ['--resume', str(self.checkpoint), '--steps', '2']):
            with patch.object(sys, 'argv', args), redirect_stdout(StringIO()):
                entry.main()
        saved = torch.load(self.checkpoint, map_location='cpu')
        self.assertEqual(saved['kind'], 'source_depth_multiscale_v1')
        self.assertEqual(saved['step'], 2)
        with self.assertRaisesRegex(ValueError, 'contains multiscale'):
            entry.select_architecture('baseline', saved)

        # No architecture flag: both commands must restore the correct class.
        evaluated, predicted = self.root / 'evaluated', self.root / 'predicted'
        with patch.object(sys, 'argv', self.command('evaluate', self.holdout, evaluated)), redirect_stdout(StringIO()):
            entry.main()
        with patch.object(sys, 'argv', self.command('predict', self.holdout, predicted)), \
             patch('cv2.imread', side_effect=AssertionError('Prediction tried to read depth')), redirect_stdout(StringIO()):
            entry.main()
        with np.load(predicted / '0000.npz') as source_only, \
             np.load(evaluated / 'evaluation_step_0002' / '0000.npz') as supervised:
            np.testing.assert_array_equal(source_only['depth'], supervised['depth'])


if __name__=='__main__':
    unittest.main()
