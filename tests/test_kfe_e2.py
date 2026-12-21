import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch

from tests.test_kfe_video_v2 import fixture
from training import train_kfe_e2 as e2
from training.kfe_person_regions import choose_region,FULL,POLICY
from training.prepare_kfe_e2 import make_notebook


def reference_fixture(root,real=False):
    data=fixture(root,real_videos=real)
    records={r['id']:dict(roi=[.2,0.,.8,1.],video_sha256=r['sha256'],partition=r['partition'],status='person_crop') for r in data['samples']}
    regions=dict(complete=True,source_dataset_sha256=e2.sha256(root/'dataset.json'),
                 detector_sha256='detector',policy=POLICY,records=records,counts={'person_crop':8})
    (root/'regions.json').write_text(json.dumps(regions))
    reference=dict(protocol=e2.PROTOCOL,source_dataset_sha256=e2.sha256(root/'dataset.json'),
                   initial_checkpoint_sha256=data['initial_checkpoint_sha256'],detector_sha256='detector',
                   region_policy=POLICY,regions_sha256=e2.sha256(root/'regions.json'),runtime_sources={})
    (root/'experiment.json').write_text(json.dumps(reference))
    return data,regions,reference


class TinyVideo(torch.nn.Module):
    def __init__(self):
        super().__init__();self.body=torch.nn.Linear(3,4);self.fc=torch.nn.Linear(4,1)
    def forward(self,x):return self.fc(self.body(x.mean(dim=(2,3,4))))


class KfeE2Tests(unittest.TestCase):
    def test_region_policy_keeps_all_samples_and_falls_back_on_ambiguity(self):
        person=dict(box=[.35,.1,.65,.9],score=.9)
        roi,status=choose_region([[person] for _ in range(9)])
        self.assertEqual(status,'person_crop')
        self.assertLess(roi[0],.35);self.assertGreater(roi[2],.65)
        self.assertEqual(choose_region([[] for _ in range(9)]),(FULL,'insufficient_detections'))
        ambiguous=[dict(box=[.05,.1,.35,.9],score=.9),dict(box=[.65,.1,.95,.9],score=.9)]
        self.assertEqual(choose_region([ambiguous]*9),(FULL,'ambiguous_people'))

    def test_full_frame_decode_is_exact_and_crop_changes_spatial_content_only(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);path=root/'stripe.avi'
            writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'MJPG'),10,(80,60))
            self.assertTrue(writer.isOpened())
            for _ in range(20):
                image=np.zeros((60,80,3),dtype=np.uint8);image[:]=[0,0,255];image[:,20:60]=[255,0,0];writer.write(image)
            writer.release()
            full=e2.read_clip(path,0,2,4,32,FULL,flip=True,brightness=.95)
            self.assertTrue(torch.equal(full,e2.base.read_clip(path,0,2,4,32,flip=True,brightness=.95)))
            crop=e2.read_clip(path,0,2,4,32,[.3,0,.7,1])
            rgb=crop*e2.base.STD+e2.base.MEAN
            self.assertGreater(float(rgb[2,:,8:24,12:20].mean()),.9)
            self.assertLess(float(rgb[0,:,8:24,12:20].mean()),.1)
            self.assertTrue(torch.equal(crop[:,0],crop[:,3]))
            with self.assertRaises(ValueError):e2.read_clip(path,0,2,4,32,[.9,0,.1,1])

    def test_arms_share_sources_sampling_and_online_transforms(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);data,regions,_=reference_fixture(root)
            fit=[r for r in data['samples'] if r['partition']=='fit']
            cfg=dict(seed=42,seconds=2.,frames=16,size=160)
            arms=[e2.TrainingClips(root,fit,dict(cfg,arm=arm),regions['records']) for arm in e2.ARMS]
            calls=[]
            def read(*args,**kwargs):calls.append((args,kwargs));return torch.zeros(3,16,160,160)
            for a in arms:
                a.epoch=3
                with patch.object(e2,'read_clip',side_effect=read):a[1]
            self.assertEqual(calls[0][0][:5],calls[1][0][:5])
            self.assertEqual(calls[0][1],calls[1][1])
            self.assertEqual(calls[0][0][-1],FULL)
            self.assertEqual(calls[1][0][-1],[.2,0,.8,1.])

    def test_pair_refuses_different_training_settings(self):
        configs={arm:dict(protocol=e2.PROTOCOL,arm=arm,seed=42) for arm in e2.ARMS}
        e2.check_pair(configs)
        configs['person_region']['seed']=43
        with self.assertRaisesRegex(ValueError,'beyond input region'):e2.check_pair(configs)

    def test_regions_are_frozen_to_data_and_media(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);reference_fixture(root)
            e2.load_data(root,root/'experiment.json',root/'regions.json')
            regions=json.loads((root/'regions.json').read_text());regions['records']['fit_0']['roi']=[0,0,1,1]
            (root/'regions.json').write_text(json.dumps(regions))
            with self.assertRaisesRegex(ValueError,'Frozen regions'):e2.load_data(root,root/'experiment.json',root/'regions.json')

    def test_duration_metrics_include_false_positive_rates_and_80_percent_target(self):
        rows=[dict(id=str(i),duration=d,label=y,score=s) for i,(d,y,s) in enumerate([
            (2.,1,.9),(2.,0,.9),(5.,1,.95),(5.,0,.2)])]
        report=e2.summarize(rows,.8)
        self.assertEqual(report['precision'],2/3)
        self.assertEqual(report['false_positive_rate'],.5)
        self.assertEqual(report['by_duration']['under_3s']['false_positive_rate'],1.)
        rows=[dict(id=str(i),duration=2.,label=int(i<4),score=.9) for i in range(5)]
        self.assertTrue(e2.summarize(rows,.8)['target_met'])

    def test_notebook_cells_compile_and_keep_train_and_roi_stages_separate(self):
        nb=make_notebook('a'*64)
        code=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
        for source in code:compile(source,'E2.ipynb','exec')
        self.assertIn('kfe_person_regions.py',code[1])
        self.assertIn('preview_kfe_e2.py',code[2])
        self.assertIn("'--smoke'",code[3])
        self.assertNotIn("'--smoke'",code[5])

    def test_toy_two_arm_training_and_evaluation_cannot_claim_real_e2(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);data,regions,reference=reference_fixture(root,real=True)
            pair=root/'pair'
            common=dict(data=root,output=pair,arm='full_frame',epochs=1,batch_size=2,workers=0,seed=42,smoke=True)
            with patch.object(e2.base,'build_model',side_effect=lambda _:TinyVideo()),contextlib.redirect_stdout(io.StringIO()):
                for arm in e2.ARMS:
                    args=SimpleNamespace(**dict(common,output=pair/arm,arm=arm))
                    e2.train(args,data,regions,reference,torch.device('cpu'))
                    saved=(pair/arm/'best.pt').read_bytes()
                    e2.train(args,data,regions,reference,torch.device('cpu'))
                    self.assertEqual(saved,(pair/arm/'best.pt').read_bytes())
                e2.evaluate(SimpleNamespace(**common),data,regions,reference,torch.device('cpu'))
            result=json.loads((pair/'pair_summary.json').read_text())
            self.assertFalse(result['complete']);self.assertTrue(result['smoke'])
            self.assertFalse(result['formal_test_evaluated'])
            self.assertEqual(result['models']['full_frame']['fixed_08']['videos'],2)
            self.assertTrue((pair/'report.html').is_file())
            for arm in e2.ARMS:
                report=json.loads((pair/arm/'report.json').read_text())
                self.assertIsNone(report['threshold'])
                self.assertEqual(report['threshold_selected_on'],'calibration_only')


if __name__=='__main__':unittest.main()
