import argparse
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import torch

from tests.test_kfe_video_v2 import fixture as kfe_fixture
from tests.test_md_m1 import fixture as ssl_fixture
from training import cvcspc_data as poses,train_cvcspc as study
from training.prepare_cvcspc import FILES,notebook


class TinyImage(torch.nn.Module):
    def __init__(self,initial=None):
        super().__init__()
        self.stem=torch.nn.Sequential(torch.nn.Conv2d(3,4,1),torch.nn.BatchNorm2d(4),torch.nn.ReLU(),torch.nn.AdaptiveAvgPool2d(1))
        self.expand=torch.nn.Linear(4,512);self.fc=torch.nn.Identity()
    def forward(self,x):return self.fc(self.expand(self.stem(x).flatten(1)))


def fixture(root):
    m0=root/'m0';m0.mkdir();source=ssl_fixture(m0)
    for row in source['samples']:row.update(width=64,height=64)
    study.shared.write_json(m0/'dataset.json',source)
    manifest=poses.make_manifest(m0);study.shared.write_json(root/'pose_manifest.json',manifest)
    data=root/'data';data.mkdir();labeled=kfe_fixture(data,real_videos=True)
    reference=dict(protocol=poses.PROTOCOL,visual_review=dict(approved=True),
        m0_dataset_sha256=study.shared.sha256(m0/'dataset.json'),pose_manifest_sha256=study.shared.sha256(root/'pose_manifest.json'),
        labeled_dataset_sha256=study.shared.sha256(data/'dataset.json'),original_ids=sorted(r['id'] for r in labeled['samples']),
        protected_source_components=['heldout'],historical_rgb_candidates=[],
        code_sha256={n:study.shared.sha256(Path(study.__file__).with_name(n)) for n in FILES})
    ref=root/'experiment.json';study.shared.write_json(ref,reference)
    args=argparse.Namespace(m0=m0,data=data,output=root/'run',reference=ref,device='cpu',workers=0,max_hours=1.,smoke=True)
    return args,reference,manifest,labeled


class CVCSPCTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.temp_root=Path(__file__).resolve().parents[1]/'work/cvcspc_tests';cls.temp_root.mkdir(parents=True,exist_ok=True)

    def test_trajectory_orientation_affine_invariance_and_degeneracy(self):
        curve=np.r_[np.linspace(10,50,40),np.linspace(50,10,40)]
        a=poses.normalized_elevation(curve,'peak')
        b=poses.normalized_elevation(500-3*curve,'trough')
        self.assertTrue(np.allclose(a,b));self.assertEqual(float(a.max()),180.)
        self.assertEqual(float(a.min()),-180.)
        self.assertGreater(a[0],a[40])
        for curve in ([1]*80,[float('nan')]*80):
            with self.assertRaises(ValueError):poses.normalized_elevation(curve,'peak')

    def test_triplets_are_cross_source_same_partition_and_gap_checked(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as tmp:
            _,_,manifest,_=fixture(Path(tmp))
            for partition in ('ssl_train','ssl_validation'):
                rows=[r for r in manifest['samples'] if r['partition']==partition]
                for seed in range(50):
                    index=seed%len(rows);pair=poses.triplet(rows,index,seed)
                    self.assertEqual(pair,poses.triplet(rows,index,seed))
                    self.assertNotEqual(rows[index]['group'],rows[pair['peer_index']]['group'])
                    self.assertLessEqual(pair['positive_distance'],15.)
                    a,p,n=pair['elevations'];self.assertGreaterEqual(min(abs(a-n),abs(p-n)),30.)
            bad=copy.deepcopy(rows);bad[1]['partition']='ssl_train'
            with self.assertRaisesRegex(ValueError,'64 attempts'):poses.triplet(bad,0,42)
            self.assertFalse(any(k in r for r in manifest['samples'] for k in ('label','intervals')))

    def test_input_guard_rejects_unreviewed_or_protected_sources(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as tmp:
            args,ref,_,_=fixture(Path(tmp));study.load_inputs(args,ref)
            bad=copy.deepcopy(ref);bad['visual_review']['approved']=False
            with self.assertRaisesRegex(ValueError,'reviewed'):study.load_inputs(args,bad)
            bad=copy.deepcopy(ref);bad['protected_source_components']=['0']
            with self.assertRaisesRegex(ValueError,'Protected'):study.load_inputs(args,bad)

    def test_cache_checksums_fixed_monitor_and_epoch_specific_training(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as tmp:
            args,ref,manifest,_=fixture(Path(tmp));args.output.mkdir();config=study.settings(args,ref)
            study.cache_ssl(args,manifest['samples'],config,study.Budget(args.output,1))
            rows=[r for r in manifest['samples'] if r['partition']=='ssl_train']
            train=study.Triplets(args.output/'ssl_frames',rows,True);valid=study.Triplets(args.output/'ssl_frames',rows,False)
            a=valid[0];valid.epoch=12;self.assertTrue(torch.equal(a,valid[0]))
            a=train[0];train.epoch=12;self.assertFalse(torch.equal(a,train[0]))
            pair=poses.triplet(rows,0,42+7000001);name=f"{pair['frame_indices'][0]:06}.jpg"
            (args.output/'ssl_frames'/rows[0]['id']/name).write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError,'changed'):valid[0]

    def test_encoder_feature_extraction_is_frozen_label_independent_and_cached(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as tmp:
            args,ref,_,data=fixture(Path(tmp));args.output.mkdir();config=study.settings(args,ref)
            model=TinyImage();path=Path(tmp)/'encoder.pt';torch.save(dict(model=model.state_dict()),path)
            before=study.shared.sha256(path);rows=data['samples'][:2]
            with patch.object(study,'build_encoder',TinyImage),patch.object(study.poses,'read_frames',wraps=study.poses.read_frames) as decode:
                root,_=study.feature_cache(args,config,'test',path,rows,study.Budget(args.output,1))
                self.assertEqual(decode.call_count,2)
                for call in decode.call_args_list:self.assertGreater(len(call.args[1]),1)
                changed=[dict(r,label=1-r['label'],intervals=[]) for r in rows]
                with patch.object(study.poses,'read_frames',side_effect=AssertionError('Reuse feature cache')):
                    study.feature_cache(args,config,'test',path,changed,study.Budget(args.output,1))
            self.assertEqual(study.shared.sha256(path),before)
            item=torch.load(next(root.glob('*.pt')),weights_only=True)
            self.assertEqual(tuple(item['features'].shape),(8,512));self.assertEqual(item['features'].dtype,torch.float16)

    def test_paired_pipeline_resumes_without_ssl_retraining_and_exports_models(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as tmp:
            args,ref,_,_=fixture(Path(tmp));ssl,data=study.load_inputs(args,ref);cfg=study.settings(args,ref)
            args.output.mkdir();torch.manual_seed(42)
            with patch.object(study,'build_encoder',TinyImage):
                plan=study.preflight(args,cfg,ref);self.assertEqual(plan['optimizer_steps'],2)
                study.shared.write_json(args.output/'plan.json',dict(config=cfg,memory_probe=plan))
                actual=study.Budget.check
                def stop_after_ssl(clock):
                    actual(clock)
                    if (args.output/'ssl/training_summary.json').is_file():raise study.StopRun('test interruption')
                with patch.object(study.Budget,'check',stop_after_ssl):result=study.run(args,ref,ssl,data,cfg)
                self.assertIn('interruption',result['status']);self.assertFalse((args.output/'comparison.json').exists())
                with patch.object(study,'ssl_pass',side_effect=AssertionError('Do not repeat completed SSL')):
                    result=study.run(args,ref,ssl,data,cfg)
                self.assertTrue(result['same_head_initialization']);self.assertFalse(result['formal_test_evaluated'])
                self.assertEqual(result['threshold_selected_on'],'calibration_only')
                self.assertTrue(all(result['results'][a]['threshold'] is None for a in study.ARMS))
                with patch.object(study,'evaluate',side_effect=AssertionError('Do not repeat calibration')):
                    self.assertEqual(study.run(args,ref,ssl,data,cfg),result)
            with zipfile.ZipFile(args.output.parent/'run_weights.zip') as z:
                self.assertIsNone(z.testzip());self.assertEqual(len(z.namelist()),4)
                self.assertTrue(any(n.endswith('ssl/initial.pt') for n in z.namelist()))
            with zipfile.ZipFile(args.output.parent/'run_reports.zip') as z:
                self.assertIsNone(z.testzip());self.assertFalse(any('/features/' in n or '/ssl_frames/' in n for n in z.namelist()))

    def test_budget_pause_lock_and_notebook_background_workflow(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as tmp:
            root=Path(tmp);clock=study.Budget(root,1)
            (root/'pause_requested').write_text('pause')
            with self.assertRaisesRegex(study.StopRun,'pause'):clock.check()
            (root/'pause_requested').unlink();clock.limit=-1
            with self.assertRaisesRegex(study.StopRun,'budget'):clock.check()
            with study.shared.pair_lock(root):self.assertTrue(study.shared.status(root)['runner_active'])
        codes=[''.join(c['source']) for c in notebook('code','ref')['cells'] if c['cell_type']=='code']
        for code in codes:compile(code,'CVCSPC.ipynb','exec')
        self.assertEqual(len(codes),9);self.assertIn('flush=True',codes[0]);self.assertIn('TEMP-FILE-STATION',codes[0])
        self.assertIn('start_new_session=True',codes[6]);self.assertNotIn('pip install torch',''.join(codes))

    def test_epoch_with_all_optimizer_updates_skipped_is_rejected(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as tmp:
            args,ref,manifest,_=fixture(Path(tmp));args.output.mkdir();config=study.settings(args,ref)
            clock=study.Budget(args.output,1);study.cache_ssl(args,manifest['samples'],config,clock)
            sets=[study.Triplets(args.output/'ssl_frames',[r for r in manifest['samples'] if r['partition']==p],p=='ssl_train')
                  for p in ('ssl_train','ssl_validation')]
            with patch.object(torch.optim.Adam,'step',return_value=None),self.assertRaisesRegex(ValueError,'No optimizer update'):
                study.train_stage(args,config,'ssl',TinyImage(),*sets,clock,None)
            summary=json.loads((args.output/'ssl/training_summary.json').read_text())
            self.assertEqual(summary['completed_epochs'],0)
            self.assertFalse((args.output/'ssl/best.pt').exists())


if __name__=='__main__':unittest.main()
