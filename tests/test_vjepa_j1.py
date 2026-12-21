import argparse
import copy
import hashlib
import io
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import torch

from training import train_vjepa_j1 as j1
from training.prepare_vjepa_j1 import notebook,j0_control,ROOT
from tests.test_kfe_video_v2 import fixture
from tests import test_vjepa_j0 as j0tests
from tests.test_vjepa_probe import TinyVideo


class J1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.root=ROOT/'work/vjepa_j1_tests';cls.root.mkdir(exist_ok=True)

    def setup(self,root):
        data=fixture(root);ref=dict(protocol=j1.PROTOCOL,code_sha256={},probe_reference={},encoder_sha256='frozen',
            labeled_dataset_sha256=j1.shared.sha256(root/'dataset.json'),original_ids=sorted(r['id'] for r in data['samples']),
            common_recipe=dict(epochs=10,frames=32,size=384),historical_rgb_candidates=[],
            augmentation=j1.AUGMENTATION,baseline_files={})
        for part in ('calibration','external_validation'):
            p=root/'j0_reference'/(part+'_predictions.json');p.parent.mkdir(exist_ok=True)
            rows=[dict(id=r['id'],group=r['group'],label=r['label'],score=.2+.6*r['label']) for r in data['samples'] if r['partition']==part]
            j1.shared.save_json(p,rows);ref['baseline_files'][p.relative_to(root).as_posix()]=j1.shared.sha256(p)
        j1.shared.save_json(root/'experiment.json',ref)
        args=argparse.Namespace(assets=root,data=root,output=root/'run',reference=root/'experiment.json',
            device='cpu',workers=0,max_hours=2.,smoke=True)
        return args,ref,data

    def test_clip_transform_preserves_time_padding_and_identity(self):
        raw=torch.full((3,4,8,8),114/255)
        content=torch.linspace(.1,.8,3*6*4).reshape(3,1,6,4).expand(-1,4,-1,-1)
        raw[:,:,1:7,2:6]=content
        params=dict(identity=False,flip=True,brightness=1.05,contrast=.95,saturation=1.1)
        result=j1.augment(raw,params,(1,2,6,4))
        self.assertTrue(torch.equal(result[:,0],result[:,3]))
        self.assertTrue(torch.equal(result[:,:,:1],raw[:,:,:1]))
        self.assertTrue(torch.equal(result[:,:,:,:2],raw[:,:,:,:2]))
        self.assertFalse(torch.equal(result,raw))
        self.assertTrue(torch.equal(j1.augment(raw,dict(params,identity=True),(1,2,6,4)),raw))
        self.assertGreaterEqual(result.min().item(),0);self.assertLessEqual(result.max().item(),1)

    def test_rng_is_label_independent_and_does_not_change_model_rng(self):
        random.seed(17);torch.manual_seed(17);py=random.getstate();tr=torch.get_rng_state()
        first=j1.augmentation_parameters('same_id',1)
        self.assertEqual(first,j1.augmentation_parameters('same_id',1))
        self.assertNotEqual(first,j1.augmentation_parameters('same_id',2))
        self.assertEqual(py,random.getstate());self.assertTrue(torch.equal(tr,torch.get_rng_state()))
        row=dict(id='same_id',partition='fit',path='video.mp4',duration=2.,label=0)
        ds=j1.Videos(Path('.'),[row,dict(row,label=1)],dict(frames=32,size=384),training=True)
        with patch.object(j1.shared.base,'read_clip',side_effect=j0tests.J0Tests.clips),patch.object(j1,'content_box',return_value=(0,0,16,16)):
            self.assertTrue(torch.equal(ds[0][0],ds[1][0]))

    def test_evaluation_is_exactly_j0_input_and_fit_only(self):
        row=dict(id='dev',partition='development',path='video.mp4',duration=5.,label=1)
        cfg=dict(frames=32,size=384)
        with self.assertRaisesRegex(ValueError,'fit-only'):j1.Videos(Path('.'),[row],cfg,training=True)
        ds=j1.Videos(Path('.'),[row],cfg)
        with patch.object(j1.shared.base,'read_clip',side_effect=j0tests.J0Tests.clips),patch.object(j1,'augmentation_parameters',side_effect=AssertionError('No eval augmentation')):
            self.assertTrue(torch.equal(ds[0][0],j1.baseline.Videos(Path('.'),[row],cfg)[0][0]))
            ds.epoch=10;self.assertTrue(torch.equal(ds[0][0],j1.baseline.Videos(Path('.'),[row],cfg)[0][0]))

    def test_original_filter_and_frozen_baseline_rejection(self):
        with tempfile.TemporaryDirectory(dir=self.root) as folder:
            root=Path(folder);args,ref,data=self.setup(root)
            extra=copy.deepcopy(data['samples'][0]);extra.update(id='aug',augmentation=True,path='aug.mp4')
            (root/'aug.mp4').write_bytes(b'variant');extra['sha256']=j1.shared.sha256(root/'aug.mp4');data['samples'].append(extra)
            j1.shared.save_json(root/'dataset.json',data);ref['labeled_dataset_sha256']=j1.shared.sha256(root/'dataset.json');j1.shared.save_json(args.reference,ref)
            with patch.object(j1.probe,'verify_assets',return_value={}):
                _,loaded=j1.load_inputs(args);self.assertEqual(len(loaded['samples']),8)
                (root/'j0_reference/calibration_predictions.json').write_text('[]')
                with self.assertRaisesRegex(ValueError,'baseline file changed'):j1.load_inputs(args)

    def test_formal_initialization_and_recipe_guard(self):
        with tempfile.TemporaryDirectory(dir=self.root) as folder:
            args,ref,_=self.setup(Path(folder));model=j1.Model(TinyVideo())
            old=j1.configuration(args,ref,model);ref['j0_baseline']=dict(config=dict(old,epochs=20,arm='J0'))
            args.smoke=False
            config=j1.configuration(args,ref,model);self.assertEqual(config['epochs'],10)
            ref['j0_baseline']['config']['initial_head_sha256']='changed'
            with self.assertRaisesRegex(ValueError,'initial_head_sha256'):j1.configuration(args,ref,model)

    def test_pause_resume_matches_uninterrupted_and_exports(self):
        with tempfile.TemporaryDirectory(dir=self.root) as folder:
            root=Path(folder);args,ref,data=self.setup(root);triplet=[torch.randn(3,2,16,16) for _ in range(3)]
            class PausingBudget(j1.Budget):
                def check(self):
                    self.calls=getattr(self,'calls',0)+1
                    if self.calls==3:raise j1.StopRun('test pause')
                    super().check()
            with patch.object(j1.probe,'build_encoder',side_effect=lambda *a:TinyVideo()),patch.object(j1.shared.base,'read_clip',side_effect=j0tests.J0Tests.clips),patch.object(j1,'content_box',return_value=(0,0,16,16)),patch.object(j1.probe,'read_inputs',return_value=([],triplet)):
                plan=j1.preflight(args,ref,data);self.assertEqual(plan['classification_batch4']['steps'],2);self.assertEqual(plan['md_batch4']['steps'],2)
                with patch.object(j1,'Budget',PausingBudget):j1.train(args,ref,data)
                self.assertEqual(j1.probe.read_json(args.output/'training_summary.json')['completed_epochs'],1)
                self.assertFalse((args.output/'evaluation.json').exists())
                resumed=j1.train(args,ref,data);scores=j1.probe.read_json(args.output/'external_validation_predictions.json')
                self.assertFalse(resumed['j0_comparison']['eligible']);self.assertEqual(resumed['threshold_selected_on'],'calibration_only')
                self.assertEqual([h['optimizer_steps'] for h in j1.probe.read_json(args.output/'history.json')],[1,1])
                with patch.object(j1,'predict',side_effect=AssertionError('No retuning')):self.assertEqual(j1.train(args,ref,data),resumed)
                with zipfile.ZipFile(root/'run_reports.zip') as z:self.assertIsNone(z.testzip());self.assertIn('run/report.html',z.namelist())
                with zipfile.ZipFile(root/'run_weights.zip') as z:self.assertNotIn('run/last_state.pt',z.namelist())
                (root/'run_reports.zip').unlink()
                with patch.object(j1,'predict',side_effect=AssertionError('Re-export only')):j1.train(args,ref,data)
                args.output=root/'uninterrupted';j1.preflight(args,ref,data);j1.train(args,ref,data)
                self.assertEqual(scores,j1.probe.read_json(args.output/'external_validation_predictions.json'))
                args.output=root/'expired';args.max_hours=1e-12;j1.preflight(args,ref,data);j1.train(args,ref,data)
                self.assertFalse((args.output/'evaluation.json').exists());self.assertIn('budget_stopped',j1.probe.read_json(args.output/'run_state.json')['status'])

    def test_zero_optimizer_updates_cannot_pass_preflight(self):
        with tempfile.TemporaryDirectory(dir=self.root) as folder:
            args,ref,data=self.setup(Path(folder))
            with patch.object(j1.probe,'build_encoder',side_effect=lambda *a:TinyVideo()),patch.object(j1.shared.base,'read_clip',side_effect=j0tests.J0Tests.clips),patch.object(j1,'content_box',return_value=(0,0,16,16)),patch.object(torch.optim.AdamW,'step',return_value=None):
                with self.assertRaisesRegex(ValueError,'No real batch4 classification updates'):j1.preflight(args,ref,data)

    def test_formal_comparison_and_no_valid_threshold_search(self):
        with tempfile.TemporaryDirectory(dir=self.root) as folder:
            root=Path(folder)
            _,_,data=self.setup(root)
            rows={part:j1.probe.read_json(root/'j0_reference'/(part+'_predictions.json')) for part in ('calibration','external_validation')}
            control=dict(observed_training_epochs=20,selected_epoch=10,config=dict(epochs=20),
                evaluation=dict(threshold=.5,**{part:j1.shared.targeted_metrics(v,.5) for part,v in rows.items()}))
            result={part:j1.shared.targeted_metrics(v,control['evaluation']['threshold']) for part,v in rows.items()};result['threshold']=control['evaluation']['threshold']
            args=argparse.Namespace(smoke=False,reference=root/'experiment.json',output=root)
            with patch.object(j1.shared.base,'select_threshold',side_effect=AssertionError('Do not tune on valid')):
                comparison=j1.comparison(dict(j0_baseline=control),rows,result,args)
            self.assertTrue(comparison['eligible']);self.assertTrue(all(v==0 for v in comparison['results']['external_validation']['J1_minus_J0'].values()))

    def test_j0_prefix_requires_the_available_checkpoint_to_be_prefix_best(self):
        with tempfile.TemporaryDirectory(dir=self.root) as folder:
            root=Path(folder);reference=dict(common_recipe=dict(epochs=20))
            config=dict(epochs=20,smoke=False,arm='J0',md_adaptation=False,downstream_augmentation='none')
            raw=io.BytesIO();torch.save(dict(config=config,epoch=10),raw);weight=raw.getvalue()
            predictions=[dict(id=str(i),label=int(i>=10),score=.9 if i>=10 else .1) for i in range(20)]
            evaluation=dict(selected_epoch=10,best_delta_sha256=hashlib.sha256(weight).hexdigest(),threshold=.9,
                **{part:j1.shared.targeted_metrics(predictions,.9) for part in ('calibration','external_validation')})
            history=[dict(epoch=e,optimizer_steps=199,development=dict(average_precision=.9 if e==10 else .8)) for e in range(1,21)]
            entries={'experiment.json':reference,'config.json':config,'evaluation.json':evaluation,'history.json':history,
                'training_summary.json':dict(status='complete',completed_epochs=20,selected_epoch=10),
                **{p+'_predictions.json':predictions for p in ('calibration','external_validation')}}
            with zipfile.ZipFile(root/'reports.zip','w') as z:
                for name,value in entries.items():z.writestr('j0_seed42/'+name,json.dumps(value))
            with zipfile.ZipFile(root/'weights.zip','w') as z:
                z.writestr('j0_seed42/best.pt',weight);z.writestr('j0_seed42/config.json',json.dumps(config));z.writestr('j0_seed42/evaluation.json',json.dumps(evaluation))
            control,_=j0_control(root/'reports.zip',root/'weights.zip',reference)
            self.assertEqual(control['config']['epochs'],20);self.assertEqual(control['comparison_epochs'],10)
            history[4]['development']['average_precision']=.95
            with zipfile.ZipFile(root/'reports.zip','w') as z:
                for name,value in entries.items():z.writestr('j0_seed42/'+name,json.dumps(value))
            with self.assertRaisesRegex(ValueError,'prefix best'):j0_control(root/'reports.zip',root/'weights.zip',reference)

    def test_notebook_ten_epochs_two_hours_and_original_resources(self):
        book=notebook('code','ref');codes=[''.join(c['source']) for c in book['cells'] if c['cell_type']=='code']
        self.assertEqual(len(codes),7)
        for c in codes:compile(c,'VJEPA_J1.ipynb','exec')
        self.assertIn("PROJECT=BASE/'fitguide_vjepa_j1'",codes[0]);self.assertIn("ASSETS=BASE/'fitguide_vjepa_probe'",codes[0])
        self.assertIn('baseline_files',codes[0]);self.assertIn("SCRIPT=PROJECT/'train_vjepa_j1.py'",codes[1])
        self.assertIn('MAX_HOURS=2.0',codes[3]);self.assertIn("RUN=PROJECT/'runs/j1_seed42'",codes[3])
        self.assertIn('start_new_session=True',codes[4]);self.assertNotIn('固定20轮',''.join(''.join(c['source']) for c in book['cells']))


if __name__=='__main__':unittest.main()
