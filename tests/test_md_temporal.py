import argparse
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import torch

from tests.test_md_m2 import Tiny, reference_fixture
from training import train_md_temporal as study
from training.prepare_md_temporal import FILES, notebook

m2 = study.m2


def fixture(root):
    data_root, initial, experiment, reference, data = reference_fixture(root)
    baseline = root/'old.pt';baseline.write_bytes(b'fixture baseline; not used for inference')
    predictions = {part:[dict(id=r['id'],group=r['group'],label=r['label'],score=.8 if r['label'] else .2)
                        for r in data['samples'] if r['partition']==part]
                   for part in ('calibration','external_validation')}
    reference.update(protocol=study.PROTOCOL,
        code_sha256={name:m2.sha256(Path(study.__file__).with_name(name)) for name in FILES},
        baseline=dict(config={},predictions=predictions,evaluation=dict(threshold=.5),checkpoint_sha256=m2.sha256(baseline)))
    m2.write_json(experiment,reference)
    args=argparse.Namespace(data=data_root,output=root/'run',experiment=experiment,initial_dir=initial,
        baseline_checkpoint=baseline,device='cpu',epochs=2,frames=4,size=32,batch_size=2,workers=0,
        seed=42,lr=1e-4,max_hours=1.,smoke=True)
    return args,reference,data


def argv(args,command):
    result=[command]
    for key,value in vars(args).items():
        if key=='smoke':
            if value:result.append('--smoke')
        else:result.extend(['--'+key.replace('_','-'),str(value)])
    return result


class BNModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=torch.nn.Conv3d(3,4,1)
        self.bn=torch.nn.BatchNorm3d(4)
        self.pool=torch.nn.AdaptiveAvgPool3d(1)
        self.fc=torch.nn.Linear(4,1)
    def forward(self,x):return self.fc(self.pool(self.bn(self.stem(x))).flatten(1))


class TemporalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.temp_root=Path(__file__).resolve().parents[1]/'work/md_temporal_tests'
        cls.temp_root.mkdir(parents=True,exist_ok=True)

    def test_positive_clip_hits_annotation_and_unobservable_interval_is_unknown(self):
        row=dict(duration=8.,fps=30.,label=1,intervals=[[2.8,3.4]])
        for seed in range(40):
            start,end,label,hits=study.local_window(row,32,seed)
            self.assertEqual(label,1);self.assertGreater(hits,0)
            self.assertAlmostEqual(end-start,2.)
            self.assertTrue(start<3.4 and end>2.8)
        tiny=dict(duration=2.,fps=1.,label=1,intervals=[[.2,.3]])
        self.assertEqual(study.local_window(tiny,4,42)[2:],(-1,0))
        negative=dict(duration=8.,fps=30.,label=0,intervals=[])
        self.assertEqual(study.local_window(negative,32,42)[2:],(0,0))

    def test_auxiliary_sampling_preserves_main_input_and_is_fit_only(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as tmp:
            args,_,data=fixture(Path(tmp))
            rows=[r for r in data['samples'] if r['partition']=='fit']
            config=dict(seed=42,frames=32,size=160)
            original=m2.Videos(args.data,rows,config,True)
            new=study.TrainingVideos(args.data,rows,config)
            for epoch in (1,8,20):
                original.epoch=new.epoch=epoch
                calls=[]
                for dataset in (original,new):
                    with patch.object(m2.base,'read_clip',return_value=torch.ones(3,4,16,16)) as read:
                        dataset[1];calls.append(read.call_args_list[0])
                self.assertEqual(calls[0],calls[1])
                self.assertEqual(new.auxiliary_settings(1),new.auxiliary_settings(1))
            with self.assertRaisesRegex(ValueError,'fit'):
                study.TrainingVideos(args.data,[next(r for r in data['samples'] if r['partition']=='development')],config)

    def test_auxiliary_adds_gradients_without_extra_bn_or_optimizer_updates(self):
        torch.manual_seed(42);model=BNModel().train();control=copy.deepcopy(model)
        batch=(torch.randn(2,3,4,8,8),torch.tensor([1.,0.]),torch.randn(2,3,4,8,8),torch.tensor([1.,0.]))
        criterion=torch.nn.BCEWithLogitsLoss()
        optimizers=[torch.optim.Adam(m.parameters(),lr=1e-4) for m in (model,control)]
        for m,opt,w in zip((model,control),optimizers,(.5,0.)):
            scaler=torch.amp.GradScaler('cuda',enabled=False)
            study.training_step(m,batch,criterion,opt,scaler,torch.device('cpu'),weight=w)
            self.assertEqual(int(m.bn.num_batches_tracked),1)
            self.assertTrue(m.bn.training)
            self.assertTrue(all(int(v['step'])==1 for v in opt.state.values()))
        self.assertFalse(torch.equal(model.fc.weight,control.fc.weight))

    def test_zero_weight_matches_main_only_update(self):
        torch.manual_seed(11);a=BNModel().train();b=copy.deepcopy(a)
        x=torch.randn(2,3,4,8,8);y=torch.tensor([0.,1.])
        criterion=torch.nn.BCEWithLogitsLoss();oa=torch.optim.Adam(a.parameters(),lr=1e-4);ob=torch.optim.Adam(b.parameters(),lr=1e-4)
        study.training_step(a,(x,y,x.flip(0),y),criterion,oa,torch.amp.GradScaler('cuda',enabled=False),torch.device('cpu'),weight=0.)
        ob.zero_grad(set_to_none=True);criterion(b(x).flatten(),y).backward();ob.step()
        for key in a.state_dict():self.assertTrue(torch.equal(a.state_dict()[key],b.state_dict()[key]),key)

    def test_memory_probe_counts_real_adam_updates_after_a_skipped_step(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as tmp:
            args,reference,data=fixture(Path(tmp));args.arm='md'
            real_step=study.training_step;attempts=0
            def skip_first(*a,**kw):
                nonlocal attempts
                attempts+=1
                if attempts==1:return 0.,0.,0
                return real_step(*a,**kw)
            with patch.object(m2,'r2plus1d_18',Tiny),patch.object(study,'training_step',side_effect=skip_first):
                result=study.memory_check(args,reference,data)
            self.assertEqual(result['optimizer_steps'],2)
            self.assertEqual(result['backward_attempts'],3)

    def test_resume_no_validation_cropping_cache_and_export(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as tmp:
            args,_,_=fixture(Path(tmp))
            with patch.object(m2,'r2plus1d_18',Tiny),patch.object(study.shared,'r2plus1d_18',Tiny):
                study.main(argv(args,'preflight'))
                predict=m2.predict;calls=0
                def interrupted(*a,**kw):
                    nonlocal calls
                    calls+=1
                    if calls==2:raise KeyboardInterrupt()
                    return predict(*a,**kw)
                with patch.object(m2,'predict',side_effect=interrupted):first=study.main(argv(args,'run'))
                self.assertEqual(first['completed_epochs'],1)
                self.assertFalse((args.output/'comparison.json').exists())
                result=study.main(argv(args,'run'))
                self.assertFalse(result['formal_test_evaluated'])
                self.assertEqual(result['threshold_selected_on'],'calibration_only')
                summary=json.loads((args.output/'temporal_aux/training_summary.json').read_text(encoding='utf-8'))
                self.assertEqual(summary['completed_epochs'],2)
                with patch.object(m2,'predict',side_effect=AssertionError('Do not re-evaluate cached results')):
                    self.assertEqual(study.main(argv(args,'run')),result)
            self.assertFalse(study.status(args.output)['runner_active'])
            with zipfile.ZipFile(args.output.parent/'run_weights.zip') as archive:
                self.assertIsNone(archive.testzip())
                self.assertEqual(set(archive.namelist()),{'run/video_only/best.pt','run/temporal_aux/best.pt'})

    def test_notebook_compiles_preserves_progress_and_detaches_background(self):
        codes=[''.join(c['source']) for c in notebook('hash','reference')['cells'] if c['cell_type']=='code']
        for text in codes:compile(text,'Temporal.ipynb','exec')
        self.assertIn('[1/4]',codes[0]);self.assertIn('flush=True',codes[0])
        self.assertIn('resolution_seed42_weights.zip',codes[0])
        self.assertIn('best_epoch12.pt',codes[0]);self.assertNotIn('best_epoch13.pt',codes[0])
        self.assertIn('start_new_session=True',codes[4])
        self.assertNotIn('control-size',''.join(codes))


if __name__=='__main__':unittest.main()
