import argparse
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import torch

from training import train_vjepa_j0 as j0
from training.prepare_vjepa_j0 import notebook
from tests.test_kfe_video_v2 import fixture
from tests.test_vjepa_probe import TinyVideo


class J0Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.root=Path(__file__).resolve().parents[1]/'work/vjepa_j0_tests'
        cls.root.mkdir(exist_ok=True)

    def args(self,root):
        return argparse.Namespace(assets=root,data=root,output=root/'run',reference=root/'experiment.json',
            device='cpu',workers=0,max_hours=4.,smoke=True)

    def setup_data(self,root):
        data=fixture(root)
        ref=dict(protocol=j0.PROTOCOL,code_sha256={},probe_reference={},encoder_sha256='frozen',
            labeled_dataset_sha256=j0.shared.sha256(root/'dataset.json'),original_ids=sorted(r['id'] for r in data['samples']),
            common_recipe=dict(epochs=20,frames=32,size=384),historical_rgb_candidates=[])
        j0.shared.save_json(root/'experiment.json',ref)
        return ref,data

    @staticmethod
    def clips(*args,**kwargs):
        # Nontrivial channel/time differences exercise features and real gradients.
        raw=torch.linspace(.1,.9,3*2*16*16).reshape(3,2,16,16)
        return (raw-j0.shared.base.MEAN)/j0.shared.base.STD

    def test_identical_full_video_inputs_no_augmentation(self):
        row=dict(path='video.mp4',label=1,duration=5.,intervals=[[1.,1.1]])
        ds=j0.Videos(Path('.'),[row],dict(frames=32,size=384))
        with patch.object(j0.shared.base,'read_clip',side_effect=self.clips) as read:
            x,y=ds[0];ds.epoch=20;again,_=ds[0]
        self.assertTrue(torch.equal(x,again));self.assertEqual(y.item(),1.)
        self.assertEqual(read.call_args.args,(Path('video.mp4'),0.,5.,32,384))
        self.assertEqual(read.call_args.kwargs,{})
        raw=self.clips()*j0.shared.base.STD+j0.shared.base.MEAN
        self.assertTrue(torch.allclose(x,(raw-j0.probe.MEAN)/j0.probe.STD))

    def test_originals_only_and_wrong_manifest_rejected(self):
        with tempfile.TemporaryDirectory(dir=self.root) as folder:
            root=Path(folder);ref,data=self.setup_data(root);args=self.args(root)
            extra=copy.deepcopy(data['samples'][0]);extra.update(id='aug',augmentation=True,path='aug.mp4')
            (root/'aug.mp4').write_bytes(b'augmented')
            extra['sha256']=j0.shared.sha256(root/'aug.mp4');data['samples'].append(extra)
            j0.shared.save_json(root/'dataset.json',data);ref['labeled_dataset_sha256']=j0.shared.sha256(root/'dataset.json')
            j0.shared.save_json(args.reference,ref)
            with patch.object(j0.probe,'verify_assets',return_value={}):
                _,loaded=j0.load_inputs(args)
                self.assertEqual(len(loaded['samples']),8)
                self.assertTrue(all(not r['augmentation'] for r in loaded['samples']))
                (root/'dataset.json').write_text('{}')
                with self.assertRaisesRegex(ValueError,'differs'):j0.load_inputs(args)

    def test_delta_reconstruction_requires_exact_recipe_and_trainable_keys(self):
        model=j0.Model(TinyVideo());j0.probe.configure_scope(model.encoder,'last2')
        config=dict(encoder_sha256='frozen');state=j0.delta_checkpoint(model,config,1)
        frozen=j0.probe.frozen_hash(model.encoder)
        with torch.no_grad():
            for p in model.parameters():
                if p.requires_grad:p.add_(.1)
        j0.restore_delta(model,state,config)
        self.assertEqual(j0.state_hash(model.head.state_dict()),j0.state_hash(state['head']))
        self.assertEqual(j0.probe.frozen_hash(model.encoder),frozen)
        with self.assertRaisesRegex(ValueError,'recipe'):j0.restore_delta(model,state,dict(encoder_sha256='changed'))
        del state['encoder_trainable'][next(iter(state['encoder_trainable']))]
        with self.assertRaisesRegex(ValueError,'keys'):j0.restore_delta(model,state,config)

    def test_zero_steps_cannot_pass_batch4_preflight(self):
        with tempfile.TemporaryDirectory(dir=self.root) as folder:
            root=Path(folder);ref,data=self.setup_data(root)
            with patch.object(j0.probe,'build_encoder',side_effect=lambda *a:TinyVideo()), \
                 patch.object(j0.shared.base,'read_clip',side_effect=self.clips), \
                 patch.object(torch.optim.AdamW,'step',return_value=None):
                with self.assertRaisesRegex(ValueError,'No real batch4 classification updates'):
                    j0.preflight(self.args(root),ref,data)
            self.assertFalse((root/'run/plan.json').exists())

    def test_resume_completed_epochs_then_calibrate_and_export(self):
        with tempfile.TemporaryDirectory(dir=self.root) as folder:
            root=Path(folder);ref,data=self.setup_data(root);args=self.args(root)
            triplet=[torch.randn(3,2,16,16) for _ in range(3)]
            class PausingBudget(j0.Budget):
                def check(self):
                    self.calls=getattr(self,'calls',0)+1
                    if self.calls==3:raise j0.StopRun('test pause')
                    super().check()
            with patch.object(j0.probe,'build_encoder',side_effect=lambda *a:TinyVideo()), \
                 patch.object(j0.shared.base,'read_clip',side_effect=self.clips), \
                 patch.object(j0.probe,'read_inputs',return_value=([],triplet)):
                plan=j0.preflight(args,ref,data)
                self.assertEqual(plan['classification_batch4']['steps'],2)
                self.assertEqual(plan['md_batch4']['steps'],2)
                self.assertTrue(plan['probe_models_discarded'])
                with patch.object(j0,'Budget',PausingBudget):j0.train(args,ref,data)
                self.assertEqual(j0.probe.read_json(root/'run/training_summary.json')['completed_epochs'],1)
                self.assertFalse((root/'run/evaluation.json').exists())
                observed=[];original=j0.predict
                def observe(model,dataset,*a):
                    observed.append({r['partition'] for r in dataset.rows})
                    return original(model,dataset,*a)
                with patch.object(j0,'predict',side_effect=observe):result=j0.train(args,ref,data)
                self.assertEqual(observed,[{'development'},{'calibration'},{'external_validation'}])
                self.assertEqual(result['threshold_selected_on'],'calibration_only')
                self.assertFalse(result['formal_test_evaluated']);self.assertTrue(result['smoke'])
                history=j0.probe.read_json(root/'run/history.json')
                self.assertEqual([h['epoch'] for h in history],[1,2])
                self.assertTrue(all(h['optimizer_steps']>0 for h in history))
                with patch.object(j0,'predict',side_effect=AssertionError('Do not retune completed run')):
                    self.assertEqual(j0.train(args,ref,data),result)
                with zipfile.ZipFile(root/'run_reports.zip') as z:
                    self.assertIsNone(z.testzip())
                    self.assertEqual(json.loads(z.read('run/training_summary.json'))['status'],'complete')
                    self.assertIn('run/pr_curves.png',z.namelist())
                with zipfile.ZipFile(root/'run_weights.zip') as z:
                    self.assertIsNone(z.testzip());self.assertIn('run/best.pt',z.namelist())
                    self.assertNotIn('run/last_state.pt',z.namelist())
                (root/'run_reports.zip').unlink()
                with patch.object(j0,'predict',side_effect=AssertionError('Restore only the missing archive')):
                    j0.train(args,ref,data)
                self.assertTrue((root/'run_reports.zip').is_file())
                (root/'run/best.pt').write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError,'model changed'):j0.train(args,ref,data)

    def test_notebook_compiles_reuses_assets_and_runs_in_background(self):
        codes=[''.join(c['source']) for c in notebook('code','ref')['cells'] if c['cell_type']=='code']
        self.assertEqual(len(codes),7)
        for c in codes:compile(c,'VJEPA_J0.ipynb','exec')
        self.assertIn("ASSETS=BASE/'fitguide_vjepa_probe'",codes[0])
        self.assertIn('TEMP-FILE-STATION',codes[0]);self.assertIn('flush=True',codes[0])
        self.assertIn('start_new_session=True',codes[4])
        self.assertNotIn('pip install torch',''.join(codes))
        self.assertIn("'--smoke'",codes[2]);self.assertIn("run('preflight'",codes[3])


if __name__=='__main__':unittest.main()
