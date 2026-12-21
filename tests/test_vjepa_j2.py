import argparse
import copy
import io
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import torch

from training import train_vjepa_j2 as j2,train_vjepa_md as md
from training.prepare_vjepa_j2 import notebook,ROOT
from tests import test_md_m1 as mdfixture,test_kfe_video_v2 as kfefixture,test_vjepa_j0 as j0fixture
from tests.test_vjepa_probe import TinyVideo


class J2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2);cls.root=ROOT/'work/vjepa_j2_tests';cls.root.mkdir(exist_ok=True)

    def setup(self,root):
        kfe=root/'data';m0=root/'md_data';kfe.mkdir();m0.mkdir()
        data=kfefixture.fixture(kfe);ssl=mdfixture.fixture(m0)
        for row in copy.deepcopy(ssl['samples'][:4]):
            row.update(id='extra_'+row['id'],group='extra_'+row['group']);ssl['samples'].append(row)
        ssl['provenance']=dict(frozen_dataset_sha256=j2.shared.sha256(kfe/'dataset.json'));md.probe.md.write_json(m0/'dataset.json',ssl)
        ref=dict(protocol=j2.PROTOCOL,code_sha256={},probe_reference={},encoder_sha256='frozen',
            labeled_dataset_sha256=j2.shared.sha256(kfe/'dataset.json'),original_ids=sorted(r['id'] for r in data['samples']),
            common_recipe=dict(epochs=10,frames=32,size=384),historical_rgb_candidates=[],baseline_files={},
            md_dataset_sha256=j2.shared.sha256(m0/'dataset.json'),
            md_recipe=dict(seed=42,epochs=20,frames=2,size=16,batch_size=4,scope='last2 blocks and final output norm',optimizer='AdamW',lr=1e-5,weight_decay=1e-4,gradient_checkpointing=True,loader_workers=0))
        for part in ('calibration','external_validation'):
            p=root/'j0_reference'/(part+'_predictions.json');p.parent.mkdir(exist_ok=True)
            rows=[dict(id=r['id'],group=r['group'],label=r['label'],score=.2+.6*r['label']) for r in data['samples'] if r['partition']==part]
            j2.shared.save_json(p,rows);ref['baseline_files'][p.relative_to(root).as_posix()]=j2.shared.sha256(p)
        j2.shared.save_json(root/'experiment.json',ref)
        args=argparse.Namespace(assets=root,data=kfe,md_data=m0,output=root/'run',reference=root/'experiment.json',
            device='cpu',workers=0,max_md_hours=12.,max_kfe_hours=6.,smoke=True)
        return args,ref,data,ssl

    def test_md_no_error_labels_and_source_isolation(self):
        with tempfile.TemporaryDirectory(dir=self.root) as folder:
            args,ref,_,ssl=self.setup(Path(folder));self.assertEqual(len(md.load_data(args.md_data,ref)['samples']),10)
            ssl['samples'][0]['label']=1;md.probe.md.write_json(args.md_data/'dataset.json',ssl);ref['md_dataset_sha256']=j2.shared.sha256(args.md_data/'dataset.json')
            with self.assertRaisesRegex(ValueError,'error labels'):md.load_data(args.md_data,ref)

    def test_half_cycles_use_full_32_frame_grid_and_aligned_directions(self):
        config=dict(seed=42,frames=32,size=16)
        row=dict(id='one',partition='ssl_train',video='a.mp4',turn_frame=40,frames=81)
        ds=md.Triplets(Path('.'),[row],config);seen=[]
        def frames(path,indices,size):
            seen.append(indices)
            ramp=np.linspace(0,1,32) if indices[0]==0 else np.linspace(1,0,32)
            return np.broadcast_to((ramp*255).astype('uint8')[:,None,None,None],(32,16,16,3)).copy()
        with patch.object(md.probe.media,'read_frames',side_effect=frames),patch.object(md.probe.md,'augment_clip',side_effect=lambda x,rng:(x,{})):
            for epoch in range(5):
                ds.epoch=epoch;x=ds[0]
                self.assertEqual(tuple(x.shape),(3,3,32,16,16));self.assertTrue(torch.equal(x[0],x[1]));self.assertTrue(torch.equal(x[0],x[2]))
        self.assertEqual(len(set(seen[0])),32);self.assertEqual(seen[0][0],0);self.assertEqual(seen[0][-1],40);self.assertEqual(seen[1][-1],80)

    def test_monitor_inputs_are_fixed_and_wrong_partition_rejected(self):
        with tempfile.TemporaryDirectory(dir=self.root) as folder:
            args,ref,_,ssl=self.setup(Path(folder));rows=[r for r in ssl['samples'] if r['partition']=='ssl_validation'];cfg=ref['md_recipe']
            ds=md.Triplets(args.md_data,rows,cfg,validation=True);first=ds[0];ds.epoch=10;self.assertTrue(torch.equal(first,ds[0]))
            with self.assertRaisesRegex(ValueError,'partition'):md.Triplets(args.md_data,rows,cfg,validation=False)

    def test_md_mid_epoch_resume_is_exact_and_checkpoint_is_label_free(self):
        with tempfile.TemporaryDirectory(dir=self.root) as folder:
            args,ref,_,ssl=self.setup(Path(folder));child=j2.stage_args(args,'md')
            class StopMidEpoch(j2.baseline.Budget):
                def check(self):
                    self.calls=getattr(self,'calls',0)+1
                    if self.calls==3:raise j2.baseline.StopRun('test pause')
                    super().check()
            # Keep all eight fixture train rows to interrupt a two-batch epoch.
            child.smoke=False;ref['md_recipe']['epochs']=2
            with patch.object(md.probe,'build_encoder',side_effect=lambda *a:TinyVideo()):
                with patch.object(j2.baseline,'Budget',StopMidEpoch):paused=md.train(child,ref,ssl)
                self.assertEqual(paused['completed_epochs'],0);self.assertEqual(paused['next_sample'],4);self.assertEqual(paused['optimizer_steps'],1)
                complete=md.train(child,ref,ssl);self.assertEqual(complete['completed_epochs'],2);self.assertEqual(complete['optimizer_steps'],4)
                saved=torch.load(child.output/'last_md_state.pt',map_location='cpu',weights_only=True)
                self.assertNotIn('head',saved);self.assertNotIn('label',saved)
                other=copy.copy(child);other.output=Path(folder)/'uninterrupted';md.train(other,ref,ssl)
                direct=torch.load(other.output/'last_md_state.pt',map_location='cpu',weights_only=True)
                self.assertEqual(complete['selected_epoch'],j2.probe.read_json(other.output/'md_summary.json')['selected_epoch'])
                self.assertTrue(all(torch.equal(v,direct['encoder_trainable'][k]) for k,v in saved['encoder_trainable'].items()))
                model=TinyVideo();md.probe.configure_scope(model,'last2');md.load_selected(model,child.output,ref,False)
                (child.output/'best_md.pt').write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError,'checkpoint changed'):md.load_selected(model,child.output,ref,False)

    def test_zero_updates_rejected_and_incomplete_md_cannot_feed_kfe(self):
        with tempfile.TemporaryDirectory(dir=self.root) as folder:
            args,ref,_,_=self.setup(Path(folder));child=j2.stage_args(args,'md');encoder=TinyVideo();md.probe.configure_scope(encoder,'last2')
            optimizer=torch.optim.AdamW([p for p in encoder.parameters() if p.requires_grad],lr=1e-5);dtype,scaler=j2.amp_settings(dict(amp_dtype='float32'))
            x=torch.randn(4,3,3,2,16,16)
            with patch.object(torch.optim.AdamW,'step',return_value=None):
                with self.assertRaisesRegex(ValueError,'No real MD optimizer update'):md.update(encoder,x,optimizer,scaler,child,dtype)
            child.output.mkdir(parents=True);j2.shared.save_json(child.output/'md_summary.json',dict(status='budget_stopped',completed_epochs=0))
            with self.assertRaisesRegex(ValueError,'complete MD stage'):md.load_selected(encoder,child.output,ref,True)

    def test_complete_single_arm_pipeline_caches_and_exports_both_stages(self):
        with tempfile.TemporaryDirectory(dir=self.root) as folder:
            args,ref,data,ssl=self.setup(Path(folder));triplet=[torch.rand(3,2,16,16) for _ in range(3)]
            with patch.object(j2.probe,'build_encoder',side_effect=lambda *a:TinyVideo()),patch.object(j2.shared.base,'read_clip',side_effect=j0fixture.J0Tests.clips),patch.object(j2.probe,'read_inputs',return_value=([],triplet)):
                result=j2.run_pipeline(args,ref,data,ssl);self.assertTrue(result['complete']);self.assertTrue(result['kfe']['md_adaptation'] if 'md_adaptation' in result['kfe'] else j2.probe.read_json(args.output/'kfe/config.json')['md_adaptation'])
                config=j2.probe.read_json(args.output/'kfe/config.json');self.assertEqual(config['downstream_augmentation'],'none');self.assertEqual(config['md_checkpoint_sha256'],result['md']['checkpoint_sha256'])
                initial=j2.Model(TinyVideo());self.assertEqual(config['initial_head_sha256'],j2.state_hash(initial.head.state_dict()))
                with patch.object(md,'monitor',side_effect=AssertionError('Do not repeat MD')),patch.object(j2,'predict',side_effect=AssertionError('Do not retune KFE')):
                    self.assertTrue(j2.run_pipeline(args,ref,data,ssl)['complete'])
                    (args.output.parent/(args.output.name+'_reports.zip')).unlink();self.assertTrue(j2.run_pipeline(args,ref,data,ssl)['complete'])
                with zipfile.ZipFile(args.output.parent/(args.output.name+'_weights.zip')) as z:
                    self.assertIsNone(z.testzip());self.assertIn('run/md/best_md.pt',z.namelist());self.assertIn('run/kfe/best.pt',z.namelist());self.assertNotIn('run/md/last_md_state.pt',z.namelist());self.assertNotIn('run/kfe/last_state.pt',z.namelist())
                self.assertTrue(j2.status(args.output)['complete'])

    def test_kfe_is_not_run_when_md_budget_is_exhausted(self):
        with tempfile.TemporaryDirectory(dir=self.root) as folder:
            args,ref,data,ssl=self.setup(Path(folder));args.max_md_hours=1e-12
            with patch.object(md.probe,'build_encoder',side_effect=lambda *a:TinyVideo()),patch.object(j2,'train',side_effect=AssertionError('MD incomplete')):
                result=j2.run_pipeline(args,ref,data,ssl)
            self.assertFalse(result['complete']);self.assertEqual(result['stage'],'MD');self.assertFalse((args.output/'kfe/evaluation.json').exists())

    def test_notebook_compiles_and_reuses_m0_without_old_r2_weights(self):
        book=notebook('code','ref');codes=[''.join(c['source']) for c in book['cells'] if c['cell_type']=='code']
        self.assertEqual(len(codes),7)
        for c in codes:compile(c,'VJEPA_J2.ipynb','exec')
        self.assertIn("MD_DATA=BASE/'fitguide_md_m0'",codes[0]);self.assertIn('KFE_MD_M0_Data.zip',codes[0]);self.assertNotIn('md_seed42_epoch20_weights.zip',''.join(codes))
        self.assertIn('MAX_MD_HOURS=12.0',codes[3]);self.assertIn('MAX_KFE_HOURS=6.0',codes[3]);self.assertIn("str(SCRIPT),'run'",codes[4]);self.assertIn('start_new_session=True',codes[4])


if __name__=='__main__':unittest.main()
