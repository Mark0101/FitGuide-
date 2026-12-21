import argparse
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from tests.test_kfe_video_v2 import fixture
from training.md_data import sha256,write_json
from training.prepare_md_m2 import make_notebook
from training.train_md import save_pt
from training.train_md_m2 import (PROTOCOL,Videos,check_pair,classifier,head_hash,
                                  main,pair_lock,predict,status)


class Tiny(torch.nn.Module):
    def __init__(self,**kwargs):
        super().__init__()
        self.stem=torch.nn.Conv3d(3,4,1)
        self.pool=torch.nn.AdaptiveAvgPool3d(1)
        self.fc=torch.nn.Linear(4,400)
    def forward(self,x):return self.fc(self.pool(self.stem(x)).flatten(1))


def reference_fixture(root):
    data_root=root/'data';data_root.mkdir()
    data=fixture(data_root,real_videos=True)
    initial=root/'initial';initial.mkdir()
    initializations={}
    for arm,name,epoch in [('kinetics','initial_encoder.pt',0),('md','best_encoder.pt',16)]:
        torch.manual_seed(17)
        model=Tiny();model.fc=torch.nn.Identity()
        if arm=='md':
            with torch.no_grad():model.stem.weight.add_(.2)
        path=initial/name
        save_pt(path,dict(epoch=epoch,config=dict(smoke=False,dataset_sha256='m0fixture'),encoder=model.state_dict()))
        initializations[arm]=dict(file=name,sha256=sha256(path),epoch=epoch)
    reference=dict(protocol=PROTOCOL,labeled_dataset_sha256=sha256(data_root/'dataset.json'),
                   original_ids=sorted(r['id'] for r in data['samples']),initializations=initializations,
                   m0_dataset_sha256='m0fixture')
    experiment=root/'experiment.json';write_json(experiment,reference)
    return data_root,initial,experiment,reference,data


class M2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.temp_root=Path(__file__).resolve().parents[1]/'work/md_m2_tests'
        cls.temp_root.mkdir(parents=True,exist_ok=True)

    def test_different_encoders_get_identical_classifier(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as tmp:
            _,initial,_,reference,_=reference_fixture(Path(tmp))
            args=argparse.Namespace(seed=42,smoke=False,initial_dir=initial,arm='kinetics')
            with patch('training.train_md_m2.r2plus1d_18',Tiny):
                a=classifier(args,reference);args.arm='md';b=classifier(args,reference)
            self.assertEqual(head_hash(a),head_hash(b))
            self.assertFalse(torch.equal(a.stem.weight,b.stem.weight))
            changed=copy.deepcopy(reference);changed['initializations']['md']['epoch']=20
            with patch('training.train_md_m2.r2plus1d_18',Tiny),self.assertRaisesRegex(ValueError,'epoch'):
                classifier(args,changed)

    def test_sampling_is_full_video_label_independent_and_matched(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as tmp:
            data_root,_,_,_,data=reference_fixture(Path(tmp))
            rows=[r for r in data['samples'] if r['partition']=='fit']
            a,b=[Videos(data_root,rows,dict(seed=42,frames=32,size=112,arm=arm),True) for arm in ('kinetics','md')]
            for epoch in (1,2,20):
                a.epoch=b.epoch=epoch
                for index,row in enumerate(rows):
                    self.assertEqual(a.sample_settings(index),b.sample_settings(index))
                    with patch('training.train_md_m2.base.read_clip',return_value=torch.zeros(3,32,112,112)) as read:
                        a[index]
                        self.assertEqual(read.call_args.args[1:3],(0.,row['duration']))

    def test_pair_guard_rejects_training_or_head_differences(self):
        configs={a:dict(arm=a,initialization=a,lr=1e-4,initial_classifier_sha256='same') for a in ('kinetics','md')}
        check_pair(configs)
        for key,value in [('lr',.01),('initial_classifier_sha256','other')]:
            changed=copy.deepcopy(configs);changed['md'][key]=value
            with self.assertRaisesRegex(ValueError,'Paired'):check_pair(changed)

    def test_live_lock_is_detected_without_signalling_processes(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as tmp:
            path=Path(tmp)
            self.assertFalse(status(path)['runner_active'])
            with pair_lock(path):self.assertTrue(status(path)['runner_active'])
            self.assertFalse(status(path)['runner_active'])

    def test_pair_resume_calibration_cache_and_result_export(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as tmp:
            root=Path(tmp)
            data_root,initial,experiment,_,_=reference_fixture(root)
            output=root/'pair'
            arguments=['run-pair','--data',str(data_root),'--initial-dir',str(initial),
                '--experiment',str(experiment),'--output',str(output),'--smoke','--device','cpu',
                '--epochs','2','--frames','4','--size','32','--batch-size','2','--workers','0']
            count=0
            def interrupted(*a,**kw):
                nonlocal count
                count+=1
                if count==2:raise KeyboardInterrupt()
                return predict(*a,**kw)
            with patch('training.train_md_m2.r2plus1d_18',Tiny):
                with patch('training.train_md_m2.predict',side_effect=interrupted):first=main(arguments)
                self.assertEqual(first['completed_epochs'],1)
                self.assertFalse((output/'md').exists())
                result=main(arguments)
                self.assertTrue(result['paired_settings_verified'])
                self.assertFalse(result['formal_test_evaluated'])
                for arm in ('kinetics','md'):
                    summary=json.loads((output/arm/'training_summary.json').read_text())
                    self.assertEqual(summary['completed_epochs'],2)
                    self.assertIsNone(result['results'][arm]['threshold'])
                with patch('training.train_md_m2.predict',side_effect=AssertionError('Comparison must be cached')):
                    self.assertEqual(main(arguments),result)
            self.assertTrue((root/'pair_reports.zip').is_file())
            self.assertTrue((root/'pair_weights.zip').is_file())
            self.assertTrue((output/'kinetics/events.jsonl').is_file())
            self.assertFalse(status(output)['runner_active'])

    def test_notebook_compiles_and_uses_detached_background_process(self):
        book=make_notebook('hash','referencehash')
        code=[''.join(c['source']) for c in book['cells'] if c['cell_type']=='code']
        for text in code:compile(text,'M2.ipynb','exec')
        launch=next(c for c in code if 'subprocess.Popen' in c)
        self.assertIn('start_new_session=True',launch)
        self.assertIn('runner_active',launch)
        self.assertIn('console.log',launch)


if __name__=='__main__':unittest.main()
