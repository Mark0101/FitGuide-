import argparse
import ast
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import torch

from tests.test_md_m2 import Tiny, reference_fixture
from training import train_md_m2 as m2
from training import train_md_resolution as study
from training.prepare_md_resolution import FILES, notebook


def fixture(root):
    data_root, initial, experiment, reference, data = reference_fixture(root)
    args = argparse.Namespace(data=data_root, output=root/'run', experiment=experiment,
        initial_dir=initial, baseline_checkpoint=root/'old.pt', device='cpu', epochs=2,
        frames=4, size=32, control_size=16, batch_size=2, workers=0, seed=42,
        lr=1e-4, max_hours=1., smoke=True)
    args.baseline_checkpoint.write_bytes(b'historical-checkpoint')
    reference.update(protocol=study.PROTOCOL,
        code_sha256={name:m2.sha256(Path(study.__file__).with_name(name)) for name in FILES},
        baseline=dict(checkpoint_sha256=m2.sha256(args.baseline_checkpoint)),
        diagnostic_cases=[dict(id=r['id'],sha256=r['sha256'],roi=[.3,.2,.7,.95])
                          for r in data['samples'] if r['partition']=='development'])
    m2.write_json(experiment, reference)
    return args, reference, data


def argv(args, command):
    result=[command]
    for key,value in vars(args).items():
        if key=='smoke':
            if value:result.append('--smoke')
        else:result.extend(['--'+key.replace('_','-'),str(value)])
    return result


class ResolutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.temp_root=Path(__file__).resolve().parents[1]/'work/md_resolution_tests'
        cls.temp_root.mkdir(parents=True,exist_ok=True)

    def test_shared_settings_reject_batch_head_and_sampling_changes(self):
        a={key:'same' for key in study.MATCH_KEYS};a['size']=112
        b=dict(a,size=160);study.compare_settings(a,b)
        for key in ('batch_size','initial_classifier_sha256','sampling','initialization','epochs'):
            changed=dict(b);changed[key]='different'
            with self.assertRaisesRegex(ValueError,key):study.compare_settings(a,changed)

    def test_decode_times_and_augmentation_match_while_resolution_changes(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as tmp:
            args,_,data=fixture(Path(tmp))
            rows=[r for r in data['samples'] if r['partition']=='fit']
            datasets=[m2.Videos(args.data,rows,dict(seed=42,frames=32,size=s),True) for s in (112,160)]
            for epoch in (1,7,20):
                for d in datasets:d.epoch=epoch
                self.assertEqual(datasets[0].sample_settings(0),datasets[1].sample_settings(0))
                calls=[]
                for d in datasets:
                    with patch.object(m2.base,'read_clip',return_value=torch.zeros(1)) as read:
                        d[0];calls.append(read.call_args)
                self.assertEqual(calls[0].args[:4],calls[1].args[:4])
                self.assertEqual(calls[0].kwargs,calls[1].kwargs)
                self.assertEqual((calls[0].args[4],calls[1].args[4]),(112,160))

    def test_oom_fallback_requires_both_sizes_with_same_smaller_batch(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as tmp:
            args,reference,data=fixture(Path(tmp))
            args.smoke=False;args.device='cuda';args.epochs=20;args.frames=32
            args.size=160;args.control_size=112;args.batch_size=5
            with patch.object(m2,'r2plus1d_18',Tiny):
                model=m2.classifier(study.job_args(args,160,5),reference)
                reference['baseline']['config']=study.config_for(study.job_args(args,112,5),reference,model,data)
                with patch.object(torch.cuda,'is_available',return_value=True),patch.object(torch.cuda,'get_device_name',return_value='fixture'),patch.object(torch.cuda,'empty_cache'),patch.object(study,'preflight_step',side_effect=[torch.cuda.OutOfMemoryError('fixture'),{'batch_size':2}]) as probe:
                    plan=study.preflight(args,reference,data)
            self.assertFalse(plan['reuse_historical_112'])
            self.assertEqual(plan['train_sizes'],[112,160])
            self.assertEqual(plan['batch_size'],2)
            self.assertEqual([c.args[3] for c in probe.call_args_list],[5,2])
            args.output=Path(tmp)/'fits'
            with patch.object(m2,'r2plus1d_18',Tiny),patch.object(torch.cuda,'is_available',return_value=True),patch.object(torch.cuda,'get_device_name',return_value='fixture'),patch.object(torch.cuda,'empty_cache'),patch.object(study,'preflight_step',return_value={'batch_size':5}):
                reused=study.preflight(args,reference,data)
            self.assertTrue(reused['reuse_historical_112'])
            self.assertEqual(reused['train_sizes'],[160])

    def test_equal_area_patches_avoid_letterbox_and_skip_full_person_region(self):
        for size in (112,160):
            masks=study.patch_masks(1920,1080,size,[.3,.2,.7,.95])
            self.assertEqual(int(masks[0].sum()),int(masks[1].sum()))
            self.assertFalse(torch.any(masks[0]&masks[1]))
            top=(size-round(1080*size/1920))//2
            self.assertFalse(torch.any(masks[1][:top]))
            self.assertIsNone(study.patch_masks(1920,1080,size,[0,0,1,1]))

    def test_resume_evaluate_cache_sensitivity_and_two_exports(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as tmp:
            args,_,_=fixture(Path(tmp))
            with patch.object(m2,'r2plus1d_18',Tiny),patch.object(study,'r2plus1d_18',Tiny):
                study.main(argv(args,'preflight'))
                calls=0
                predict=m2.predict
                def interrupted(*a,**kw):
                    nonlocal calls
                    calls+=1
                    if calls==2:raise KeyboardInterrupt()
                    return predict(*a,**kw)
                with patch.object(m2,'predict',side_effect=interrupted):
                    first=study.main(argv(args,'run'))
                self.assertEqual(first['completed_epochs'],1)
                self.assertFalse((args.output/'comparison.json').exists())
                result=study.main(argv(args,'run'))
                self.assertFalse(result['formal_test_evaluated'])
                self.assertEqual(result['threshold_selected_on'],'calibration_only')
                for size in (16,32):
                    summary=json.loads((args.output/f'size{size}/training_summary.json').read_text())
                    self.assertEqual(summary['completed_epochs'],2)
                    self.assertIsNone(result['results'][size]['threshold'])
                sensitivity=json.loads((args.output/'sensitivity.json').read_text())
                self.assertEqual(len(sensitivity['records']),4)
                self.assertFalse(sensitivity['used_for_model_or_threshold_selection'])
                with patch.object(m2,'predict',side_effect=AssertionError('Do not reevaluate cached validation')):
                    repeated=study.main(argv(args,'run'))
                    self.assertEqual(repeated['treatment_minus_control'],result['treatment_minus_control'])
            self.assertFalse(study.status(args.output)['runner_active'])
            for kind in ('reports','weights'):
                with zipfile.ZipFile(args.output.parent/(args.output.name+'_'+kind+'.zip')) as archive:
                    self.assertIsNone(archive.testzip())
            before=json.loads((args.output/'plan.json').read_text())
            args.frames+=1
            with self.assertRaisesRegex(ValueError,'Preflight setting changed'):
                study.main(argv(args,'run'))
            self.assertEqual(before,json.loads((args.output/'plan.json').read_text()))

    def test_notebook_compiles_and_distinguishes_background_from_completion(self):
        book=notebook('codehash','referencehash')
        codes=[''.join(c['source']) for c in book['cells'] if c['cell_type']=='code']
        for text in codes:compile(text,'resolution.ipynb','exec')
        launch=next(c for c in codes if 'subprocess.Popen' in c)
        self.assertIn('start_new_session=True',launch)
        self.assertIn('runner_active',launch)
        self.assertIn('comparison.json',''.join(codes))
        self.assertIn('TEMP-FILE-STATION',codes[0])
        self.assertIn('[1/4]',codes[0])
        self.assertIn('flush=True',codes[0])

    def test_notebook_upload_search_stops_at_correct_direct_file(self):
        first=next(''.join(c['source']) for c in notebook('hash','ref')['cells'] if c['cell_type']=='code')
        parsed=ast.parse(first)
        helpers=ast.Module(body=[n for n in parsed.body if isinstance(n,(ast.Import,ast.ImportFrom,ast.FunctionDef))],type_ignores=[])
        with tempfile.TemporaryDirectory(dir=self.temp_root) as tmp:
            root=Path(tmp);station=root/'TEMP-FILE-STATION';station.mkdir()
            name='resolution_test_upload.zip'
            (root/name).write_bytes(b'wrong duplicate')
            expected=station/name;expected.write_bytes(b'correct upload')
            scope={'BASE':root};exec(compile(helpers,'Notebook helpers','exec'),scope)
            real_glob=Path.glob
            def bounded_glob(path,pattern):
                if '*' in pattern:raise AssertionError('A direct matching upload must avoid broad directory scans')
                return real_glob(path,pattern)
            with patch.object(Path,'glob',bounded_glob):
                self.assertEqual(scope['find_upload'](name,m2.sha256(expected)),expected.resolve())


if __name__=='__main__':unittest.main()
