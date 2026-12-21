import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import torch
from torch import nn

from training import vjepa_probe as probe
from training.prepare_vjepa_probe import notebook


class TinyVideo(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed=nn.Conv3d(3,768,(2,16,16),stride=(2,16,16))
        self.patch_embed_img=nn.Linear(3,768)
        self.video_mod_embed=nn.Parameter(torch.zeros(1,1,768))
        self.blocks=nn.ModuleList([nn.Sequential(nn.LayerNorm(768),nn.Linear(768,768),nn.GELU()) for _ in range(3)])
        self.norms_block=nn.ModuleList([nn.LayerNorm(768) for _ in range(4)])
    def forward(self,x):
        x=self.patch_embed(x).flatten(2).transpose(1,2)+self.video_mod_embed
        for block in self.blocks:x=x+block(x)
        return self.norms_block[-1](x)


class VJEPATests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.root=Path(__file__).resolve().parents[1]/'work/vjepa_probe_tests';cls.root.mkdir(exist_ok=True)

    def test_unfreezing_excludes_unused_image_branch_and_intermediate_norms(self):
        for scope in ('last2','video_all'):
            model=TinyVideo();params=probe.configure_scope(model,scope)
            self.assertGreater(len(params),0)
            self.assertTrue(all(p.requires_grad for p in model.blocks[-1].parameters()))
            self.assertTrue(all(not p.requires_grad for p in model.patch_embed_img.parameters()))
            self.assertTrue(all(not p.requires_grad for p in model.norms_block[0].parameters()))
            self.assertEqual(model.patch_embed.weight.requires_grad,scope=='video_all')
            self.assertEqual(model.blocks[0][1].weight.requires_grad,scope=='video_all')

    def test_pooled_output_shape_and_invalid_features_are_rejected(self):
        x=torch.randn(1,3,2,16,16);model=TinyVideo()
        value,shape=probe.pooled_features(model,x)
        self.assertEqual(shape,[1,1,768]);self.assertEqual(tuple(value.shape),(1,768))
        with patch.object(model,'forward',return_value=torch.zeros(1,1,10)),self.assertRaisesRegex(ValueError,'token output'):
            probe.pooled_features(model,x)
        with patch.object(model,'forward',return_value=torch.full((1,1,768),float('nan'))),self.assertRaisesRegex(ValueError,'Nonfinite'):
            probe.pooled_features(model,x)

    def test_both_tasks_update_backbone_and_preserve_frozen_weights(self):
        for task in ('classification','md'):
            torch.manual_seed(42);model=TinyVideo();probe.configure_scope(model,'last2')
            before=probe.frozen_hash(model);head=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,1))
            clips=[torch.randn(3,2,16,16) for _ in range(2)]
            triplet=[torch.randn(3,2,16,16) for _ in range(3)]
            result=probe.perform_updates(model,head,clips,triplet,task,torch.float32,'cpu')
            self.assertEqual(result['successful_optimizer_steps'],2)
            self.assertGreater(result['backbone_max_abs_change'],0)
            self.assertEqual(probe.frozen_hash(model),before)
            if task=='classification':self.assertGreater(result['classifier_max_abs_change'],0)

    def test_zero_optimizer_updates_cannot_pass(self):
        model=TinyVideo();probe.configure_scope(model,'last2')
        head=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,1));clips=[torch.randn(3,2,16,16) for _ in range(2)]
        with patch.object(torch.optim.Adam,'step',return_value=None),self.assertRaisesRegex(ValueError,'not verified'):
            probe.perform_updates(model,head,clips,clips,'classification',torch.float32,'cpu')

    def test_asset_checksum_and_training_partition_guards(self):
        with tempfile.TemporaryDirectory(dir=self.root) as tmp:
            root=Path(tmp);(root/'encoder.pt').write_bytes(b'fixture')
            ref=dict(protocol=probe.PROTOCOL,classification=[dict(label=0,partition='fit'),dict(label=1,partition='fit')],
                md=dict(partition='ssl_train'),files={'encoder.pt':probe.shared.sha256(root/'encoder.pt')},code_sha256={})
            probe.shared.write_json(root/'reference.json',ref);probe.verify_assets(root)
            (root/'encoder.pt').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'Asset changed'):probe.verify_assets(root)
            ref['classification'][0]['partition']='calibration';probe.shared.write_json(root/'reference.json',ref)
            with self.assertRaisesRegex(ValueError,'training partitions'):probe.verify_assets(root)

    def test_suite_caches_case_results_and_exports_separate_hardware_report(self):
        with tempfile.TemporaryDirectory(dir=self.root) as tmp:
            root=Path(tmp);args=argparse.Namespace(assets=root,output=root/'run',cases=['f16_last2'])
            reference=dict(source_commit='fixture',files={'encoder.pt':'fixture'})
            (root/'reference.json').write_text('{}')
            def worker(command,**kwargs):
                name=command[command.index('--case')+1];task=command[command.index('--task')+1]
                target=Path(command[command.index('--result')+1])
                probe.shared.save_json(target,dict(case=name,task=task,passed=True,gpu='NVIDIA A10',steps=[dict(seconds=.1)]))
            with patch.object(probe,'verify_assets',return_value=reference),patch.object(probe.subprocess,'run',side_effect=worker) as launch:
                result=probe.run_suite(args);self.assertEqual(launch.call_count,2)
            self.assertEqual(result['common_feasible_cases'],['f16_last2'])
            self.assertFalse(result['all_six_checks_finished']);self.assertFalse(result['accuracy_evaluated'])
            with patch.object(probe,'verify_assets',return_value=reference),patch.object(probe.subprocess,'run',side_effect=AssertionError('Reuse completed checks')):
                self.assertEqual(probe.run_suite(args),result)
            with patch.object(probe,'verify_assets',return_value=reference),patch.object(torch,'__version__','different-runtime'),self.assertRaisesRegex(ValueError,'another bundle'):
                probe.run_suite(args)
            with zipfile.ZipFile(root/'run_reports.zip') as z:
                self.assertIsNone(z.testzip());self.assertIn('run/report.html',z.namelist())
                self.assertFalse(any(n.endswith('.pt') for n in z.namelist()))

    def test_notebook_compiles_and_preserves_torch_environment(self):
        codes=[''.join(c['source']) for c in notebook('sha')['cells'] if c['cell_type']=='code']
        for code in codes:compile(code,'VJEPA21_A10_Probe.ipynb','exec')
        self.assertEqual(len(codes),5);self.assertIn('flush=True',codes[0]);self.assertIn('TEMP-FILE-STATION',codes[0])
        self.assertIn("'--no-deps'",codes[1]);self.assertIn("PROJECT/'deps'",codes[1])
        self.assertIn('start_new_session=True',codes[2]);self.assertNotIn('pip install torch',''.join(codes))


if __name__=='__main__':unittest.main()
