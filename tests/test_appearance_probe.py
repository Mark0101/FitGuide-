import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import cv2
import numpy as np
import torch

from tests.test_kfe_video_v2 import fixture
from tests.test_md_m2 import Tiny
from training import diagnose_appearance as probe
from training.prepare_appearance_probe import make_notebook


def colored_clip():
    rgb=np.full((8,160,160,3),[35,100,190],np.uint8)
    rgb[:,:20]=114;rgb[:,140:]=114
    for t in range(8):rgb[t,50+t:55+t,72:80]=[210,140,90]
    x=(torch.from_numpy(rgb).permute(3,0,1,2).float()/255-probe.m2.base.MEAN)/probe.m2.base.STD
    case=dict(width=64,height=48,roi=[.35,.25,.65,.9],
              garment=dict(roi=[.3,.3,.7,.8],hue_center=108,hue_radius=15))
    return x,case


def experiment_fixture(root):
    data_root=root/'data';data_root.mkdir();data=fixture(data_root,real_videos=True)
    m4=root/'m4';m4.mkdir();checkpoints={};models={}
    for arm in ('video_only','temporal_aux'):
        model=Tiny();model.fc=torch.nn.Linear(4,1)
        path=m4/(arm+'.pt')
        config=dict(size=160,frames=32,labeled_dataset_sha256=probe.m2.sha256(data_root/'dataset.json'))
        torch.save(dict(config=config,model=model.state_dict()),path)
        checkpoints[arm]=dict(path=str(path),sha256=probe.m2.sha256(path))
        models[arm]=dict(threshold=.5)
    probe.m2.write_json(m4/'comparison.json',dict(protocol='kfe_md_temporal_aux_v1',smoke=True,
        formal_test_evaluated=False,checkpoints=checkpoints,results=models))
    cohort=[dict(r,width=64,height=48,roi=[.3,.15,.7,.95]) for r in data['samples'] if r['partition']=='development']
    reference=dict(protocol=probe.PROTOCOL,visual_review=dict(approved=True),cohort=cohort,
        dataset_sha256=probe.m2.sha256(data_root/'dataset.json'),code_sha256={})
    ref=root/'appearance_reference.json';probe.m2.write_json(ref,reference)
    args=argparse.Namespace(data=data_root,m4_run=m4,output=root/'diagnostic',reference=ref,smoke=True,device='cpu')
    return args,reference,data,checkpoints


class AppearanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.temp_root=Path(__file__).resolve().parents[1]/'work/appearance_tests'
        cls.temp_root.mkdir(parents=True,exist_ok=True)

    def test_background_keeps_body_padding_and_temporal_geometry(self):
        x,case=colored_clip();masks=probe.appearance_masks(x,case)
        self.assertGreater(int(masks[1].sum()),0)
        for condition in probe.BACKGROUND:
            y,meta=probe.transform(x,case,condition,masks)
            self.assertEqual(y.shape,x.shape)
            self.assertTrue(torch.equal(y[:,:,~torch.from_numpy(masks[1])],x[:,:,~torch.from_numpy(masks[1])]))
            self.assertTrue(torch.equal(probe.transform(x,case,condition,masks)[0],y))
        y,meta=probe.transform(x,case,'background_hue_plus',masks)
        self.assertTrue(meta['eligible']);self.assertGreater(meta['changed_fraction'],.005)
        moving=(masks[0].max(axis=0).astype(int)-masks[0].min(axis=0).astype(int)).max(axis=-1)>30
        self.assertTrue(torch.equal(y[:,:,torch.from_numpy(moving)],x[:,:,torch.from_numpy(moving)]))

    def test_garment_preserves_value_skin_and_every_unselected_pixel(self):
        x,case=colored_clip();masks=probe.appearance_masks(x,case)
        self.assertGreater(float(masks[2].max()),0)
        for condition in probe.GARMENT:
            y,meta=probe.transform(x,case,condition,masks);rgb=probe.images_from_clip(y)
            allowed=torch.from_numpy(masks[2]>0)[None].expand_as(x)
            self.assertTrue(torch.equal(x[~allowed],y[~allowed]))
            self.assertTrue(meta['eligible'])
            for before,after in zip(masks[0],rgb):
                self.assertTrue(np.array_equal(before.max(axis=-1),after.max(axis=-1)))
            # A moving skin-colored square lies inside the box but outside the reviewed hue band.
            self.assertTrue(np.array_equal(rgb[0,50:55,72:80],masks[0][0,50:55,72:80]))
        self.assertTrue(torch.equal(probe.transform(x,case,'garment_hue_plus',masks)[0],
                                    probe.transform(x,case,'garment_hue_plus',masks)[0]))

    def test_gray_or_tiny_changes_are_not_stability_evidence(self):
        x,case=colored_clip();gray=torch.full_like(x,114/255)
        gray=(gray-probe.m2.base.MEAN)/probe.m2.base.STD
        _,meta=probe.transform(gray,case,'garment_hue_plus')
        self.assertFalse(meta['eligible'])
        _,meta=probe.transform(gray,case,'background_hue_plus')
        self.assertFalse(meta['eligible'])
        _,meta=probe.transform(x,{k:v for k,v in case.items() if k!='garment'},'garment_hue_plus')
        self.assertFalse(meta['eligible']);self.assertEqual(meta['reason'],'no_reviewed_colored_garment')

    def test_m4_gate_rejects_missing_active_smoke_or_changed_weights(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as tmp:
            args,ref,_,weights=experiment_fixture(Path(tmp))
            with self.assertRaisesRegex(ValueError,'formal M4'):probe.resolve_models(ref,args.m4_run)
            with probe.m2.pair_lock(args.m4_run),self.assertRaisesRegex(ValueError,'仍在运行'):
                probe.resolve_models(ref,args.m4_run,allow_smoke=True)
            probe.resolve_models(ref,args.m4_run,allow_smoke=True)
            Path(weights['temporal_aux']['path']).write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'changed'):probe.resolve_models(ref,args.m4_run,allow_smoke=True)
            (args.m4_run/'comparison.json').unlink()
            with self.assertRaisesRegex(ValueError,'尚未完成'):probe.resolve_models(ref,args.m4_run,allow_smoke=True)

    def test_resume_toy_inference_exports_without_training_or_threshold_search(self):
        with tempfile.TemporaryDirectory(dir=self.temp_root) as tmp:
            args,ref,data,weights=experiment_fixture(Path(tmp));actual=probe.m2.base.read_clip;calls=0
            def interrupted(*a,**kw):
                nonlocal calls
                calls+=1
                if calls==2:raise KeyboardInterrupt()
                return actual(*a,**kw)
            with (patch.object(probe,'r2plus1d_18',Tiny),
                  patch.object(torch.optim,'Adam',side_effect=AssertionError('No training')),
                  patch.object(probe.m2.base,'select_threshold',side_effect=AssertionError('No threshold search'))):
                with patch.object(probe.m2.base,'read_clip',side_effect=interrupted),self.assertRaises(KeyboardInterrupt):probe.run(args,ref)
                self.assertTrue((args.output/'cases/video_only/development_0.json').is_file())
                with patch.object(probe.m2.base,'read_clip',wraps=actual) as decode:summary=probe.run(args,ref)
                self.assertEqual(decode.call_count,3)
                with patch.object(probe,'r2plus1d_18',side_effect=AssertionError('Reuse complete result')):
                    self.assertEqual(probe.run(args,ref),summary)
            self.assertFalse(summary['training_performed']);self.assertFalse(summary['threshold_search'])
            self.assertFalse((args.output/'failure.json').exists())
            for weight in weights.values():self.assertEqual(probe.m2.sha256(weight['path']),weight['sha256'])
            records=json.loads((args.output/'records.json').read_text())
            self.assertEqual(len(records),20)
            self.assertTrue(all('logit' in r and 'eligible' in r for r in records))
            with zipfile.ZipFile(args.output.parent/'diagnostic_reports.zip') as archive:
                self.assertIsNone(archive.testzip());names=archive.namelist()
                self.assertIn('diagnostic/appearance_report.html',names)
                self.assertIn('diagnostic/predictions.csv',names)
                self.assertEqual(sum(n.endswith('.jpg') for n in names),2)
                self.assertFalse(any(n.endswith('.pt') for n in names))
            audit=probe.association_audit(data,ref['cohort'])
            self.assertEqual(audit['known_person_ids'],0);self.assertEqual(audit['known_scene_ids'],0)

    def test_reports_use_only_eligible_cases_and_matched_conversion_control(self):
        records=[dict(id='case',arm='model',condition='original',score=.3,logit=-.8,eligible=True,changed_fraction=0),
                 dict(id='case',arm='model',condition='background_roundtrip',score=.31,logit=-.7,eligible=True,changed_fraction=0),
                 dict(id='case',arm='model',condition='background_hue_plus',score=.51,logit=.04,eligible=True,changed_fraction=.1),
                 dict(id='excluded',arm='model',condition='background_hue_plus',score=.99,logit=5.,eligible=False,changed_fraction=0)]
        result=probe.summarize(records,{'model':dict(threshold=.5,sha256='fixture')})['models']['model']['conditions']['background_hue_plus']
        self.assertEqual(result['videos'],1);self.assertEqual(result['decision_flips'],1)
        self.assertAlmostEqual(result['mean_absolute_change_vs_conversion_control'],.2)

    def test_notebook_orders_ready_before_detached_inference_and_has_progress(self):
        codes=[''.join(c['source']) for c in make_notebook('hash','reference')['cells'] if c['cell_type']=='code']
        for code in codes:compile(code,'Appearance.ipynb','exec')
        self.assertEqual(len(codes),5);self.assertIn('flush=True',codes[0]);self.assertIn('TEMP-FILE-STATION',codes[0])
        self.assertIn("run('ready'",codes[2]);self.assertIn('start_new_session=True',codes[3])
        self.assertNotIn("run('train'",''.join(codes));self.assertNotIn('pip install torch',''.join(codes))


if __name__=='__main__':unittest.main()
