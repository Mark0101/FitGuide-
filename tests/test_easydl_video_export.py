import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
import pandas as pd
from training.export_easydl_knees_video import window,clip_label,remove_duplicates,make_zip,label_names,plan,TASK_FILES
from training.summarize_ohp_two_errors import join_tasks


class VideoExportTests(unittest.TestCase):
    def test_window_is_not_chosen_using_labels(self):
        self.assertEqual(window(3.),(0.,3.))
        start,end=window(20.)
        self.assertAlmostEqual(end-start,9.6)
        self.assertAlmostEqual((start+end)/2,10.)

    def test_unknown_positive_crop_never_becomes_negative(self):
        self.assertEqual(clip_label([],2,6,30),0)
        self.assertIsNone(clip_label([[0.,1.]],2,6,30))
        self.assertEqual(clip_label([[3.,4.]],2,6,30),1)
        self.assertIsNone(clip_label([[0.,2.]],2,6,30))
        with self.assertRaises(ValueError): clip_label([[2.,1.]],0,3,30)

    def test_duplicate_prefers_external_validation(self):
        rows=[dict(sample_id='a',split='train',label=0,source_sha256='same',group_id='a'),dict(sample_id='b',split='valid',label=0,source_sha256='same',group_id='b')]
        kept,excluded=remove_duplicates(rows)
        self.assertEqual([r['sample_id'] for r in kept],['b'])
        self.assertEqual(excluded[0]['reason'],'duplicate_content')
        rows[0]['label']=1
        with self.assertRaises(ValueError): remove_duplicates(rows)

    def test_archive_has_matching_video_json_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp); rows=[]
            for label in [0,1]:
                p=out/f'{label}.mp4'; p.write_bytes(b'fixture-not-real-video')
                rows.append(dict(split='train',export_label=label,archive_path=f'Knees_{"error" if label else "noerror"}/{label}.mp4',output_path=p.name,bytes=p.stat().st_size,cropped=False))
            report=make_zip(out,rows,'train','pack.zip')
            self.assertEqual(report['clips'],2)
            self.assertEqual(report['json_annotations'],2)
            with zipfile.ZipFile(out/'pack.zip') as z:
                self.assertEqual(set(z.namelist()),{'0.mp4','0.json','1.mp4','1.json'})
                self.assertEqual(json.loads(z.read('0.json')),{'labels':[{'name':'Knees_noerror'}]})
                self.assertEqual(json.loads(z.read('1.json')),{'labels':[{'name':'Knees_error'}]})
                self.assertEqual(z.read('1.mp4'),b'fixture-not-real-video')

    def test_elbow_archive_uses_elbow_labels(self):
        self.assertEqual(label_names('Elbow'),('Elbow_noerror','Elbow_error'))
        with self.assertRaises(ValueError): label_names('unknown')
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp); rows=[]
            for label in [0,1]:
                path=out/f'{label}.mp4'; path.write_bytes(b'fixture')
                rows.append(dict(split='train',export_label=label,archive_path=f'{label_names("Elbow")[label]}/{label}.mp4',output_path=path.name,bytes=7,cropped=False))
            report=make_zip(out,rows,'train','elbow.zip','Elbow')
            self.assertEqual(set(report['counts']),{'Elbow_error','Elbow_noerror'})
            with zipfile.ZipFile(out/'elbow.zip') as z:
                self.assertEqual(json.loads(z.read('1.json')),{'labels':[{'name':'Elbow_error'}]})

    def test_joint_labels_allow_both_errors_and_preserve_unknown(self):
        keys=dict(sample_id=['a','b'],split=['train','valid'],group_id=['a','b'],source_sha256=['a','b'],start=[0.,0.],end=[3.,3.])
        k=pd.DataFrame(dict(**keys,export_label=[1,None]))
        e=pd.DataFrame(dict(**keys,export_label=[1,0]))
        joint=join_tasks(k,e)
        self.assertEqual(tuple(joint.loc[0,['Knees','Elbow']]),(1,1))
        self.assertTrue(pd.isna(joint.loc[1,'Knees']))
        e.loc[0,'start']=1.
        with self.assertRaises(ValueError): join_tasks(k,e)

    def test_squat_plan_uses_correct_labels_and_never_reads_test_media(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            folder=root/'Squat/Labeled_Dataset/Labels'
            folder.mkdir(parents=True)
            (folder/TASK_FILES['KIE']).write_text('{"a":[],"b":[[0,1]]}')
            (folder/TASK_FILES['KFE']).write_text('{"a":[[0,1]],"b":[]}')
            for name in ['a','b']:
                (root/f'{name}.mp4').write_bytes(name.encode())
            rows=[]
            for task,values in [('KIE',[0,1]),('KFE',[1,0])]:
                for name,split,label in zip(['a','b'],['train','valid'],values):
                    rows.append(dict(sample_id=f'squat:{name}',error_code=task,group_id=name,
                                     source_path=f'{name}.mp4',split=split,label=label))
                rows.append(dict(sample_id='squat:reserved',error_code=task,group_id='reserved',
                                 source_path='missing-test.mp4',split='test',label=0))
            manifest=pd.DataFrame(rows)
            with patch('training.export_easydl_knees_video.ROOT',root), \
                 patch('training.export_easydl_knees_video.inspect_video',return_value=dict(duration=3.,fps=30,bytes=1)) as inspect:
                for task,expected in [('KIE',{'a':0,'b':1}),('KFE',{'a':1,'b':0})]:
                    kept,excluded=plan(manifest,task)
                    self.assertFalse(excluded)
                    self.assertEqual({r['sample_id'].split(':')[-1]:r['export_label'] for r in kept},expected)
                    self.assertEqual({r['error_code'] for r in kept},{task})
                self.assertEqual(inspect.call_count,4)
                self.assertTrue(all('test' not in str(c.args[0]) for c in inspect.call_args_list))

    def test_squat_archives_keep_each_error_independent(self):
        for task in ['KIE','KFE']:
            with self.subTest(task=task), tempfile.TemporaryDirectory() as tmp:
                out=Path(tmp); rows=[]
                for label in [0,1]:
                    path=out/f'{label}.mp4'; path.write_bytes(b'fixture')
                    rows.append(dict(split='train',export_label=label,
                                     archive_path=f'{label_names(task)[label]}/{label}.mp4',
                                     output_path=path.name,bytes=7,cropped=False))
                report=make_zip(out,rows,'train','pack.zip',task)
                self.assertEqual(report['counts'],{task+'_noerror':1,task+'_error':1})
                with zipfile.ZipFile(out/'pack.zip') as z:
                    self.assertEqual(json.loads(z.read('0.json')),{'labels':[{'name':task+'_noerror'}]})
                    self.assertEqual(json.loads(z.read('1.json')),{'labels':[{'name':task+'_error'}]})

    def test_json_archive_rejects_duplicate_video_basenames(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows=[dict(split='train',export_label=label,archive_path=f'{label}/same.mp4',
                       output_path='unused.mp4',bytes=1,cropped=False) for label in [0,1]]
            with self.assertRaisesRegex(ValueError,'Duplicate video filenames'):
                make_zip(Path(tmp),rows,'train','pack.zip','Elbow')
            self.assertFalse((Path(tmp)/'pack.zip').exists())


if __name__=='__main__': unittest.main()
