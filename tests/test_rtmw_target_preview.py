import copy
import http.client
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
import cv2
import numpy as np
from training import rtmw_target_tracking as tracking
from training.rtmw_target_preview import Preview,Handler,PreviewServer,ROOT


def detection(index,boxes,colors):
    return dict(frame_index=index,bboxes=boxes,appearance=colors)


class TrackingTests(unittest.TestCase):
    def setUp(self):
        self.red=[1.,0.,0.];self.blue=[0.,1.,0.];self.box=[10,10,50,100]

    def test_explicit_anchor_tracks_both_directions_despite_detection_reordering(self):
        frames=[]
        for i in range(9):
            boxes=[self.box,[60,10,100,100]];colors=[self.red,self.blue]
            if i%2:boxes.reverse();colors.reverse()
            frames.append(detection(i,boxes,colors))
        before=copy.deepcopy(frames);result=tracking.follow(frames,4,self.box,8)
        self.assertTrue(all(r['status']=='tracked' for r in result))
        for f,r in zip(frames,result):self.assertEqual(f['bboxes'][r['detection_index']],self.box)
        self.assertEqual(frames,before)

    def test_long_gap_stops_even_when_similar_person_reappears(self):
        frames=[detection(i,[self.box] if i==0 or i>=6 else [],[self.red] if i==0 or i>=6 else []) for i in range(10)]
        result=tracking.follow(frames,0,self.box,8)
        self.assertEqual(result[1]['status'],'uncertain');self.assertEqual(result[5]['status'],'lost')
        self.assertTrue(all(r['detection_index'] is None and r['status']=='lost' for r in result[5:]))

    def test_larger_different_colored_person_cannot_replace_target(self):
        frames=[detection(0,[self.box],[self.red]),detection(1,[[0,0,80,110]],[self.blue])]
        result=tracking.follow(frames,0,self.box,8)
        self.assertIsNone(result[1]['detection_index'])

    def test_ambiguous_identity_is_not_resolved_by_size_or_order(self):
        f=detection(1,[[11,10,51,100],[12,10,52,100]],[self.red,self.red])
        self.assertEqual(tracking.choose(f,self.box,self.red),(None,'ambiguous_identity'))

    def test_overlap_and_outside_joints_are_masked_without_restoring_points(self):
        p=np.full((133,2),[30.,50.]);p[13]=[-2,40]
        frame=dict(bboxes=[self.box,[25,45,45,90]],keypoints=[p.tolist(),p.tolist()],scores=[[1.]*133]*2)
        points,scores,mask,warnings=tracking.screened_pose(frame,0,120,120)
        self.assertFalse(mask.any());self.assertFalse(points.any());self.assertFalse(scores.any())
        self.assertIn('overlapping_person_joints_masked',warnings)

    def test_changed_anchor_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'changed'):tracking.follow([detection(0,[self.box],[self.red])],0,[70,10,90,100],8)

    def test_merged_target_and_reflection_box_is_not_a_reliable_match(self):
        merged=detection(1,[[0,25,105,95]],[self.red])
        self.assertEqual(tracking.choose(merged,self.box,self.red,self.box),(None,'expanded_target_box'))


class FakeModel:
    def __init__(self):self.calls=0
    def detector(self,image):return np.array([[10,5,75,95]],np.float32)
    def pose(self,image,bboxes):
        p=np.full((len(bboxes),133,2),[40.,50.],np.float32)
        return p,np.ones((len(bboxes),133),np.float32)
    def __call__(self,image):
        self.calls+=1;b=self.detector(image);p,s=self.pose(image,b)
        return dict(bboxes=b.tolist(),keypoints=p.tolist(),scores=s.tolist())


class PreviewHTTPTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);video=self.root/'clip.avi'
        writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'MJPG'),8,(100,100))
        self.assertTrue(writer.isOpened())
        for i in range(8):writer.write(np.full((100,100,3),[30,60,180],np.uint8))
        writer.release();self.app=Preview(self.root/'output',ROOT/'work/rtmw_assets');self.app.model=FakeModel()
        self.video=self.app.register(video,'example');self.server=PreviewServer(('127.0.0.1',0),Handler);self.server.app=self.app
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start()

    def tearDown(self):
        self.server.shutdown();self.server.server_close();self.app.pool.shutdown();self.thread.join();self.temp.cleanup()

    def request(self,path,body=None,headers=None):
        conn=http.client.HTTPConnection('127.0.0.1',self.server.server_port,timeout=10)
        h={'X-Preview-Request':'1','Content-Type':'application/json'} if headers is None else headers
        conn.request('GET' if body is None else 'POST',path,body=json.dumps(body) if body is not None else None,headers=h)
        r=conn.getresponse();raw=r.read();status=r.status;mime=r.getheader('Content-Type');conn.close()
        return status,json.loads(raw) if 'json' in mime else raw

    def job(self,kind,body):
        status,value=self.request('/api/'+kind,body);self.assertEqual(status,200)
        for _ in range(200):
            _,job=self.request('/api/job?id='+value['job_id'])
            if job['status'] in ('complete','failed'):return job
            time.sleep(.01)
        self.fail('Job did not finish')

    def test_page_and_exact_frame_are_served_and_invalid_paths_rejected(self):
        status,page=self.request('/');self.assertEqual(status,200);self.assertIn('点击人物框'.encode(),page)
        status,jpeg=self.request('/api/frame?video_id='+self.video['id']+'&frame_index=3');self.assertEqual(status,200);self.assertTrue(jpeg.startswith(b'\xff\xd8'))
        self.assertEqual(self.request('/api/frame?video_id=../../secret&frame_index=0')[0],400)
        self.assertEqual(self.request('/api/candidates',{},headers={})[0],400)

    def test_real_http_selection_export_annotations_and_reuse(self):
        args=dict(video_id=self.video['id'],frame_index=4)
        self.assertEqual(self.job('candidates',args)['status'],'complete')
        first=self.job('track',dict(args,candidate_index=0));self.assertEqual(first['status'],'complete',first)
        r=first['result'];self.assertEqual(r['selection']['frame_index'],4);self.assertEqual(len(r['frames']),8)
        self.assertFalse(r['formal_training_ready']);self.assertFalse(r['fusion_training_allowed'])
        calls=self.app.model.calls;again=self.job('track',dict(args,candidate_index=0));self.assertEqual(again['status'],'complete')
        self.assertNotEqual(again['result']['run_id'],r['run_id']);self.assertEqual(self.app.model.calls,calls)
        note=[dict(frame_index=2,kind='bad_pose',text='脚点不可信')]
        self.assertEqual(self.request('/api/review',dict(video_id=self.video['id'],run_id=r['run_id'],annotations=note))[0],200)
        status,saved=self.request('/api/export?video_id='+self.video['id']+'&run_id='+r['run_id'])
        self.assertEqual(status,200);self.assertEqual(saved['annotations'],note)
        self.assertTrue((self.app.output/self.video['id']/'runs'/(again['result']['run_id']+'.json')).exists())

    def test_invalid_anchor_fails_explicitly_without_substituting_another_person(self):
        args=dict(video_id=self.video['id'],frame_index=4);self.job('candidates',args)
        result=self.job('track',dict(args,candidate_index=99))
        self.assertEqual(result['status'],'failed');self.assertNotIn('result',result)

    def test_raw_upload_is_saved_and_duplicate_has_only_one_source(self):
        raw=(self.root/'clip.avi').read_bytes()
        for _ in range(2):
            conn=http.client.HTTPConnection('127.0.0.1',self.server.server_port,timeout=10)
            conn.request('POST','/api/upload',body=raw,headers={'X-Preview-Request':'1','X-File-Name':'%E6%B5%8B%E8%AF%95.avi'})
            response=conn.getresponse();value=json.loads(response.read());conn.close()
            self.assertEqual(response.status,200);self.assertEqual(value['name'],'测试.avi');self.assertEqual(value['id'],self.video['id'])
        self.assertEqual((self.app.output/self.video['id']/'source.video').read_bytes(),raw)
        self.assertFalse(list(self.app.output.glob('*.upload')))

    def test_duplicate_server_cannot_bind_the_same_port(self):
        with self.assertRaises(OSError):PreviewServer(('127.0.0.1',self.server.server_port),Handler)

    def test_stop_refuses_active_jobs_and_stops_idle_server(self):
        self.app.jobs['test']=dict(status='running')
        self.assertEqual(self.request('/api/stop',{})[0],400)
        self.app.jobs['test']['status']='complete'
        self.assertEqual(self.request('/api/stop',{}),(200,dict(stopped=True)))
        self.thread.join(timeout=2);self.assertFalse(self.thread.is_alive())


if __name__=='__main__':unittest.main()
