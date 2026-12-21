import copy
from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import cv2
import numpy as np
import torch

from training import rtmw_pose_pilot as pose
from training import train_kfe_video as rgb


class PosePilotTests(unittest.TestCase):
    def test_selection_is_balanced_fit_only_and_group_independent(self):
        rows=[]
        for label in (0,1):
            for b,duration in enumerate((2.,3.5,5.)):
                for i in range(9):
                    rows.append(dict(id=f'{label}_{b}_{i}',partition='fit',label=label,
                        duration=duration,group=f'{label}_{b}_{i}',augmentation=False))
        extras=[dict(r,partition='external_validation',id='valid_'+r['id']) for r in rows]
        extras += [dict(r,augmentation=True,id='aug_'+r['id']) for r in rows]
        data=dict(samples=rows+extras);selected=pose.select_pilot(data)
        self.assertEqual(len(selected),24)
        self.assertEqual(Counter((r['label'],r['duration_bin']) for r in selected),
            Counter({(y,b):4 for y in (0,1) for b in range(3)}))
        self.assertEqual(len({r['group'] for r in selected}),24)
        self.assertTrue(all(r['partition']=='fit' and not r['augmentation'] for r in selected))
        self.assertEqual(selected,pose.select_pilot(data))

    def test_actual_frame_decode_and_letterbox_match_rgb(self):
        root=pose.ROOT/'work/rtmw_tests';root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as folder:
            path=Path(folder)/'frame_indices.mp4'
            writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),10,(64,48))
            self.assertTrue(writer.isOpened())
            for i in range(20):
                image=np.zeros((48,64,3),np.uint8)
                image[:]=[i*9,i*7,i*5];image[8:16,4+i:14+i]=255
                writer.write(image)
            writer.release()
            for duration in (.25,2.,2.7):
                indices,images,meta=pose.sampled_frames(path,duration)
                expected=np.clip(np.rint(np.linspace(0,duration,32,endpoint=False)*10).astype(int),0,19)
                self.assertEqual(indices,expected.tolist());self.assertEqual(len(images),len(set(indices)))
                canvas=np.stack([pose.letterbox_image(cv2.cvtColor(images[i],cv2.COLOR_BGR2RGB),32) for i in indices])
                tensor=torch.from_numpy(canvas).permute(3,0,1,2).float()/255
                tensor=(tensor-rgb.MEAN)/rgb.STD
                self.assertTrue(torch.equal(tensor,rgb.read_clip(path,0,duration,32,32)))
                self.assertEqual((meta['width'],meta['height']),(64,48))

    def test_coordinate_scale_padding_and_left_right_mapping(self):
        p=np.zeros((32,23,2),np.float32);p[:]=[19.5,9.5]
        transformed=pose.letterbox_points(p,100,50)
        np.testing.assert_allclose(transformed[0,0],[76.3,133.9],atol=1e-5)
        p=np.arange(32*23*2,dtype=np.float32).reshape(32,23,2)/10
        s=np.arange(32*23,dtype=np.float32).reshape(32,23)
        flipped,fs=pose.mirrored_points(p,s);restored,rs=pose.mirrored_points(flipped,fs)
        np.testing.assert_allclose(restored,p,atol=2e-5);np.testing.assert_array_equal(rs,s)
        self.assertEqual(float(fs[0,17]),float(s[0,20]))
        self.assertAlmostEqual(float(flipped[0,13,0]),383-float(p[0,14,0]),places=4)

    def test_masks_missing_points_and_one_visible_leg(self):
        p=np.full((32,23,2),10.,np.float32);s=np.zeros((32,23),np.float32)
        s[:,[11,13,15,17]]=.8
        self.assertEqual(pose.leg_coverage(p,s,100,100),1.)
        s[:16,13]=.2
        self.assertEqual(pose.leg_coverage(p,s,100,100),.5)
        p[16:,17,0]=100
        self.assertEqual(pose.leg_coverage(p,s,100,100),0.)
        p[0,0]=np.nan;s[0,1]=np.nan
        self.assertFalse(pose.valid_points(p,s,100,100)[:,:2].any())
        case=dict(frames=[dict(track_ids=[]) for _ in range(32)])
        p,s=pose.chosen_pose(case,None)
        self.assertFalse(p.any());self.assertFalse(s.any())

    def test_tracking_ignores_detection_order_and_handles_gaps(self):
        def frame(boxes):
            return dict(bboxes=boxes,keypoints=[np.full((133,2),10.).tolist() for _ in boxes],
                scores=[np.ones(133).tolist() for _ in boxes])
        a=[5,5,35,85];b=[65,5,95,85]
        frames=[frame([a,b]),frame([b,a]),frame([]),frame([a,b])]
        tracks=pose.assign_tracks(frames,100,100)
        self.assertEqual(frames[0]['track_ids'],[0,1]);self.assertEqual(frames[1]['track_ids'],[1,0])
        self.assertEqual(frames[3]['track_ids'],[0,1]);self.assertEqual(len(tracks),2)
        self.assertEqual(tracks[0]['frame_coverage'],.75)

    def test_no_detections_does_not_run_whole_image_pose_fallback(self):
        estimator=object.__new__(pose.Estimator)
        estimator.detector=Mock(return_value=np.empty((0,4)))
        estimator.pose=Mock(side_effect=AssertionError('Empty boxes must not invoke RTMW'))
        self.assertEqual(estimator(np.zeros((50,100,3),np.uint8)),dict(bboxes=[],keypoints=[],scores=[]))
        estimator.pose.assert_not_called()

    def test_detector_stays_bgr_and_pose_receives_sdk_rgb_order(self):
        estimator=object.__new__(pose.Estimator)
        estimator.detector=Mock(return_value=np.array([[0.,0.,100.,50.]]))
        estimator.pose=Mock(return_value=(np.zeros((1,133,2)),np.ones((1,133))))
        image=np.zeros((50,100,3),np.uint8);image[:]=[20,30,40]
        result=estimator(image)
        np.testing.assert_array_equal(estimator.detector.call_args.args[0],image)
        np.testing.assert_array_equal(estimator.pose.call_args.args[0][0,0],[40,30,20])
        self.assertEqual(len(result['scores'][0]),133)


if __name__=='__main__':unittest.main()
