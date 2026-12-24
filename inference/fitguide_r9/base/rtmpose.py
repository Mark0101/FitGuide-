# -*- coding: utf-8 -*-
"""RTMPose backend: rtmdet person detector + topdown RTMPose, both end2end ONNX.

Runs with NumPy, OpenCV and onnxruntime only. Produces exactly the same
COCO-17 candidate layout as the MediaPipe path in video_to_npz, so the
FocusPose3D pipeline, student and teacher modules stay untouched.

The ONNX files follow the rtmlib end2end export convention:
  detector:  input [1,3,320,320], outputs dets [1,N,5] (x1,y1,x2,y2,score)
             and labels [1,N] (0 = person), NMS already applied.
  pose:      input [B,3,256,192], outputs simcc_x [B,17,384] and
             simcc_y [B,17,512] (COCO-17 order, dynamic batch).
"""
import numpy as np

MEAN = np.array([123.675, 116.28, 103.53], 'f')   # ImageNet stats, RGB
STD = np.array([58.395, 57.12, 57.375], 'f')
DET_SIZE = 320
PAD_COLOR = 114
POSE_W, POSE_H = 192, 256
SIMCC_RATIO = 2.0                                  # 384 = 2*192, 512 = 2*256


def _session(path):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=opts, providers=['CPUExecutionProvider'])


def letterbox(bgr, size=DET_SIZE):
    """Resize with aspect ratio kept, pad to a square. Returns canvas and
    the (scale, left, top) needed to map boxes back to the original frame."""
    import cv2
    h, w = bgr.shape[:2]
    scale = min(size / h, size / w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    resized = cv2.resize(bgr, (nw, nh))
    canvas = np.full((size, size, 3), PAD_COLOR, np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    return canvas, scale, left, top


def pose_affine(box, size=(POSE_W, POSE_H), *, preserve_aspect=False):
    """Center/scale affine for one box, mmpose topdown convention.

    Returns (matrix 2x3 for cv2.warpAffine, inverse map). scale = 1.25 * wh.
    """
    x1, y1, x2, y2 = box
    center = np.array([(x1 + x2) * .5, (y1 + y2) * .5])
    scale = np.maximum(np.array([x2 - x1, y2 - y1]) * 1.25, 4.)
    if preserve_aspect:
        shape = np.asarray(size,dtype=float)
        scale = shape*np.max(scale/shape)
    s = np.array(size, 'f') / scale
    mat = np.array([[s[0], 0., size[0] * .5 - center[0] * s[0]],
                    [0., s[1], size[1] * .5 - center[1] * s[1]]])
    return mat.astype('f'), dict(center=center, scale=scale, size=np.array(size, 'f'))


def invert_affine(pts, meta):
    """Map points from pose-input space back to the original image."""
    center, scale, size = meta['center'], meta['scale'], meta['size']
    return (pts - size * .5) * scale / size + center


def decode_simcc(simcc_x, simcc_y):
    """SimCC argmax decode with calibrated scores in [0, 1]."""
    vx = simcc_x.max(2)
    vy = simcc_y.max(2)
    px = simcc_x.argmax(2).astype('f') / SIMCC_RATIO
    py = simcc_y.argmax(2).astype('f') / SIMCC_RATIO
    return np.stack([px, py], -1), np.clip(np.minimum(vx, vy), 0., 1.)


class Rtmpose:
    """Two-session detector+pose backend. Safe to construct once per video."""

    def __init__(self, det_path, pose_path, det_thresh=.4, kpt_thresh=.3, *, preserve_aspect=False):
        self.preserve_aspect = preserve_aspect
        self.det = _session(det_path)
        self.pose = _session(pose_path)
        self.det_thresh = float(det_thresh)
        self.kpt_thresh = float(kpt_thresh)

    def detect_persons(self, bgr):
        import cv2
        canvas, scale, left, top = letterbox(bgr)
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        blob = ((rgb.astype('f') - MEAN) / STD).transpose(2, 0, 1)[None]
        dets, labels = self.det.run(None, {'input': blob})
        dets, labels = dets[0], labels[0]
        keep = (labels == 0) & (dets[:, 4] > self.det_thresh)
        dets = dets[keep]
        if not len(dets):
            return np.zeros((0, 4), 'f')
        boxes = np.stack([(dets[:, 0] - left) / scale, (dets[:, 1] - top) / scale,
                          (dets[:, 2] - left) / scale, (dets[:, 3] - top) / scale], -1)
        return boxes.astype('f')

    def estimate(self, bgr, boxes):
        """Topdown pose for every box. Returns (kpts[N,17,3] xy+score, meta)."""
        import cv2
        if not len(boxes):
            return np.zeros((0, 17, 3), 'f'), []
        metas = []
        batch = np.empty((len(boxes), 3, POSE_H, POSE_W), 'f')
        for i, box in enumerate(boxes):
            mat, meta = pose_affine(box, preserve_aspect=self.preserve_aspect)
            warped = cv2.warpAffine(bgr, mat, (POSE_W, POSE_H))
            rgb = cv2.cvtColor(warped, cv2.COLOR_BGR2RGB)
            batch[i] = ((rgb.astype('f') - MEAN) / STD).transpose(2, 0, 1)
            metas.append(meta)
        sx, sy = self.pose.run(None, {'input': batch})
        pts, scores = decode_simcc(sx, sy)
        out = np.zeros_like(pts)
        for i in range(len(boxes)):
            out[i] = invert_affine(pts[i], metas[i])
        result = np.concatenate([out, scores[..., None]], -1).astype('f')
        return result, metas

    def __call__(self, bgr, max_people):
        """Full frame -> (xy[K,17,3], order) sorted by median x like MediaPipe."""
        boxes = self.detect_persons(bgr)
        if len(boxes) > max_people:
            order = np.argsort(boxes[:, [2, 0]].mean(1))[:max_people]
            boxes = boxes[order]
        kpts, _ = self.estimate(bgr, boxes)
        if not len(kpts):
            return kpts, np.arange(0)
        visible = kpts[..., 2] >= self.kpt_thresh
        x = np.where(visible, kpts[..., 0], np.nan)
        with np.errstate(invalid='ignore'):
            order = np.argsort(np.nanmedian(x, 1), kind='stable')
        return kpts[order], order
