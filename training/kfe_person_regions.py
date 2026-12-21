"""Label-independent, fixed-per-video person regions for the KFE E2 control."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.models.detection import ssdlite320_mobilenet_v3_large

WEIGHTS_URL = 'https://download.pytorch.org/models/ssdlite320_mobilenet_v3_large_coco-a79551df.pth'
POLICY = dict(version=1, detector='ssdlite320_mobilenet_v3_large_coco_v1',
              frames=9, score_min=.45, area_min=.015, margin=.15,
              min_frames=6, max_crop_area=.85, ambiguity_ratio=.85)
FULL = [0., 0., 1., 1.]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def area(box):
    return max(0., box[2]-box[0])*max(0., box[3]-box[1])


def iou(a, b):
    intersection = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    return intersection/max(1e-9, area(a)+area(b)-intersection)


def choose_region(frames):
    """Consume detections only; error labels and intervals cannot affect selection."""
    chosen = []
    for candidates in frames:
        ranked = []
        for item in candidates:
            box, confidence = item['box'], item['score']
            if confidence < POLICY['score_min'] or area(box) < POLICY['area_min']: continue
            cx, cy = (box[0]+box[2])/2, (box[1]+box[3])/2
            rank = confidence*np.sqrt(area(box))*(1-.35*np.hypot(cx-.5, cy-.5))
            ranked.append((float(rank), box))
        ranked.sort(key=lambda item: item[0], reverse=True)
        if not ranked: continue
        if len(ranked)>1 and ranked[1][0]>=POLICY['ambiguity_ratio']*ranked[0][0] and iou(ranked[0][1], ranked[1][1])<.2:
            return FULL.copy(), 'ambiguous_people'
        chosen.append(ranked[0][1])
    if len(chosen)<POLICY['min_frames']: return FULL.copy(), 'insufficient_detections'
    if any(iou(a,b)<.15 for a,b in zip(chosen, chosen[1:])): return FULL.copy(), 'unstable_subject'
    boxes = np.array(chosen)
    x0,y0 = boxes[:,:2].min(axis=0); x1,y1 = boxes[:,2:].max(axis=0)
    dx,dy = (x1-x0)*POLICY['margin'], (y1-y0)*POLICY['margin']
    result = [float(max(0,x0-dx)), float(max(0,y0-dy)), float(min(1,x1+dx)), float(min(1,y1+dy))]
    return (FULL.copy(), 'region_already_full') if area(result)>POLICY['max_crop_area'] else (result, 'person_crop')


def load_detector(weights, device):
    model = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None)
    model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True), strict=True)
    return model.to(device).eval()


@torch.inference_mode()
def detect_video(model, path, device):
    cap = cv2.VideoCapture(str(path))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not cap.isOpened() or count<1: raise ValueError('Unreadable video: '+str(path))
    indices = np.rint(np.linspace(0, count-1, POLICY['frames'])).astype(int)
    images, shapes = [], []
    try:
        for index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index)); ok, frame = cap.read()
            if not ok: raise ValueError('Unreadable selected video frame')
            h,w = frame.shape[:2]; scale = min(1.,640/max(h,w))
            frame = cv2.resize(frame, (round(w*scale), round(h*scale)), interpolation=cv2.INTER_AREA)
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            shapes.append(image.shape[:2])
            images.append(torch.from_numpy(image).permute(2,0,1).float().div(255).to(device))
    finally:
        cap.release()
    predictions = model(images)
    frames = []
    for pred,(h,w) in zip(predictions, shapes):
        people = []
        for box,score,label in zip(pred['boxes'].cpu().tolist(),pred['scores'].cpu().tolist(),pred['labels'].cpu().tolist()):
            if label!=1 or score<POLICY['score_min']: continue
            norm = np.clip(np.array(box)/[w,h,w,h],0,1).tolist()
            if area(norm)>0: people.append(dict(box=norm, score=score))
        frames.append(people)
    roi,reason = choose_region(frames)
    return dict(roi=roi, status=reason, frame_indices=indices.tolist(), detections=frames)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--local-manifest', type=Path)
    args = p.parse_args()
    raw = (args.data/'dataset.json').read_bytes(); data = json.loads(raw)
    if data.get('formal_test_included') is not False: raise ValueError('Only the frozen train/valid bundle is accepted')
    rows = [r for r in data['samples'] if not r['augmentation']]
    if any(r['partition'] not in ('fit','development','calibration','external_validation') for r in rows): raise ValueError('Test media are not accepted')
    locations = {}
    if args.local_manifest:
        import csv
        with args.local_manifest.open(encoding='utf-8-sig', newline='') as f:
            locations = {r['sample_id']:args.local_manifest.parent/r['output_path'].replace('\\','/') for r in csv.DictReader(f)}
    expected = dict(protocol='kfe_e2_person_regions', source_dataset_sha256=hashlib.sha256(raw).hexdigest(),
                    detector_sha256=sha256(args.weights), policy=POLICY)
    if args.output.exists():
        result = json.loads(args.output.read_text(encoding='utf-8'))
        if any(result[k]!=v for k,v in expected.items()): raise ValueError('Existing regions use a different policy, detector or dataset')
    else:
        result = dict(expected, complete=False, records={})
        args.output.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(4)
    model = load_detector(args.weights, device)
    for index,row in enumerate(rows):
        if row['id'] in result['records']:
            if result['records'][row['id']]['video_sha256']!=row['sha256']: raise ValueError('Cached video hash differs')
            continue
        path = locations[row['id']] if locations else args.data/row['path']
        if sha256(path)!=row['sha256']: raise ValueError('Video content differs: '+row['id'])
        record = detect_video(model, path, device)
        record.update(video_sha256=row['sha256'], partition=row['partition'])
        result['records'][row['id']] = record
        if (index+1)%25==0 or index==0 or index+1==len(rows):
            result['counts'] = dict(Counter(r['status'] for r in result['records'].values()))
            result['complete'] = len(result['records'])==len(rows)
            temporary = args.output.with_suffix('.partial')
            temporary.write_text(json.dumps(result,separators=(',',':')),encoding='utf-8'); temporary.replace(args.output)
            print(json.dumps(dict(done=index+1,total=len(rows),status_counts=result['counts'])),flush=True)


if __name__=='__main__': main()
