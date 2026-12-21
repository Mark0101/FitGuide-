"""Cross-source pose triplets using reviewed M0 trajectories; no error labels."""
from __future__ import annotations

import json
from pathlib import Path
import random

import cv2
import numpy as np

try:
    from .md_data import sha256, verify_dataset
except ImportError:
    from md_data import sha256, verify_dataset

PROTOCOL='fitness_aqa_cvcspc_core_v1'
POSITIVE_GAP=15.
NEGATIVE_GAP=30.


def normalized_elevation(values, turn_type):
    y=np.asarray(values,dtype=float)
    if y.ndim!=1 or len(y)<5 or not np.isfinite(y).all():raise ValueError('Invalid trajectory')
    padded=np.pad(y,(2,2),mode='edge')
    y=np.median(np.stack([padded[k:k+len(y)] for k in range(5)]),axis=0)
    amplitude=float(np.ptp(y))
    if amplitude<1.:raise ValueError('Flat trajectory')
    # M0 trajectories use either image-y or its reverse; canonicalize standing high.
    if turn_type=='trough':height=(y-y.min())/amplitude
    elif turn_type=='peak':height=(y.max()-y)/amplitude
    else:raise ValueError('Unknown trajectory orientation')
    return 360*height-180


def make_manifest(root):
    root=Path(root);audit=verify_dataset(root)
    source=json.loads((root/'dataset.json').read_text(encoding='utf-8'))
    rows=[]
    for row in source['samples']:
        curve=normalized_elevation(json.loads((root/row['trajectory']).read_text(encoding='utf-8')),row['turn_type'])
        frames=row['first_half_indices']+row['second_half_indices']
        rows.append(dict(id=row['id'],group=row['group'],partition=row['partition'],video=row['video'],
            sha256=row['sha256'],trajectory_sha256=row['trajectory_sha256'],frames=frames,
            elevation=[float(curve[i]) for i in frames],width=row['width'],height=row['height']))
    return dict(protocol=PROTOCOL,m0_dataset_sha256=sha256(root/'dataset.json'),samples=rows,
        source_audit=audit,positive_gap=POSITIVE_GAP,negative_gap=NEGATIVE_GAP,
        identity_and_view_labels_available=False,
        limitation='Different source components are enforced; all-pair cross-subject/cross-view identity is not certified.')


def triplet(rows,index,seed):
    if len(rows)<2:raise ValueError('Need independent source videos')
    rng=random.Random(seed);anchor=rows[index]
    for _ in range(64):
        peer_index=rng.randrange(len(rows)-1)
        if peer_index>=index:peer_index+=1
        peer=rows[peer_index]
        if peer['partition']!=anchor['partition'] or peer['group']==anchor['group']:continue
        a=rng.randrange(len(anchor['frames']));angle=anchor['elevation'][a]
        positive=[i for i,p in enumerate(peer['elevation']) if abs(p-angle)<=POSITIVE_GAP]
        if not positive:continue
        p=rng.choice(positive);p_angle=peer['elevation'][p]
        negative=[i for i,n in enumerate(peer['elevation']) if min(abs(n-angle),abs(n-p_angle))>=NEGATIVE_GAP]
        if not negative:continue
        n=rng.choice(negative)
        return dict(anchor_id=anchor['id'],peer_id=peer['id'],anchor_index=index,peer_index=peer_index,
            slots=[a,p,n],frame_indices=[anchor['frames'][a],peer['frames'][p],peer['frames'][n]],
            elevations=[angle,p_angle,peer['elevation'][n]],positive_distance=abs(angle-p_angle),
            negative_distance=abs(angle-peer['elevation'][n]))
    raise ValueError('No reliable phase match within 64 attempts: '+anchor['id'])


def read_frames(path,indices,size):
    wanted=set(indices);capture=cv2.VideoCapture(str(path));images={}
    try:
        if not capture.isOpened():raise ValueError('Cannot open '+str(path))
        for i in range(max(wanted)+1):
            if not capture.grab():raise ValueError('Cannot decode frame '+str(i))
            if i not in wanted:continue
            ok,frame=capture.retrieve()
            if not ok:raise ValueError('Cannot retrieve frame '+str(i))
            h,w=frame.shape[:2];scale=size/max(h,w);rh,rw=max(1,round(h*scale)),max(1,round(w*scale))
            image=np.full((size,size,3),114,np.uint8);top,left=(size-rh)//2,(size-rw)//2
            image[top:top+rh,left:left+rw]=cv2.resize(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB),(rw,rh),interpolation=cv2.INTER_AREA)
            images[i]=image
    finally:capture.release()
    return np.stack([images[i] for i in indices])


def preview(root,rows,pair,path):
    a,b=rows[pair['anchor_index']],rows[pair['peer_index']]
    images=[read_frames(Path(root)/r['video'],[index],224)[0] for r,index in
            zip((a,b,b),pair['frame_indices'])]
    canvas=np.full((264,672,3),245,np.uint8)
    for i,(image,ident,angle) in enumerate(zip(images,(a['id'],b['id'],b['id']),pair['elevations'])):
        canvas[40:,224*i:224*(i+1)]=image
        cv2.putText(canvas,('A','P','N')[i]+' '+ident,(224*i+4,16),cv2.FONT_HERSHEY_SIMPLEX,.42,(25,25,25),1)
        cv2.putText(canvas,f'elevation {angle:.1f}',(224*i+4,32),cv2.FONT_HERSHEY_SIMPLEX,.42,(25,25,25),1)
    ok,encoded=cv2.imencode('.jpg',cv2.cvtColor(canvas,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,90])
    if not ok:raise ValueError('Preview encoding failed')
    Path(path).write_bytes(encoded.tobytes())
