"""Wire the real J1 checkpoint and reviewed RTMW pilot into PG; not an effect trial."""
from __future__ import annotations
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile
import numpy as np
import torch

try:
    from . import train_vjepa_j0 as j0
    from . import rtmw_pose_pilot as pose
    from .vjepa_pose_fusion import PoseGuidedFusion,temporal_features
except ImportError:
    import train_vjepa_j0 as j0
    import rtmw_pose_pilot as pose
    from vjepa_pose_fusion import PoseGuidedFusion,temporal_features

ROOT=Path(__file__).resolve().parents[1]
J1_SHA='c01588d9a16d52faa9281c841fba6c7177edc66849a1d61bf4439c77fcf77628'


def check(args):
    torch.set_num_threads(4);torch.manual_seed(42)
    manifest=json.loads((args.pilot/'manifest.json').read_text(encoding='utf-8'))
    if manifest['signature']['protocol']!=pose.PROTOCOL or manifest['signature']['runtime'].get('pose_color_order')!='RGB':raise ValueError('Require the corrected RGB RTMW pilot')
    if manifest['signature']['code_sha256']!=pose.sha256(Path(pose.__file__)):raise ValueError('Pose extractor source changed')
    reviews=json.loads((args.pilot/'subject_review.json').read_text(encoding='utf-8'))
    candidates=[]
    for label in (0,1):
        found=[r for r in manifest['samples'] if r['label']==label and reviews.get(r['id'],{}).get('approved')]
        if not found:raise ValueError('Need a reviewed fit subject in each class')
        candidates.append(found[0])
    with zipfile.ZipFile(args.weights) as z:
        names=[n for n in z.namelist() if n.endswith('/best.pt')]
        if len(names)!=1:raise ValueError('Expected exactly one J1 best.pt')
        content=z.read(names[0])
    if hashlib.sha256(content).hexdigest()!=J1_SHA:raise ValueError('Wrong J1 checkpoint')
    state=torch.load(io.BytesIO(content),map_location='cpu',weights_only=True)
    reference=j0.probe.verify_assets(args.assets)
    encoder=j0.probe.build_encoder(args.assets,reference);j0.probe.configure_scope(encoder,'last2')
    rgb=j0.Model(encoder);j0.restore_delta(rgb,state,state['config']);rgb.requires_grad_(False).eval().to(args.device)
    visual=[];points=[];scores=[];masks=[];base_logits=[];base_scores=[];token_shapes=[]
    with torch.inference_mode():
        for row in candidates:
            if row['partition']!='fit' or row.get('augmentation'):raise ValueError('Smoke training must use fit originals')
            if pose.sha256(args.data/row['path'])!=row['sha256']:raise ValueError('Source changed')
            x=j0.Videos(args.data,[row],dict(frames=32,size=384))[0][0][None].to(args.device)
            with torch.autocast(device_type=args.device,dtype=torch.bfloat16,enabled=args.device=='cuda'):
                tokens=rgb.encoder(x);logit=rgb.head(tokens.mean(1)).flatten();score=logit.sigmoid()
            visual.append(temporal_features(tokens).cpu());base_logits.append(logit.float().cpu());base_scores.append(score.float().cpu());token_shapes.append(list(tokens.shape))
            case=json.loads((args.pilot/'cases'/(row['id'].replace(':','_')+'.json')).read_text(encoding='utf-8'))
            case_path=args.pilot/'cases'/(row['id'].replace(':','_')+'.json')
            review=reviews[row['id']]
            if review['source_sha256']!=row['sha256'] or review['case_sha256']!=pose.sha256(case_path):raise ValueError('Subject review refers to different pose data')
            if case['source_sha256']!=row['sha256']:raise ValueError('Pose source changed')
            p,s=pose.chosen_pose(case,reviews[row['id']]['track_id']);meta=case['metadata']
            # Check actual frame numbers, not just equal sequence lengths.
            indices,_,_=pose.sampled_frames(args.data/row['path'],row['duration'])
            if indices!=case['frame_indices']:raise ValueError('RGB and pose frames differ')
            mask=pose.valid_points(p,s,meta['width'],meta['height'])
            points.append(pose.letterbox_points(p,meta['width'],meta['height'])/384)
            scores.append(s);masks.append(mask)
            print('J1_TOKENS_AND_POSE',row['id'],list(tokens.shape),flush=True)
    # Clone outside inference_mode so autograd may save the cached inputs.
    v=torch.cat(visual).clone();p=torch.from_numpy(np.stack(points));s=torch.from_numpy(np.stack(scores));m=torch.from_numpy(np.stack(masks))
    logits=torch.cat(base_logits).clone();saved_scores=torch.cat(base_scores).clone()
    del rgb,encoder
    if args.device=='cuda':torch.cuda.empty_cache()
    model=PoseGuidedFusion();before=model.skeleton.input.weight.detach().clone()
    if not torch.equal(model(v,p,s,m,logits),logits):raise ValueError('Initial residual changed RGB logits')
    quality=model.skeleton(p,s,m)[1]
    if not (quality.sum(1)>0).all():raise ValueError('Reviewed pose lacks reliable hips/knees/ankles')
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4);losses=[]
    for _ in range(3):
        optimizer.zero_grad();loss=torch.nn.functional.binary_cross_entropy_with_logits(model(v,p,s,m,logits),torch.tensor([0.,1.]),pos_weight=torch.tensor(259/535))
        if not torch.isfinite(loss):raise ValueError('Nonfinite fusion loss')
        loss.backward()
        if any(param.grad is not None and not torch.isfinite(param.grad).all() for param in model.parameters()):raise ValueError('Nonfinite fusion gradient')
        optimizer.step();losses.append(float(loss.detach()))
    changed=not torch.equal(before,model.skeleton.input.weight)
    if not changed:raise ValueError('Skeleton encoder never updated')
    missing=torch.zeros_like(m)
    fallback=model.predict_scores(v,p,s,missing,logits,saved_scores)
    if not torch.equal(fallback,saved_scores):raise ValueError('Missing pose changed original RGB scores')
    report=dict(protocol='fitguide_pg_wiring_smoke_v1',ids=[r['id'] for r in candidates],J1_checkpoint_sha256=J1_SHA,
        official_encoder_sha256=pose.sha256(args.assets/'encoder.pt'),token_shapes=token_shapes,
        temporal_shape=list(v.shape),pose_shape=list(p.shape),mean_pose_quality=quality.mean(1).detach().tolist(),
        real_optimizer_updates=3,skeleton_weights_changed=changed,finite_gradients=True,
        frozen_RGB_encoder=True,initial_residual_zero=True,missing_pose_exact_RGB_score=True,
        loss_for_wiring_diagnostics_only=losses,KFE_accuracy_evaluated=False,formal_training_complete=False,
        code_sha256={n:pose.sha256(Path(__file__).with_name(n)) for n in ('check_vjepa_pose_fusion.py','vjepa_pose_fusion.py','rtmw_pose_pilot.py')})
    pose.save(args.pilot/'fusion_wiring_smoke.json',report)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--pilot',type=Path,default=ROOT/'reports/rtmw_pose_pilot_rgb_20261211')
    parser.add_argument('--assets',type=Path,default=ROOT/'work/vjepa_probe_assets');parser.add_argument('--data',type=Path,default=ROOT/'work/md_m2_data')
    parser.add_argument('--weights',type=Path,default=Path('C:/Users/18928/Downloads/j1_seed42_weights.zip'));parser.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    check(parser.parse_args())
