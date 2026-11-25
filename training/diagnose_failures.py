"""Audit KIE/Elbow using train/validation only; no fitting or threshold changes."""
import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from training.pose_features import cache_name, task_coverage
from training.train_baseline import metrics

OUT=Path('reports/kie_elbow_diagnosis'); OUT.mkdir(parents=True,exist_ok=True)
ROOT=Path('data/raw/fitness_aqa/labeled')
CACHE=Path('data/processed/pose_v2')
TASKS={'KIE':('squat','Squat/Labeled_Dataset/Labels/error_knees_inward.json',[23,24,25,26,27,28]),
       'Elbow':('overhead_press','OHP/Labeled_Dataset/Labels/error_elbows.json',[11,12,13,14,15,16])}

def error_mask(times, intervals):
    mask=np.zeros(len(times),dtype=bool)
    for start,end in intervals: mask |= (times>=start)&(times<=end)
    return mask


def longest_gap(visible):
    best=run=0
    for value in visible:
        run=0 if value else run+1; best=max(best,run)
    return best/max(1,len(visible))


def main():
    manifest=pd.read_csv('data/processed/fitness_aqa_manifest.csv')
    all_rows=[]; thresholds=[]; selections=[]
    for code,(exercise,label_file,joints) in TASKS.items():
        labels=json.loads((ROOT/label_file).read_text(encoding='utf-8'))
        predictions=pd.read_csv(f'models/rf_v1/{exercise}_{code.lower()}_predictions.csv')
        predictions=predictions[predictions.split.isin(['train','valid'])].set_index('sample_id')
        task=manifest[(manifest.error_code==code)&manifest.split.isin(['train','valid'])].sort_values('sample_id')
        for r in task.itertuples():
            path=ROOT/r.source_path; cap=cv2.VideoCapture(str(path))
            n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps=cap.get(cv2.CAP_PROP_FPS); cap.release()
            assert fps>0 and n>0
            duration=n/fps; sid=r.sample_id.split(':')[1]; intervals=labels[sid]
            assert int(bool(intervals))==r.label
            times=np.linspace(0,(n-1)/fps,min(n,96))
            mask=error_mask(times,intervals)
            record=dict(sample_id=r.sample_id,exercise=exercise,error_code=code,split=r.split,label=r.label,
                source_path=r.source_path,duration=duration,error_fraction=float(mask.mean()),
                error_frames_96=int(mask.sum()),error_frames_32=int(error_mask(np.linspace(0,(n-1)/fps,32),intervals).sum()),
                annotation_out_of_range=any(a<0 or b>duration+1/fps or b<a for a,b in intervals),
                intervals=json.dumps(intervals),probability=np.nan)
            cache=CACHE/cache_name(r.sample_id)
            if not cache.exists():
                record.update(status='extraction_failed',quality=0)
            else:
                with np.load(cache,allow_pickle=False) as z:
                    v=z['raw_visibility']; positions=z['raw_positions']
                assert len(v)==len(times),r.sample_id
                visible=v>=.5; both=visible[:,joints].all(axis=1)
                left=visible[:,joints[::2]].all(axis=1); right=visible[:,joints[1::2]].all(axis=1)
                anchor=visible[:,[23,24]].any(axis=1)&visible[:,[11,12]].any(axis=1)
                quality=task_coverage(v,code)
                record.update(quality=quality,status='accepted' if quality>=.45 else 'rejected',
                    left_quality=float(left.mean()),right_quality=float(right.mean()),
                    either_side_quality=float((left|right).mean()),anchor_quality=float(anchor.mean()),
                    longest_joint_gap=max(longest_gap(visible[:,j]) for j in joints),
                    error_quality=float(both[mask].mean()) if mask.any() else np.nan,
                    zero_pose_fraction=float((~visible.any(axis=1)).mean()))
                for j in joints: record[f'joint_{j}_visible']=float(visible[:,j].mean())
                cvs=[]
                for a,b in zip(joints[:-2],joints[2:]):
                    valid=visible[:,a]&visible[:,b]
                    lengths=np.linalg.norm(positions[valid,a]-positions[valid,b],axis=1)
                    if len(lengths)>=5 and lengths.mean()>1e-6:cvs.append(lengths.std()/lengths.mean())
                record['max_bone_length_cv']=float(max(cvs)) if cvs else np.nan
                if r.sample_id in predictions.index:
                    p=float(predictions.loc[r.sample_id,'probability']);record['probability']=p
                    record['prediction']=int(p>=.5)
                    record['outcome']=('TP' if p>=.5 else 'FN') if r.label else ('FP' if p>=.5 else 'TN')
            all_rows.append(record)
        frame=pd.DataFrame([r for r in all_rows if r['error_code']==code])
        valid=frame[(frame.split=='valid')&(frame.status=='accepted')]
        for threshold in np.linspace(.05,.95,91):
            thresholds.append(dict(error_code=code,threshold=float(threshold),**metrics(valid.label,valid.probability,threshold)))
        pools=[('false_negative',(frame.split=='valid')&(frame.outcome=='FN'),6),
               ('rejected_positive',(frame.split=='valid')&(frame.status=='rejected')&(frame.label==1),6),
               ('rejected_negative',(frame.split=='valid')&(frame.status=='rejected')&(frame.label==0),4),
               ('accepted_negative',(frame.split=='valid')&(frame.status=='accepted')&(frame.label==0),4)]
        for category,mask,count in pools:
            chosen=frame[mask].sample(n=min(count,int(mask.sum())),random_state=42).copy()
            chosen['audit_category']=category;selections.append(chosen)
        print(code,'audited',len(frame),'selected',sum(len(s) for s in selections if len(s) and s.error_code.iloc[0]==code),flush=True)
    frame=pd.DataFrame(all_rows)
    frame.to_csv(OUT/'all_train_valid.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(thresholds).to_csv(OUT/'validation_thresholds.csv',index=False,encoding='utf-8-sig')
    selected=pd.concat(selections,ignore_index=True)
    selected.to_csv(OUT/'selected_40.csv',index=False,encoding='utf-8-sig')
    summary=[]
    for (code,split),g in frame.groupby(['error_code','split']):
        a=g[g.status=='accepted']; rej=g[g.status=='rejected'];pos=g[g.label==1]
        row=dict(error_code=code,split=split,total=len(g),positive=int(g.label.sum()),accepted=len(a),
            accepted_positive=int(a.label.sum()),failed=int((g.status=='extraction_failed').sum()),rejected=len(rej),
            rejected_but_one_side_visible=int((rej.either_side_quality>=.45).sum()),
            rejected_fixed_side_visible=int((rej[['left_quality','right_quality']].max(axis=1)>=.45).sum()),
            accepted_anchor_below_45=int((a.anchor_quality<.45).sum()),
            accepted_error_window_below_45=int(((a.label==1)&(a.error_quality<.45)).sum()),
            short_error_under_quarter=int((pos.error_fraction<.25).sum()),
            zero_error_frames_32=int((pos.error_frames_32==0).sum()),
            annotation_out_of_range=int(g.annotation_out_of_range.sum()),
            accepted_long_gap_over_half=int((a.longest_joint_gap>.5).sum()))
        summary.append(row)
    pd.DataFrame(summary).to_csv(OUT/'summary.csv',index=False,encoding='utf-8-sig')
    print(pd.DataFrame(summary).to_string(index=False))

if __name__=='__main__':main()
