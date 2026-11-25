"""Version 3 observations and bounded missing-data processing for the KIE/Elbow audit."""
import argparse,json,os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import cv2,numpy as np,pandas as pd
from .pose_features import cache_name,read_frames,_resize,JOINTS,ANGLE_CHAINS,_angle

VERSION=3
POSE=None

def extract(job):
    global POSE
    sid,source,folder,roi=job
    path=Path(source);dest=Path(folder)/cache_name(sid)
    signature=json.dumps(dict(version=VERSION,size=path.stat().st_size,mtime=path.stat().st_mtime_ns,roi=roi,max_frames=96),sort_keys=True)
    try:
        if dest.exists():
            with np.load(dest) as z:
                if str(z['signature'])==signature:return dict(sample_id=sid,status='cached')
        import mediapipe as mp
        if POSE is None:POSE=mp.solutions.pose.Pose(model_complexity=1,min_detection_confidence=.5,min_tracking_confidence=.5)
        POSE.reset()
        cap=cv2.VideoCapture(str(path));n=int(cap.get(7));fps=cap.get(5);cap.release()
        if n<2 or fps<=0:raise ValueError('Invalid video metadata')
        positions=[];pixels=[];visibility=[]
        indices=np.linspace(0,n-1,min(96,n)).round().astype(int)
        for frame in read_frames(path,'video',96):
            h,w=frame.shape[:2]
            x0,y0,x1,y1=(0,0,w,h) if roi is None else (int(roi[0]*w),int(roi[1]*h),int(roi[2]*w),int(roi[3]*h))
            if not (0<=x0<x1<=w and 0<=y0<y1<=h):raise ValueError('ROI outside image')
            result=POSE.process(cv2.cvtColor(_resize(frame[y0:y1,x0:x1]),cv2.COLOR_BGR2RGB))
            if result.pose_landmarks and result.pose_world_landmarks:
                world=np.array([(p.x,p.y,p.z) for p in result.pose_world_landmarks.landmark])
                xy=np.array([(x0+p.x*(x1-x0),y0+p.y*(y1-y0)) for p in result.pose_landmarks.landmark])
                vis=np.array([p.visibility for p in result.pose_landmarks.landmark])
                vis[(xy[:,0]<=.01*w)|(xy[:,0]>=.99*w)|(xy[:,1]<=.01*h)|(xy[:,1]>=.99*h)]=0
            else:world=np.full((33,3),np.nan);xy=np.full((33,2),np.nan);vis=np.zeros(33)
            positions.append(world);pixels.append(xy);visibility.append(vis)
        if len(positions)!=len(indices):raise ValueError('Decoded frame count mismatch')
        temporary=dest.with_suffix('.tmp.npz')
        np.savez_compressed(temporary,positions=np.array(positions,dtype='float32'),pixels=np.array(pixels,dtype='float32'),
            visibility=np.array(visibility,dtype='float32'),frame_indices=indices,times=indices/fps,
            width=w,height=h,fps=fps,duration=n/fps,roi=np.array(roi if roi else [0,0,1,1]),signature=signature)
        temporary.replace(dest)
        return dict(sample_id=sid,status='ok')
    except Exception as exc:return dict(sample_id=sid,status='failed',error=str(exc))


def bounded_fill(values,times,max_gap=.2):
    result=np.array(values,dtype=float,copy=True)
    flat=result.reshape(len(result),-1)
    for k in range(flat.shape[1]):
        v=flat[:,k];valid=np.flatnonzero(np.isfinite(v))
        for a,b in zip(valid[:-1],valid[1:]):
            if b>a+1 and times[b]-times[a]<=max_gap+1e-8:v[a:b+1]=np.interp(times[a:b+1],times[[a,b]],v[[a,b]])
    return result


def sequence(raw,code,task_features=False):
    t=raw['times'];v=raw['visibility'];p=np.array(raw['positions'],dtype=float,copy=True)
    observed=(v>=.5)&np.isfinite(p).all(axis=2)
    p[~observed]=np.nan
    # Anchor failure stays missing; there is no center=0 or scale=1 fallback.
    anchor=observed[:,[11,12,23,24]].all(axis=1)
    center=(p[:,23]+p[:,24])/2;trunk=(p[:,11]+p[:,12])/2-center
    scale=np.linalg.norm(trunk,axis=1);anchor &= np.isfinite(scale)&(scale>1e-6)
    center[~anchor]=np.nan;scale[~anchor]=np.nan
    norm=bounded_fill((p-center[:,None,:])/scale[:,None,None],t)
    selected=np.concatenate([norm[:,idx] for idx in JOINTS.values()],axis=1)
    values=[selected,v[:,list(JOINTS.values())]]
    for chain in ANGLE_CHAINS.values():values.append(_angle(norm,*chain)[:,None])
    vector=(norm[:,11]+norm[:,12]-norm[:,23]-norm[:,24])/2
    values.append(np.degrees(np.arctan2(np.linalg.norm(vector[:,[0,2]],axis=1),abs(vector[:,1])+1e-8))[:,None])
    base=np.concatenate(values,axis=1)
    velocity=np.full_like(base,np.nan)
    # Derivatives never bridge missing segments, and use physical seconds.
    delta=np.diff(base,axis=0)/np.diff(t)[:,None]
    velocity[1:]=delta;velocity[0]=delta[0]
    features=np.concatenate([base,velocity],axis=1)
    if task_features:
        xy=np.array(raw['pixels'],dtype=float,copy=True);xy[~observed]=np.nan
        width=np.linalg.norm(xy[:,23]-xy[:,24],axis=1);width[width<1e-6]=np.nan
        extra=[]
        if code=='KIE':
            knees=np.linalg.norm(xy[:,25]-xy[:,26],axis=1);ankles=np.linalg.norm(xy[:,27]-xy[:,28],axis=1);ankles[ankles<1e-6]=np.nan
            extra=[knees/width,knees/ankles]
            for hip,knee,ankle in [(23,25,27),(24,26,28)]:
                line=xy[:,ankle]-xy[:,hip];offset=xy[:,knee]-xy[:,hip]
                extra.append((line[:,0]*offset[:,1]-line[:,1]*offset[:,0])/(np.linalg.norm(line,axis=1)*width))
        else:
            torso=np.linalg.norm((xy[:,11]+xy[:,12]-xy[:,23]-xy[:,24])/2,axis=1);torso[torso<1e-6]=np.nan
            for elbow,wrist in [(13,15),(14,16)]:
                extra.extend([(xy[:,wrist,0]-xy[:,elbow,0])/torso,(xy[:,wrist,1]-xy[:,elbow,1])/torso])
            extra.extend([(xy[:,13,1]-xy[:,14,1])/torso,(xy[:,15,1]-xy[:,16,1])/torso])
        features=np.column_stack([features,*extra])
    required=[23,24,25,26,27,28] if code=='KIE' else [11,12,13,14,15,16]
    good=observed[:,required].all(axis=1)&anchor
    return features,good


def summary(features):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        return np.concatenate([np.nanmean(features,axis=0),np.nanstd(features,axis=0),np.nanmin(features,axis=0),
            np.nanmax(features,axis=0),np.nanquantile(features,.25,axis=0),np.nanquantile(features,.75,axis=0),
            np.mean(np.isfinite(features),axis=0)]).astype('float32')


def windows(duration):
    if duration<=1:return [(0.,duration)]
    starts=list(np.arange(0,duration-1+1e-8,.25));starts.append(duration-1)
    return [(float(a),float(a+1)) for a in sorted(set(starts))]


def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    out=Path('data/processed/pose_v3');out.mkdir(exist_ok=True)
    m=pd.read_csv('data/processed/fitness_aqa_manifest.csv');m=m[m.error_code.isin(['KIE','Elbow'])&m.split.isin(['train','valid'])]
    jobs=[(r.sample_id,str(Path('data/raw/fitness_aqa/labeled')/r.source_path),str(out),None) for r in m.itertuples()]
    os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
    results=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        with (out/'progress.jsonl').open('w',encoding='utf-8') as stream:
            for result in pool.map(extract,jobs):
                results.append(result);stream.write(json.dumps(result)+'\n');stream.flush()
                if len(results)%100==0:print(len(results),len(jobs),flush=True)
    (out/'extraction_report.json').write_text(json.dumps(results,indent=2),encoding='utf-8')

if __name__=='__main__':main()
