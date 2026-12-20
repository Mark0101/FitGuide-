import sys, csv
from pathlib import Path
import numpy as np
LAB = Path(r'C:/Users/L/WorkBuddy/2026-12-20-16-00-00/FitGuide-Squat-R6-Lab')
sys.path.insert(0, str(LAB)); sys.path.insert(0, str(LAB/'lock')); sys.path.insert(0, str(LAB/'focus'))
from evaluate import read
from recover_cache import cache_file
from squat_live import frame

SRC = Path(r'C:/Users/L/Documents/Codex/2026-12-16/new-chat/work/r5_pose')
CALIB = Path(r'C:/Users/L/WorkBuddy/2026-11-27-22-20-46/_gitpush/_data_calib')
rows = list(csv.DictReader(open(CALIB/'labels_raw.csv', encoding='utf-8-sig')))
for clip in ['subject_026_squat_good_diagonal','subject_026_squat_bad_diagonal']:
    a = read(cache_file(SRC,'single',clip))
    t,ptr,box,pose = a['t'],a['ptr'],a['box'],a['pose']
    rs = [r for r in rows if r['clip_id']==clip]
    print('===',clip,'quality',rs[0]['quality'],'labels FL',set(r['forward_lean'] for r in rs),'nreps',len(rs))
    per = []
    for r in rs:
        b0,b1 = float(r['bottom_start_s']), float(r['bottom_end_s'])
        vals=[]
        for i,ti in enumerate(t):
            if b0-0.13 <= ti <= b1+0.13:
                sl = slice(ptr[i], ptr[i+1])
                P = pose[sl]
                for j in range(len(P)):
                    f = frame(P[j])
                    if f is not None: vals.append(f)
        if not vals:
            print(' rep',r['rep_idx'],'no valid frames'); continue
        V = np.array(vals)
        per.append((int(r['rep_idx']), float(np.median(V[:,1])), float(np.percentile(V[:,1],90)), float(np.median(V[:,3])), float(np.median(V[:,0]))))
    if per:
        per=np.array(per)
        print(' reps with valid bottom:',len(per))
        print(' bottom-window: lean med per-rep =',np.round(per[:,1],1).tolist())
        print('   lean median across reps',np.round(np.median(per[:,1]),1),'p90-lean med',np.round(np.median(per[:,2]),1),'knee med',np.round(np.median(per[:,3]),1),'thigh med',np.round(np.median(per[:,4]),1))
