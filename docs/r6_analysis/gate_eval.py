"""No-training ablation: rescue-credibility gates on top of R6 group branch.
Uses cached proposals only; replays base / group / gated variants on all four splits."""
import sys, json, csv, time
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
LAB = Path(r'C:/Users/L/WorkBuddy/2026-12-20-16-00-00/FitGuide-Squat-R6-Lab')
sys.path.insert(0, str(LAB)); sys.path.insert(0, str(LAB/'lock')); sys.path.insert(0, str(LAB/'focus'))
from evaluate import read, replay
from group import Grouped
from recover_cache import cases, cache_file
from detector import BODY
from validate import summary, TASKS
from session import np, center

CALIB = Path(r'C:/Users/L/WorkBuddy/2026-11-27-22-20-46/_gitpush/_data_calib')
SRC = Path(r'C:/Users/L/Documents/Codex/2026-12-16/new-chat/work/r5_pose')
EXTRA = Path(r'C:/Users/L/Documents/Codex/2026-12-16/new-chat/work/r6_group')

def geom(p):
    s=(p[5,:2]+p[6,:2])/2; h=(p[11,:2]+p[12,:2])/2
    k=(p[13,:2]+p[14,:2])/2; a=(p[15,:2]+p[16,:2])/2
    tors=max(float(np.linalg.norm(s-h)),1.)
    lean=float(np.degrees(np.arctan2(abs(s[0]-h[0]), max(1e-6,h[1]-s[1])))) if h[1]>s[1] else 180.
    thigh=max(float(np.linalg.norm(k-h)),1.); shin=max(float(np.linalg.norm(a-k)),1.)
    shw=max(float(np.linalg.norm(p[5,:2]-p[6,:2])),1.); hpw=max(float(np.linalg.norm(p[11,:2]-p[12,:2])),1.)
    return dict(lean=lean, tors=tors, shw_ratio=shw/tors, hpw_ratio=hpw/tors, leg_ratio=thigh/shin)

class Gated(Grouped):
    def __init__(self, view, method):
        self.gate_name = method if method not in ('base','group','weak','local','crop','cascade') else None
        super().__init__(view, 'base' if method=='base' else 'group')
    def gate_ok(self, candidate):
        box,color,p,score = candidate
        tr = self.selector
        g = geom(p)
        sim = float(tr.similarity(color)) if np.isfinite(color).all() else 0.
        poseq = float(np.median(p[BODY,2])); hipmin = float(min(p[11,2],p[12,2]))
        g0 = geom(self.last_pose) if getattr(self,'last_pose',None) is not None else None
        A = poseq>=0.50 and hipmin>=0.30 and sim>=0.75
        if g0 is not None:
            d_lean=abs(g['lean']-g0['lean']); d_shw=abs(g['shw_ratio']-g0['shw_ratio']); d_hpw=abs(g['hpw_ratio']-g0['hpw_ratio']); d_tor=abs(g['tors']/g0['tors']-1.)
            B = d_lean<=25. and d_shw<=0.20 and d_hpw<=0.15 and d_tor<=0.25
            # C: only shoulder-hip continuity (lean / torso length), no bone width ratio
            B2 = d_lean<=20. and d_tor<=0.20
        else:
            B=True; B2=True
        if self.gate_name=='gateA': return A
        if self.gate_name=='gateB': return B
        if self.gate_name=='gateB2': return B2
        if self.gate_name=='gateC': return A and B
        if self.gate_name=='gateD': return posok if False else (A and B2)
        return True
    def safe(self, candidate):
        ok = super().safe(candidate)
        if not ok: return False
        return self.gate_ok(candidate)

METHODS = ('base','group','gateA','gateB','gateB2','gateC')

by = defaultdict(list)
for r in csv.DictReader(open(CALIB/'labels_raw.csv', encoding='utf-8-sig')): by[r['clip_id']].append(r)

def run():
    report={}
    for kind in ('single','mix'):
        for split in ('val','test'):
            rows=[]
            t0=time.time()
            for key,other,side in cases(CALIB, split, kind):
                src=cache_file(SRC, kind, key); extra=cache_file(EXTRA, kind, key)
                rows.append(replay(src, extra, by[key], kind=='mix', METHODS, Gated))
            block={}
            for m in METHODS:
                counts=Counter(); stats=Counter()
                for r in rows:
                    counts.update(r[m][0]); stats.update(r[m][1])
                rec=dict(counts=dict(counts), stats=dict(stats))
                for k in TASKS:
                    rec[k]=summary([r[m][2][k] for r in rows])
                block[m]=rec
            report[f'{kind}_{split}']=block
            print(f'--- {kind} {split} ({time.time()-t0:.1f}s) ---')
            for m in METHODS:
                b=block[m]
                fl=b['forward_lean']; sd=b['shallow_depth']
                print(f"{m:7} FL tp={fl['tp']:2} fp={fl['fp']:2} extra={fl['extra']:2} fn={fl['fn']:2} F1={fl['strict_f1']:.3f} low_alerts={fl['low_alerts']:2} | SD tp={sd['tp']:2} fp={sd['fp']:2} extra={sd['extra']:2} fn={sd['fn']:2} F1={sd['strict_f1']:.3f}")
    Path('gate_eval.json').write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')

if __name__=='__main__': run()
