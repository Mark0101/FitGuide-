"""Count previously missed positive reps reachable by checking both tasks at each queued timestamp."""
from pathlib import Path
import sys,csv,json
from collections import Counter,defaultdict
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from evaluate import replay,arguments,match,summary,TASKS,cases,cache_file,fingerprint
from monitor import Grouped,positives,new_clips
import numpy as np

class Record(Grouped):
    def __init__(self,view,m):
        super().__init__(view,m)
        self.events=[]
        self.expired=None
    def observe(self,t,*args):
        events=super().observe(t,*args)
        self.events.extend(events)
        if self.state=='expired' and self.expired is None:self.expired=t
        return events

def review(path,extra,labels,mix):
    players={}
    def make(view,m):
        players[m]=Record(view,m)
        return players[m]
    r=replay(path,extra,labels,mix,('base','group'),make)
    for row in r.values():
        assert not row[0]['other'] and not row[0]['hidden_selected'],'Need explicit attribution for contaminated outputs'
    a,b=players['base'],players['group']
    cutoff=a.expired if a.expired is not None else float('inf')
    novel=new_clips(positives(a.events),positives([e for e in b.events if e['emitted_s']<=cutoff]))
    rows=[]
    for k,e in novel:
        t=e['bottom_s']
        if not any(abs(t-y['bottom_s'])<=.20 for y in rows):
            rows.append(dict(bottom_s=t,emitted_s=t,results={s:dict(hit=True,confidence='低') for s in TASKS}))
    with np.load(path,allow_pickle=False) as z:duration=float(z['duration'])
    labels=[r for r in labels if r['ascent_end_s'] and float(r['ascent_end_s'])<=duration+.006]
    counts=Counter(clips=1,extra_flags=len(novel),rows=len(rows),with_queue=int(bool(rows)))
    gained=[]
    for k in TASKS:
        old=r['base'][2][k]
        new=match(rows,labels,k)
        assert new['y']==old['y']
        gain=[bool(y and not was and seen) for y,was,seen in zip(old['y'],old['pred'],new['pred'])]
        gained.append(gain)
        counts[k+'_misses_reachable']+=sum(gain)
    counts['novel_reps']+=sum(any(g) for g in zip(*gained))
    return r,counts

if __name__=='__main__':
    a=arguments()
    by=defaultdict(list)
    with open(a.calib/'labels_raw.csv',encoding='utf-8-sig') as f:
        for label in csv.DictReader(f):by[label['clip_id']].append(label)
    frozen=json.loads((HERE/'group.json').read_text(encoding='utf8'))
    out={}
    for kind in ('mix','single'):
        out[kind]={}
        for split in ('val','test'):
            rows=[review(cache_file(a.cache,kind,k),cache_file(a.extra,kind,k),by[k],kind=='mix')
                  for k,_,_ in cases(a.calib,split,kind)]
            for m in ('base','group'):
                for k in TASKS:
                    assert summary([r[m][2][k] for r,c in rows])==frozen[kind][split][m][k]
            counter=Counter()
            for _,ct in rows:counter.update(ct)
            assert counter['novel_reps']<=counter['rows']
            out[kind][split]=dict(counter)
            print(kind,split,dict(counter),flush=True)
    out['sha256']={k:fingerprint(HERE/k) for k in ('queue_eval.py','monitor.py','group.py','session.py','evaluate.py','../lock/live.py')}
    a.output.write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf8')
