"""Negative control for unified knee-valgus research head on real front footage."""
import sys,json,csv,collections
from collections import deque
from pathlib import Path
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
from singlephone import load_models,features,predict,np
from shadow_live import weights
from front import FrontTurn
from build import align,split
from train import save,write_csv

def main(data,out):
    models=load_models(out);prior=weights(out)['knee_valgus'];folder=data/'frontal/events';labels=collections.defaultdict(list)
    with (data/'labels.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if r['view']=='front':labels[r['clip_id']].append(r)
    rows=[];extra=0
    for path in sorted(folder.glob('*.npz')):
        tr=FrontTurn(prior);history=deque(maxlen=50);last=None;ident=None;events=[]
        with np.load(path,allow_pickle=False) as z:
            for t,p,token,ok in zip(z['t'],z['pose'],z['token'],z['ok']):
                if not ok or ident!=token or last is None or not 0<t-last<=.28:history.clear()
                if ok:history.append((t,p));last=t;ident=token
                for e in tr.push(t,p if ok else None,token):
                    b=e['bottom_s'];samples=[(s,p) for s,p in history if b-2.5<=s<=min(t,b+.19)]
                    if samples:
                        ts,ps=zip(*samples);ts=np.array(ts);f,st=features(np.stack(ps),abs(ts-b)<=.19,ts<b-.22)
                    else:f,st={},dict(reason='empty_window')
                    e['singlephone']=predict(models,f,st)['tasks']['knee_valgus'];events.append(e)
        truth=labels[path.stem];matched,used=align(events,truth);extra+=sum(e['singlephone']['hit'] for i,e in enumerate(events) if i not in used)
        for i,r in enumerate(truth):
            if r['tag_source']!='user' or r['unclear']!='0' or r['knee_valgus'] not in ('0','1'):continue
            result=events[matched[i]]['singlephone'] if i in matched else dict(score=None,hit=False,status='no_event')
            rows.append(dict(clip=path.stem,split=split(path.stem),rep=r['rep_idx'],label=int(r['knee_valgus']),score=result['score'],hit=result['hit'],status=result['status']))
    stats=dict(clips=len(list(folder.glob('*.npz'))),n=len(rows),positive=sum(r['label'] for r in rows),scored=sum(r['score'] is not None for r in rows),fp=sum(r['hit'] and not r['label'] for r in rows),unmatched_alerts=extra);print(stats);save(out/'singlephone_front_negative.json',stats);write_csv(out/'singlephone_front_negative.csv',rows)
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
