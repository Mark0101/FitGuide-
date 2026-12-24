"""Replay delayed review messages. References are joined only after each stream is closed."""
from pathlib import Path
import sys,json,csv
from confirm9 import Confirm,record,LEAN,np
from evidence9 import ROOT
from build import align,split,audited,valid
from train import write_csv,save
from phone_delta import digest
from diagnose_81 import read

def stream(dataset):
    c=Confirm();events=[];results=[]
    for f in dataset['frames']:
        result=c.step(record(f),f['events'])
        events.extend(e for e in f['events'] if LEAN in e['results'])
        results.extend(result)
    results.extend(c.finish())
    jobs={v['original']:v for v in results}
    assert len(jobs)==len(results)
    return events,jobs

def evaluate(data,folder,mode):
    labels=audited(data/'labels.csv')
    assert digest(data/'labels.csv')=='c41ae11c03c20a37b6dd4029a85d60093a932ca01d93c61e039952c2f379af47'
    inv=json.loads((ROOT/'results/inventory.json').read_bytes())['safe12']
    archive={(r['clip'],int(r['rep'])):r for r in read(ROOT/'continuation/predictions.csv')
              if r['task']==LEAN and int(r['rep'])>=0}
    rows=[];stats=dict(mode=mode,videos=0,samples=0,extra_pose=0,baseline_changes=0)
    methods=['r81','open','margin','matched','rescored','confirmed','global','raw']
    for name,rr in sorted(labels.items()):
        g=split(name)
        if g=='train':continue
        dat=json.loads((folder/(name+'.json')).read_bytes())
        assert dat['sha']==inv[name]['sha256'] and dat.get('solo_review',False)==(mode=='solo')
        stats['videos']+=1;stats['samples']+=len(dat['frames']);stats['extra_pose']+=dat['extra']
        events,jobs=stream(dat)
        matches,used=align(events,rr)
        def put(r,e):
            t=e['emitted_s'] if e else None
            v=jobs.get(t,{})
            ref=e['r81_research'][LEAN] if e else {}
            base=bool(ref.get('would_display'))
            row=dict(mode=mode,clip=name,split=g,view=name.split('_')[-1],rep=int(r['rep_idx']) if r else -1,
                     source=r['tag_source'] if r else 'extra',y=int(r[LEAN]) if r else None,
                     bottom_s=e['bottom_s'] if e else None,emitted_s=t,score=ref.get('score'),
                     reason=v.get('reason'),new_delay_s=v.get('additional_delay_s'),
                     second_score=v.get('second_score'),weak_frames=v.get('weak_frames'))
            for m in methods:row[m]=int(base or m in v.get('arms',[]))
            row['raw']=int(bool(ref.get('hit')))
            if r:
                old=archive[name,row['rep']]
                assert int(old['label'])==row['y']
                stats['baseline_changes']+=int(bool(int(old['r81_hit']) and old['allowed']=='True')!=base)
            rows.append(row)
        for j,r in enumerate(rr):
            if valid(r):put(r,events[matches[j]] if j in matches else None)
        for j,e in enumerate(events):
            if j not in used:put(None,e)
    assert sum(r['rep']>=0 for r in rows)==433 and stats['videos']==33 and not stats['baseline_changes']
    report=[]
    for g in ('val','test'):
        for view in ('diagonal','side'):
            for scope in ('all','user'):
                rr=[r for r in rows if r['split']==g and r['view']==view and (scope=='all' or r['source']!='dataset')]
                for m in methods:
                    hits=[r for r in rr if r[m]]
                    pos=sum(r['y']==1 for r in rr);tp=sum(r['y']==1 for r in hits)
                    fp=sum(r['y']==0 for r in hits);extra=sum(r['y'] is None for r in hits)
                    added=[r for r in hits if not r['r81']]
                    delays=[r['new_delay_s'] for r in added if r['new_delay_s'] is not None] if m in ('confirmed','global') else []
                    a=dict(mode=mode,split=g,view=view,scope=scope,arm=m,n=sum(r['y'] is not None for r in rr),
                           positives=pos,tp=tp,fp=fp,extra=extra,fn=pos-tp,
                           recall=tp/pos if pos else None,precision=tp/len(hits) if hits else None,
                           f1=2*tp/(len(hits)+pos) if pos else None,added_people=len(set(r['clip'][:11] for r in added if r['y']==1)),
                           delay_p50_ms=round(1000*np.median(delays),1) if delays else None)
                    report.append(a)
                    if view=='diagonal' and scope=='all':print(mode,g,m,tp,fp,extra,a['added_people'],a['delay_p50_ms'])
    return stats,rows,report

def main(data,strict,solo,out):
    out.mkdir(exist_ok=True,parents=True)
    results=[evaluate(data,f,m) for f,m in ((strict,'strict'),(solo,'solo'))]
    save(out/'capture_summary.json',[x[0] for x in results])
    write_csv(out/'metrics.csv',results[0][2]+results[1][2])
    full=results[0][1]+results[1][1];write_csv(out/'predictions.csv',full)
    write_csv(out/'decisions.csv',[r for r in full if r['reason']])
    assert all(r['r81']<=r['confirmed']<=r['raw'] for r in full)
    assert all(r['confirmed']==r['r81'] for r in full if r['view']=='side')
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
