"""Compare paired frozen scores under camera direction and independent gap ablations."""
from pathlib import Path
from collections import Counter
from confirm9 import routed,Confirm,record,LEAN
from build import align,valid,audited,split
from phone_delta import ROOT
from train import write_csv
from diagnose_81 import read
import sys,json,numpy as np

def main(data,floor,solo,clock,out):
    labels=audited(data/'labels.csv')
    angles={(r['clip'],float(r['s'])):(r['old'],r['new']) for r in read(clock)}
    counts=Counter()
    for (name,t),(old,new) in angles.items():
        if old=='diagonal' or (old=='front' and new=='diagonal'):counts[split(name),name.split('_')[-1]]+=1
    print('Guarded diagonal',counts)
    write_csv(out/'view_guard.csv',[dict(split=g,view=v,locked_samples=sum(1 for k,t in angles if split(k)==g and k.endswith('_'+v)),
                                              diagonal=counts[g,v]) for g in ('val','test') for v in ('side','diagonal','front')])
    rows=[];full=[];expansion=[]
    for mode,folder in [('strict',floor),('solo',solo)]:
        for k,rr in sorted(labels.items()):
            if split(k)=='train':continue
            stream=json.loads((folder/(k+'.json')).read_bytes())['frames']
            c=Confirm();events=[];updates=[];base={};depth=[]
            for f in stream:
                pair=angles.get((k,round(f['t'],6)))
                if pair and pair[0]!=f['view'] and f['events']:raise AssertionError((k,f['t'],pair,f['view']))
                x,ev=routed(record(f),f['events'],pair[1] if pair else 'unknown')
                for orig,e in zip(f['events'],ev,strict=True):
                    if LEAN in orig['results']:
                        base[e['emitted_s']]=orig['r81_research'][LEAN]['would_display']
                        events.append(e)
                    elif mode=='strict' and 'shallow_depth' in orig['results']:
                        r=orig['r81_research']['shallow_depth']
                        if r['hit'] and r['confidence']!='低' and not r['would_display'] and x['view']=='diagonal':
                            depth.append(e)
                updates+=c.step(x,ev)
            updates+=c.finish()
            hits={r['original']:r for r in updates}
            matches,used=align(events,rr)
            lookup={i:rr[j] for j,i in matches.items() if valid(rr[j])}
            for i,e in enumerate(events):
                if i in used and i not in lookup:continue
                t=e['emitted_s'];v=hits.get(t,{});ref=lookup.get(i)
                angle=e['r81_research'][LEAN]['would_display'];new=bool(angle or v.get('reason')=='confirmed')
                full.append(dict(mode=mode,split=split(k),clip=k,rep=int(ref['rep_idx']) if ref else -1,
                         bottom=e['bottom_s'],emit=t,y=int(ref[LEAN]) if ref else None,source=ref['tag_source'] if ref else 'extra',
                         baseline=int(base[t]),angle=int(angle),combined=int(new),reason=v.get('reason'),
                         delay=v.get('additional_delay_s')))
            for e in depth:
                r=[q for q in rr if valid(q) and float(q['descent_start_s'])-.006<=e['bottom_s']<=float(q['ascent_end_s'])+.006]
                expansion.append(dict(clip=k,bottom_s=e['bottom_s'],label=r[0]['shallow_depth'] if len(r)==1 else None,source=r[0]['tag_source'] if len(r)==1 else 'unknown'))
        for g in ('val','test'):
            for view in ('diagonal','side'):
                aa=[r for r in full if r['mode']==mode and r['split']==g and r['clip'].endswith('_'+view)]
                truth=[q for name,rr in labels.items() if split(name)==g and name.endswith('_'+view) for q in rr if valid(q)]
                for scope in ('all','user'):
                    validset=[q for q in truth if scope=='all' or q['tag_source']=='user']
                    pos=sum(q[LEAN]=='1' for q in validset)
                    for arm in ('baseline','angle','combined'):
                        hh=[r for r in aa if r[arm] and (scope=='all' or r['source']!='dataset')]
                        tp=sum(r['y']==1 for r in hh);fp=sum(r['y']==0 for r in hh)
                        r=dict(mode=mode,split=g,view=view,scope=scope,arm=arm,n=len(validset),positive=pos,tp=tp,fp=fp,
                            unverified=sum(r['source']=='dataset' for r in hh),extra=len(hh)-tp-fp,fn=pos-tp,
                            recall=tp/pos if pos else None,f1=2*tp/(pos+len(hh)) if pos else None)
                        rows.append(r)
                        if view=='diagonal' and scope=='all':print(mode,g,arm,tp,fp,len(hh)-tp-fp)
    write_csv(out/'combined_metrics.csv',rows)
    write_csv(out/'combined_events.csv',full)
    write_csv(out/'depth_counterfactual.csv',expansion)
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
