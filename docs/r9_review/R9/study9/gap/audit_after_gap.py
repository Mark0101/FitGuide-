"""Offline R8.1 safe12 audit only. No thresholds are fitted and no new alerts are issued.
Usage: python audit_after_gap.py PATH_TO_R81_SOURCE PATH_TO_DATA OUTPUT_JSON
Requires labels.csv and the original 87 safe12/ files from R8.1.
"""
from pathlib import Path
from collections import Counter
import argparse, hashlib, json, sys
import numpy as np

def inspect(data, source):
    sys.path.insert(0, str(source))
    from build import audited, valid, align, split
    if hashlib.sha256((data/'labels.csv').read_bytes()).hexdigest() != 'c41ae11c03c20a37b6dd4029a85d60093a932ca01d93c61e039952c2f379af47':
        raise ValueError('Unexpected label version')
    labels=audited(data/'labels.csv')
    inv=json.loads((source/'results/inventory.json').read_bytes())['safe12']
    totals=Counter(clips=len(labels)); rows=[]
    for clip, rr in sorted(labels.items()):
        with np.load(data/'safe12'/(clip+'.npz'),allow_pickle=False) as z:
            assert str(z['sha'])==inv[clip]['sha256']
            t, ok, ids, state=(z[k] for k in ('t','ok','ids','state'))
            raw=json.loads(str(z['events']))
        assert np.array_equal(ok,state=='locked')
        assert np.all(np.diff(t)>0)
        totals['samples']+=len(t)
        # The primary feedback path sets a timer on the first direct observation
        # following absence. A changed selector generation also resets it.
        recoveries=[]; last=None
        for i in np.flatnonzero(ok):
            if last is not None and (i>last+1 or ids[i]!=ids[last]):
                recoveries.append((last,i))
            last=i
        events=[e for e in raw if 'forward_lean' in e.get('results',{})]
        matched,_=align(events,rr)
        known={i:rr[j] for j,i in matched.items() if valid(rr[j])}
        for i,e in enumerate(events):
            em=e['emitted_s']; b=e['bottom_s']
            totals['lean_events']+=1
            active=[(p,q) for p,q in recoveries if t[q]<=em<=t[q]+.60]
            tagged=bool(e.get('after_gap'))
            if bool(active)!=tagged:totals['timer_mismatches']+=1
            if not tagged:continue
            assert active
            totals['tagged']+=1
            prev,cur=active[-1]; missing=state[prev+1:cur]
            same=ids[cur]==ids[prev]
            reset=bool(not same or np.any(missing!='missing') or t[cur]-t[prev]>.28)
            safe_window=all(ids[q]==ids[p] and np.all(state[p+1:q]=='missing') and t[q]-t[p]<=.28 for p,q in active)
            r=known.get(i)
            lean=e['results']['forward_lean']
            inherent=bool(e['interrupted'] or e['quality']<.46 or abs(lean['score']-lean['threshold'])<.10)
            row=dict(person=clip[:11],split=split(clip),view=clip.split('_')[-1],
                tag_source=r['tag_source'] if r else None,label=int(r['forward_lean']) if r else None,
                hit=bool(lean['hit']),same_generation=bool(same),reset=reset,
                missing_only=bool(np.all(missing=='missing')),n_missing=len(missing),
                duration_s=t[cur]-t[prev],gap_age_s=em-t[cur],inherent=inherent,
                interrupted=bool(e['interrupted']),safe_window=safe_window,multiple=len(active)>1,
                recovery_vs_estimated='before' if t[cur]<b-1.e-6 else 'after' if t[cur]>b+1.e-6 else 'at',
                bottom_in_previous_segment=bool(b<=t[prev]+1.e-6),
                emitted_on_recovery=bool(abs(t[cur]-em)<1.e-6))
            if r:
                lo=float(r['bottom_start_s']); hi=float(r['bottom_end_s'])
                row['recovery_vs_labeled']='before' if t[cur]<lo-.006 else 'after' if t[cur]>hi+.006 else 'within'
                row['missing_in_labeled_bottom']=bool(np.any((t[prev+1:cur]>=lo-.006)&(t[prev+1:cur]<=hi+.006)))
                row['any_missing_in_labeled_bottom']=bool(np.any((~ok)&(t>=lo-.006)&(t<=hi+.006)))
            rows.append(row)
    assert not totals['timer_mismatches'];totals['timer_mismatches']=0
    return dict(totals), rows

def summarize(sub):
    out={'n':len(sub),'people':len({x['person'] for x in sub})}
    if not sub:return out
    for k in ('same_generation','reset','missing_only','safe_window','multiple','interrupted','inherent',
              'bottom_in_previous_segment','emitted_on_recovery','missing_in_labeled_bottom','any_missing_in_labeled_bottom'):
        out[k]=int(sum(r.get(k,False) for r in sub))
    for k in ('recovery_vs_estimated','recovery_vs_labeled','n_missing','tag_source'):
        out[k]=dict(Counter(str(r[k]) for r in sub if k in r))
    for k in ('duration_s','gap_age_s'):
        out[k+'_min_median_max']=np.round(np.percentile([r[k] for r in sub],[0,50,100]),4).tolist()
    return out

def main(source,data,out):
    totals,rows=inspect(data,source)
    res={'all':totals,'all_tagged_lean_events':summarize(rows),'diagonal_hits':{}}
    for g in ('train','val','test'):
        for y in (0,1):
            subset=[r for r in rows if r['split']==g and r['view']=='diagonal' and r['hit'] and r['label']==y]
            res['diagonal_hits'][g+'_label_'+str(y)]={
                'all':summarize(subset),
                'same_generation':summarize([r for r in subset if r['same_generation']]),
                'changed_generation':summarize([r for r in subset if not r['same_generation']]),
                'short_gaps_no_inherent_low':summarize([r for r in subset if r['safe_window'] and not r['inherent']])}
    out.write_text(json.dumps(res,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    print(totals)
    for k,v in res['diagonal_hits'].items():print(k,[a['n'] for a in v.values()])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('source','data','out'):p.add_argument(arg,type=Path)
    a=p.parse_args()
    main(a.source,a.data,a.out)
