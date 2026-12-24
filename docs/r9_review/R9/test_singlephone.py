"""Single-camera shadow evaluation on recorded RTMPose streams.
No future pose or reference timestamp is used to generate a prediction.
"""
from pathlib import Path
import sys,collections,json,csv
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
from shadow_live import Window,np
from singlephone import load_models,evaluate_event,TASKS
from build import audited,align,valid,split
from train import summary,write_csv,save

def rescore(path,models):
    events=collections.defaultdict(list);out=[];win=Window()
    with np.load(path,allow_pickle=False) as z:
        for e in json.loads(str(z['events'])):
            if 'shallow_depth' in e.get('results',{}):events[round(e['emitted_s'],6)].append(e)
        strong=z['strong'] if 'strong' in z else z['ok']
        for t,ok,direct,token,pose,state in zip(z['t'],z['ok'],strong,z['ids'],z['pose'],z['state'],strict=True):
            win.push(t,pose if ok else None,token,direct,state)
            for e in events.pop(round(t,6),[]):out.append(dict(e,multi_view=evaluate_event(win,e,t,models)))
    assert not events;return out

def main(data,out):
    models=load_models(out);labels=audited(data/'labels.csv');details=[];reports=[]
    for mode in ('safe12','carry12'):
        table=json.loads((data/(mode+'_table.json')).read_bytes());known={(r['clip'],r['rep'],r['task']):r for r in table if r['rep']>=0}
        for k,rows in sorted(labels.items()):
            if split(k)=='train':continue
            events=rescore(data/mode/(k+'.npz'),models);matched,used=align(events,rows)
            for i,r in enumerate(rows):
                if not valid(r):continue
                ep=events[matched[i]] if i in matched else None
                for task in ('shallow_depth','forward_lean'):
                    base=known[k,int(r['rep_idx']),task];p=ep['multi_view']['tasks'][task] if ep else dict(score=None,hit=False,status='no_event')
                    details.append(dict(profile=mode,split=base['split'],clip=k,view=base['view'],task=task,rep=base['rep'],source=base['source'],label=base['label'],old=base['old'],old_score=base.get('old_score'),old_bottom=base.get('bottom'),old_emitted=base.get('emitted'),new=p['hit'],new_score=p['score'],new_bottom=ep['bottom_s'] if ep else None,new_emitted=ep['emitted_s'] if ep else None,status=p['status']))
            # Count unmatched candidate alerts separately; old unmatched alerts are copied from the frozen table.
            for i,e in enumerate(events):
                if i in used:continue
                for task in ('shallow_depth','forward_lean'):
                    p=e['multi_view']['tasks'][task];details.append(dict(profile=mode,split=split(k),clip=k,view=k.split('_')[-1],task=task,rep=-1,source='extra',label=None,old=False,old_score=None,old_bottom=None,old_emitted=None,new=p['hit'],new_score=p['score'],new_bottom=e['bottom_s'],new_emitted=e['emitted_s'],status=p['status']))
        for r in table:
            if r['split']=='train' or r['source']!='extra':continue
            details.append(dict(profile=mode,split=r['split'],clip=r['clip'],view=r['view'],task=r['task'],rep=-1,source='extra',label=None,old=r['old'],old_score=r.get('old_score'),old_bottom=r.get('bottom'),old_emitted=r.get('emitted'),new=False,new_score=None,new_bottom=None,new_emitted=None,status='r7_extra'))
    for mode in ('safe12','carry12'):
        for group in ('val','test'):
            for view in ('side','diagonal'):
                for task in ('shallow_depth','forward_lean'):
                    sub=[r for r in details if (r['profile'],r['split'],r['view'],r['task'])==(mode,group,view,task)]
                    for arm in ('old','new'):
                        block=[]
                        for q in sub:
                            r=dict(q,old=q[arm],old_score=q[arm+'_score']);b=q[arm+'_bottom'];e=q[arm+'_emitted']
                            if b is not None:r.update(bottom=b,emitted=e)
                            block.append(r)
                        for scope in ('all','user'):
                            x=summary(block,'r7',{},scope);reports.append(dict(profile=mode,split=group,view=view,task=task,arm=arm,scope=scope,**x))
                            if scope=='all':print(mode,group,view,task,arm,round(x['strict_f1'],3),'tp',x['tp'],'fp',x['fp'],'scored',x['scored'],flush=True)
    write_csv(out/'singlephone_real_metrics.csv',reports);write_csv(out/'singlephone_real_predictions.csv',details)
    # Frontal-labelled negatives remain a separate negative-control replay; no
    # positive knee-valgus examples are labelled in Fitness-7 frontal source.
    return reports
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
