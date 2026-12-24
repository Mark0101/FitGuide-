from pathlib import Path
import json,sys,hashlib,collections
sys.path.insert(0,str(Path(__file__).resolve().parent))
from shadow_live import evaluate,weights,Window,TASKS,np
from train import summary,save,write_csv

def rescore(path,models):
    events=collections.defaultdict(list);out={};win=Window()
    with np.load(path,allow_pickle=False) as z:
        for e in json.loads(str(z['events'])):
            if e.get('results'):events[round(e['emitted_s'],6)].append(e)
        if 'strong' not in z:assert path.parent.name=='safe12' # high-confidence detector only in safe mode
        strong=z['strong'] if 'strong' in z else z['ok']
        for t,ok,direct,token,pose,state in zip(z['t'],z['ok'],strong,z['ids'],z['pose'],z['state'],strict=True):
            win.push(t,pose if ok else None,token,direct,state)
            for e in events.pop(round(t,6),[]):
                for task,r in evaluate(win,e,t,models).items():
                    key=(task,e['bottom_s'],e['emitted_s']);assert key not in out;out[key]=r
    assert not events
    return out

def main(data,out):
    models=weights(out);detail=[];report=[]
    for p in ('safe12','carry12'):
        table=json.loads((data/(p+'_table.json')).read_bytes());grouped=collections.defaultdict(list)
        for row in table:
            if row['split']!='train':grouped[row['clip']].append(row)
        for k,rows in grouped.items():
            events=rescore(data/p/(k+'.npz'),models)
            for r in rows:
                if 'bottom' in r:r.update(events.pop((r['task'],r['bottom'],r['emitted'])))
                else:r.update(status='no_event',public_score=None,public_hit=False,hybrid_score=None,hybrid_hit=False)
                detail.append({**{key:r.get(key) for key in ('clip','rep','split','source','view','task','label','bottom','emitted','status','old_score','old','public_score','public_hit','hybrid_score','hybrid_hit')},'profile':p})
        for s in ('val','test'):
            for task in TASKS:
                for arm in ('r7','public','hybrid'):
                    sub=[r for r in table if r['task']==task and r['split']==s]
                    if arm!='r7':sub=[dict(r,old=r[arm+'_hit'],old_score=r[arm+'_score']) for r in sub]
                    for scope in ('all','user'):
                        stat=summary(sub,'r7',{},scope);report.append(dict(split=s,task=task,profile=p,arm=arm,scope=scope,**stat))
                        if scope=='all':print(p,s,task,arm,stat['tp'],stat['fp'],stat['extra'],stat['fn'],stat['scored'],round(stat['strict_f1'],3))
    write_csv(out/'transfer_metrics.csv',report);write_csv(out/'transfer_predictions.csv',detail)
    save(out/'deployment.json',dict(scope='research_only',production_enabled=False,selected='R7 safe12',public_weights_sha256=hashlib.sha256((out/'public_weights.json').read_bytes()).hexdigest(),
         frontal_camera_validation=False,manual_adjudication=False,needs=['target-domain generalization','blind labels','front-view video validation','device speed test']))
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
