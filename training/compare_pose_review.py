"""Paired clip bootstrap for the independently reviewed task joints only."""
import json
from pathlib import Path
import numpy as np,pandas as pd
from .reference_pose import OUT

def paired_gain(base,candidate):
 if base.empty:raise ValueError('No paired clips')
 if list(base.index)!=list(candidate.index):raise ValueError('Unmatched clip order')
 if not np.array_equal(base['size'],candidate['size']):raise ValueError('Unmatched point denominators')
 rng=np.random.default_rng(42);index=rng.integers(0,len(base),(5000,len(base)))
 delta=(candidate['sum'].to_numpy()[index].sum(axis=1)-base['sum'].to_numpy()[index].sum(axis=1))/base['size'].to_numpy()[index].sum(axis=1)
 return float((candidate['sum'].sum()-base['sum'].sum())/base['size'].sum()),np.quantile(delta,[.025,.975]).tolist()

def compare():
 df=pd.read_csv(OUT/'point_errors_blind_subset.csv')
 if set(df.reference_type)!={'blind'}:raise ValueError('Independent blind results required')
 # Shoulder/hip anchors are reported separately, not used to inflate task PCK.
 df=df[((df.code=='KIE')&df.joint.isin([23,24,25,26,27,28]))|((df.code=='Elbow')&df.joint.isin([11,12,13,14,15,16]))]
 if set(df.code)!={'KIE','Elbow'}:raise ValueError('Both tasks need visible reference joints')
 if df.duplicated(['code','model','frame','joint']).any():raise ValueError('Duplicate point rows')
 rows=[]
 for code,g in df.groupby('code'):
  base=g[g.model=='1_full'];baseline=base.groupby('sample_id').hit.agg(['sum','size']).sort_index()
  base_keys=set(zip(base.frame,base.joint));base_wrong=base.drop_duplicates('frame').identity.eq('different').sum()
  for name,p in g.groupby('model'):
   if set(zip(p.frame,p.joint))!=base_keys:raise ValueError('Unmatched reference points')
   candidate=p.groupby('sample_id').hit.agg(['sum','size']).sort_index()
   gain,ci=paired_gain(baseline,candidate);wrong=int(p.drop_duplicates('frame').identity.eq('different').sum())
   rows.append(dict(code=code,model=name,pck=float(p.hit.mean()),gain=gain,ci_low=ci[0],ci_high=ci[1],wrong_person_frames=wrong,clips=len(candidate),candidate_passed=bool(name!='1_full' and gain>=.05 and ci[0]>0 and wrong<=base_wrong)))
 result=pd.DataFrame(rows);result.to_csv(OUT/'blind_pose_comparison.csv',index=False,encoding='utf-8-sig')
 (OUT/'blind_pose_decision.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
 print(result.to_string(index=False))

if __name__=='__main__':compare()
