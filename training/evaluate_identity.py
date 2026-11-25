"""Human-reviewed model identity counts, separate from geometric point accuracy."""
import argparse,json
from pathlib import Path
import pandas as pd

def evaluate(path):
 root=Path('reports/next_stage');manifest=json.loads((root/'reference/manifest.json').read_text())['items'];data=json.loads(Path(path).read_text(encoding='utf-8-sig'))
 if data.get('version')!=1:raise ValueError('Identity review version mismatch')
 rows=[]
 for folder in sorted(Path('data/processed/pose_v4_probe').glob('*_*')):
  states=[data.get('identity',{}).get(v['id'],{}).get(folder.name) for v in manifest]
  if any(s not in ['same','different','undetected','uncertain'] for s in states):raise ValueError('Identity review incomplete for '+folder.name)
  counts={s:states.count(s) for s in ['same','different','undetected','uncertain']}
  n=counts['same']+counts['different']
  rows.append(dict(model=folder.name,reviewed=len(states),**counts,wrong_person_among_identified=counts['different']/n if n else None))
 pd.DataFrame(rows).to_csv(root/'identity_accuracy.csv',index=False,encoding='utf-8-sig')

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('path');a=p.parse_args();evaluate(a.path)
