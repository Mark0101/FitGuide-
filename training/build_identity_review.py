"""Build identity-review overlays from existing reference predictions."""
from pathlib import Path
import json,argparse
import numpy as np
from PIL import Image,ImageDraw
from .pose_features import cache_name

def build(identity_path=None):
 root=Path('reports/next_stage/reference');items=json.loads((root/'manifest.json').read_text())['items'];folders=sorted(Path('data/processed/pose_v4_probe').glob('*_*'))
 for item in items:
  for folder in folders:
   with np.load(folder/cache_name(item['sample_id'])) as z:
    k=int(np.flatnonzero(z['frame_indices']==item['frame_index'])[0]);xy=z['pixels'][k];vis=z['visibility'][k]
   im=Image.open(root/item['image']).convert('RGB');d=ImageDraw.Draw(im);rad=max(3,round(im.width/150))
   for j in item['joints']:
    if not np.isfinite(xy[j]).all():continue
    x,y=map(float,xy[j]);d.ellipse((x-rad,y-rad,x+rad,y+rad),fill='#00ee77' if vis[j]>=.5 else '#ff4444');d.text((x+rad,y),str(j),fill='yellow')
   im.save(root/(folder.name+'_'+item['id']+'.jpg'),quality=88)
 initial={}
 if identity_path:
  data=json.loads(Path(identity_path).read_text(encoding='utf-8-sig'))
  if data.get('version')!=1:raise ValueError('Identity version mismatch')
  for i in items:
   for name,state in data.get('identity',{}).get(i['id'],{}).items():
    if name not in [p.name for p in folders] or state not in ['same','different','undetected','uncertain']:raise ValueError('Invalid identity record')
   initial[i['id']]=data.get('identity',{}).get(i['id'],{})
 template=Path('training/identity_editor.html').read_text(encoding='utf-8')
 (root/'identity_review.html').write_text(template.replace('__ITEMS__',json.dumps(items,ensure_ascii=False)).replace('__MODELS__',json.dumps([p.name for p in folders])).replace('__IDENTITY__',json.dumps(initial)),encoding='utf-8')

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--identity');a=p.parse_args();build(a.identity)
