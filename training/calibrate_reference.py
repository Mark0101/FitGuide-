"""Preserve submitted reviews and prepare separate repair, blind, and case pages."""
import argparse,copy,hashlib,json,shutil
from pathlib import Path
import pandas as pd

OUT=Path('reports/reference_calibration')
REF=Path('reports/next_stage/reference')
CASES=['squat_36351_11_31','overhead_press_62830_1_156','squat_50816_3_18']

def blind_selection(items,clips):
 frames=pd.DataFrame(items).merge(clips[['sample_id','label']],on='sample_id',validate='many_to_one')
 selected=frames.drop_duplicates('sample_id').sort_values('sample_id').groupby(['code','split','label'],group_keys=False).sample(n=2,random_state=20261123)
 return frames[frames.sample_id.isin(selected.sample_id)].groupby('sample_id',group_keys=False).sample(n=1,random_state=20261123).sort_values(['code','split','sample_id']).id.tolist()

def page(items,kind,initial=None,index=0):
 data=copy.deepcopy(items)
 for i in data:
  i['draft']={};i['image']='../next_stage/reference/'+i['image']
 template=Path('training/reference_editor.html').read_text(encoding='utf-8')
 template=template.replace('24 段视频 · 72 帧关键点复核',{'repair':'补齐复核（保留已提交进度）','blind':'16 帧无初标复核','cases':'3 帧疑难核查'}[kind])
 start=template.index('<p class="tip">');end=template.index('</p>',start)+4
 tip='可见：轮廓足以可靠定位关节投影，穿衣不自动算遮挡；被身体或器材挡住选被遮挡；位置或左右分不清选无法确定。左右按真实运动者自身判断，注意镜子。本页不提供模型初标。'
 template=template[:start]+'<p class="tip">'+tip+'</p>'+template[end:]
 template=template.replace('<button onclick="draft()">加载旧模型初标（需复核）</button>','')
 old="let annotations=JSON.parse(localStorage.getItem(storage)||'{}'),index=0"
 assert old in template
 template=template.replace(old,"let annotations=JSON.parse(localStorage.getItem(storage)||"+json.dumps(json.dumps(initial or {},ensure_ascii=False))+"),index="+str(index))
 template=template.replace("storage='fitguide_pose_reference_v1'","storage='fitguide_calibration_"+kind+"_v1'")
 template=template.replace("a.download='reference_annotations.json'","a.download='"+kind+"_annotations.json'")
 template=template.replace('{version:1,annotations}',"{version:1,reference_type:'"+('blind' if kind=='blind' else 'assisted')+"',annotations}")
 if kind=='blind':
  # Importing old assisted coordinates would defeat a blank independent pass.
  template=template.replace("d.version!==1||!d.annotations", "d.version!==1||d.reference_type!=='blind'||!d.annotations")
 return template.replace('__DATA__',json.dumps(data,ensure_ascii=False))

def prepare(annotations,identity):
 OUT.mkdir(parents=True,exist_ok=True)
 hashes={}
 for kind,path in [('submitted_annotations',annotations),('submitted_identity',identity)]:
  path=Path(path);digest=hashlib.sha256(path.read_bytes()).hexdigest();dest=OUT/(kind+'_'+digest[:12]+'.json')
  if not dest.exists():shutil.copyfile(path,dest)
  hashes[kind]={'path':str(dest),'sha256':digest,'original_path':str(path)}
 items=json.loads((REF/'manifest.json').read_text(encoding='utf-8'))['items']
 records=json.loads(Path(annotations).read_text(encoding='utf-8-sig'))['annotations']
 selected=blind_selection(items,pd.read_csv(REF/'clips.csv'))
 missing=[i for i,v in enumerate(items) if records.get(v['id'],{}).get('reviewed') is not True]
 for kind,subset,initial,index in [('repair',items,records,missing[0] if missing else 0),('blind',[i for i in items if i['id'] in selected],None,0),('cases',[i for i in items if i['id'] in CASES],None,0)]:
  (OUT/(kind+'.html')).write_text(page(subset,kind,initial,index),encoding='utf-8')
 (OUT/'blind_frames.json').write_text(json.dumps(selected,indent=2),encoding='utf-8')
 (OUT/'case_frames.json').write_text(json.dumps(CASES,indent=2),encoding='utf-8')
 (OUT/'sources.json').write_text(json.dumps(hashes,indent=2,ensure_ascii=False),encoding='utf-8')
 print(json.dumps({'missing':[items[n]['id'] for n in missing],'blind_frames':len(selected),'case_frames':len(CASES)},ensure_ascii=False))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--annotations',required=True);p.add_argument('--identity',required=True);a=p.parse_args();prepare(a.annotations,a.identity)
