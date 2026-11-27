"""Task-specific research suggestions; unknown and unvalidated never mean correct."""
import math,json,argparse
from pathlib import Path
import joblib,numpy as np
from .improve_pose import sequence,summary
from .train_quality_candidates import elbow_features

SUGGESTIONS={
 'KIE':'模型提示膝部可能向内偏移。请从能看清双腿的角度，复核膝部相对脚部的运动方向。',
 'KFE':'模型提示膝部前移标签。膝部前移本身不等同于动作错误，需要结合动作目标和数据集判据复核。',
 'SS':'模型提示下蹲深度可能与数据集参考不一致。请核对所采用的动作目标和拍摄角度。',
 'Lumbar':'模型提示下背部姿态标签。骨架不能直接衡量腰椎曲率，此项仅作人工复核线索。',
 'TorsoAngle':'模型提示躯干角度可能偏离数据集参考。请对照侧面动作过程复核。',
 'Elbow':'模型提示肘与手腕的相对排列可能偏移。请复核可见手臂的肘腕关系，不能据此判断不可见侧。',
 'Knees':'模型提示推举时可能出现屈膝借力。请结合实际动作变式和训练目标复核。'}

def feedback(artifact,probability,source_type,input_usable):
 code=artifact['error_code']
 if code not in SUGGESTIONS:raise ValueError('Unknown task')
 if not math.isfinite(probability) or not 0<=probability<=1:raise ValueError('Invalid model output')
 result=dict(error_code=code,status='research_only',suggestion=None,overall_action_correct=None,independently_validated=False)
 if not input_usable:result.update(status='insufficient_input',reason='输入未满足本任务的基本要求。')
 elif source_type not in artifact['input_types']:result.update(status='unsupported_input_type',reason='不能把图片任务的模型直接用于整段视频评价。')
 elif not artifact['advice_enabled']:result['reason']='该任务未通过本轮稳定提示条件，保留研究结果，不作纠错结论。'
 elif probability>=artifact['cautious_threshold']:result.update(status='research_suspected_error',suggestion=SUGGESTIONS[code],reason='研究候选提示，仍需独立视频验证；不是医疗或安全判定。')
 else:result.update(status='no_supported_error_detected',reason='此项未触发模型阈值，不代表整套动作正确。')
 return result

def predict(task,cache,source_type,input_usable):
 catalog=json.loads(Path('models/quality_models/catalog.json').read_text());item=next(r for r in catalog if r['error_code']==task);artifact=joblib.load(item['path'])
 if source_type not in artifact['input_types'] or not input_usable:return feedback(artifact,0.,source_type,input_usable)
 with np.load(cache) as z:raw={k:z[k] for k in z.files}
 recipe=artifact['feature_recipe']
 if recipe=='pose_v2_summary':x=raw['summary']
 else:
  xy=raw['pixels'];v=raw['visibility'].copy();w=raw['width'];h=raw['height'];v[(xy[:,:,0]<=.01*w)|(xy[:,:,0]>=.99*w)|(xy[:,:,1]<=.01*h)|(xy[:,:,1]>=.99*h)]=0;raw['visibility']=v
  with np.errstate(invalid='ignore',divide='ignore'):
   x=summary(sequence(raw,'KIE',True)[0]) if recipe=='kie_v3_C' else elbow_features(raw)[0]
 x=np.asarray(x,dtype='float32').reshape(1,-1);x[~np.isfinite(x)]=np.nan
 if x.shape[1]!=artifact['input_features']:raise ValueError('Feature recipe mismatch')
 p=float(artifact['model'].predict_proba(x)[0,1]);result=feedback(artifact,p,source_type,input_usable);result['raw_model_probability']=p;result['feature_recipe']=recipe
 return result

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--task',choices=list(SUGGESTIONS),required=True);p.add_argument('--cache',required=True);p.add_argument('--input-type',choices=['image','video'],required=True);p.add_argument('--input-usable',action='store_true');a=p.parse_args();print(json.dumps(predict(a.task,a.cache,a.input_type,a.input_usable),ensure_ascii=False,indent=2))
