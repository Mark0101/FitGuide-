"""Matched-cohort pose LSTM and frozen RGB feature experiments; validation only."""
import argparse,copy,hashlib,json,random
from pathlib import Path
import cv2,joblib,numpy as np,pandas as pd,torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .improve_pose import sequence
from .pose_features import cache_name
from .improve_baseline import best_threshold
from .train_baseline import metrics,choose_threshold
OUT=Path('reports/next_stage');MODELS=Path('models/next_stage');FEATURES=Path('data/processed/rgb_resnet18')


def cohort(code):
 m=pd.read_csv('data/processed/fitness_aqa_manifest.csv');m=m[(m.error_code==code)&m.split.isin(['train','valid'])].sort_values('sample_id')
 ids=None
 for stage in 'ABCD':
  p=pd.read_csv(f'reports/rf_v2/{code}_{stage}_42_predictions.csv');ids=set(p.sample_id) if ids is None else ids&set(p.sample_id)
 rows=[];seq=[]
 for r in m.itertuples():
  if r.split=='valid' and r.sample_id not in ids:continue
  with np.load(Path('data/processed/pose_v3')/cache_name(r.sample_id)) as z:raw={k:z[k] for k in ['positions','pixels','visibility','times']}
  with np.errstate(divide='ignore',invalid='ignore'):x,good=sequence(raw,code,True)
  if good.mean()<.45 or good.sum()<4:continue
  index=np.linspace(0,len(x)-1,32).round().astype(int);seq.append(x[index].astype('float32'));rows.append(r._asdict())
 df=pd.DataFrame(rows);df.drop(columns=['Index'],errors='ignore',inplace=True)
 assert set(df.split)=={'train','valid'}
 assert not set(df[df.split=='train'].group_id)&set(df[df.split=='valid'].group_id)
 return df,np.stack(seq)


def letterbox(frame):
 h,w=frame.shape[:2];scale=224/max(h,w);nw,nh=max(1,round(w*scale)),max(1,round(h*scale))
 image=cv2.resize(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB),(nw,nh),interpolation=cv2.INTER_AREA)
 canvas=np.full((224,224,3),[124,116,104],dtype='uint8');x=(224-nw)//2;y=(224-nh)//2;canvas[y:y+nh,x:x+nw]=image
 t=torch.from_numpy(canvas.copy()).permute(2,0,1).float()/255
 return (t-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]


def rgb_extract(df):
 from torchvision.models import resnet18
 FEATURES.mkdir(exist_ok=True)
 path=Path('models/pretrained/resnet18-f37072fd.pth');digest=hashlib.sha256(path.read_bytes()).hexdigest()
 if not digest.startswith('f37072fd'):raise ValueError('ResNet weight checksum mismatch')
 model=resnet18(weights=None);model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));model.fc=torch.nn.Identity();model.eval()
 for p in model.parameters():p.requires_grad_(False)
 for i,r in enumerate(df.itertuples()):
  source=Path('data/raw/fitness_aqa/labeled')/r.source_path;dest=FEATURES/cache_name(r.sample_id)
  signature=json.dumps(dict(version=1,sha256=digest,preprocess='full_frame_letterbox224_imagenet_meanstd',size=source.stat().st_size,mtime=source.stat().st_mtime_ns,frames=32),sort_keys=True)
  if dest.exists():
   with np.load(dest) as z:
    if str(z['signature'])==signature:continue
  cap=cv2.VideoCapture(str(source));n=int(cap.get(7));fps=cap.get(5);wanted=np.linspace(0,n-1,32).round().astype(int);frames={}
  try:
   for k in range(n):
    ok,f=cap.read()
    if not ok:break
    if k in wanted:frames[k]=letterbox(f)
  finally:cap.release()
  if any(k not in frames for k in wanted):raise ValueError('Video decode failed: '+r.sample_id)
  with torch.inference_mode():features=model(torch.stack([frames[k] for k in wanted])).numpy()
  np.savez_compressed(dest,frames=features,summary=np.concatenate([features.mean(axis=0),features.max(axis=0)]),indices=wanted,times=wanted/fps,signature=signature)
  if i%50==0:print('RGB extraction',i+1,len(df),flush=True)


class PoseLSTM(torch.nn.Module):
 def __init__(self,features):
  super().__init__();self.lstm=torch.nn.LSTM(features,64,batch_first=True);self.head=torch.nn.Sequential(torch.nn.Dropout(.2),torch.nn.Linear(64,1))
 def forward(self,x):return self.head(self.lstm(x)[1][0][-1]).squeeze(-1)


def normalize(train,values):
 import warnings
 with warnings.catch_warnings():
  warnings.simplefilter('ignore',RuntimeWarning);mean=np.nanmean(train,axis=(0,1));std=np.nanstd(train,axis=(0,1))
 mean=np.nan_to_num(mean);std=np.where(np.isfinite(std)&(std>1e-6),std,1)
 def transform(x):
  mask=np.isfinite(x);return np.concatenate([np.where(mask,(x-mean)/std,0),mask.astype('float32')],axis=2).astype('float32')
 return transform(values),mean,std


def train_lstm(x,df,code,seed):
 torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
 tr=(df.split=='train').to_numpy();va=~tr;y=df.label.to_numpy()
 normalized,mean,std=normalize(x[tr],x);tx=torch.from_numpy(normalized[tr]);vx=torch.from_numpy(normalized[va]);ty=torch.tensor(y[tr],dtype=torch.float32);vy=torch.tensor(y[va],dtype=torch.float32)
 model=PoseLSTM(normalized.shape[2]);optimizer=torch.optim.Adam(model.parameters(),lr=.001)
 loss_fn=torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float((ty==0).sum()/(ty==1).sum())))
 best=float('inf');state=None;stale=0;history=[]
 for epoch in range(50):
  model.train();order=torch.randperm(len(tx))
  for indices in order.split(32):
   optimizer.zero_grad();loss=loss_fn(model(tx[indices]),ty[indices]);assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
  model.eval()
  with torch.inference_mode():vl=float(loss_fn(model(vx),vy))
  history.append(dict(epoch=epoch+1,validation_loss=vl))
  if vl<best-1e-6:best=vl;state=copy.deepcopy(model.state_dict());stale=0
  else:stale+=1
  if stale>=8:break
 model.load_state_dict(state);model.eval()
 with torch.inference_mode():p=torch.sigmoid(model(vx)).numpy()
 path=MODELS/f'{code}_lstm_{seed}.pt';torch.save(state,path);reload=PoseLSTM(normalized.shape[2]);reload.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));reload.eval()
 with torch.inference_mode():np.testing.assert_allclose(torch.sigmoid(reload(vx)).numpy(),p,rtol=1e-6,atol=1e-6)
 np.savez_compressed(MODELS/f'{code}_lstm_{seed}_normalizer.npz',mean=mean,std=std)
 (OUT/f'{code}_lstm_{seed}_history.json').write_text(json.dumps(history),encoding='utf-8')
 return p,dict(input_features=normalized.shape[2],hidden_size=64,dropout=.2,epochs=len(history),weight_file=str(path),normalizer=f'{code}_lstm_{seed}_normalizer.npz')


def run(method):
 torch.set_num_threads(4);OUT.mkdir(exist_ok=True);MODELS.mkdir(exist_ok=True);results=[];counts=[]
 for code in ['KIE','Elbow']:
  df,seq=cohort(code);tr=(df.split=='train').to_numpy();va=~tr;y=df.label.to_numpy();df.to_csv(OUT/f'{code}_cohort.csv',index=False,encoding='utf-8-sig')
  counts.append(dict(error_code=code,train=int(tr.sum()),valid=int(va.sum()),positive_train=int(y[tr].sum()),positive_valid=int(y[va].sum())))
  if method=='rgb':
   rgb_extract(df)
   features=[]
   for sid in df.sample_id:
    with np.load(FEATURES/cache_name(sid)) as z:features.append(z['summary'])
   x=np.array(features);best=None
   for strength in [.01,.1,1,10]:
    model=make_pipeline(StandardScaler(),LogisticRegression(C=strength,class_weight='balanced',solver='liblinear',max_iter=2000,random_state=42));model.fit(x[tr],y[tr]);p=model.predict_proba(x[va])[:,1]
    threshold=best_threshold(y[va],p);rank=metrics(y[va],p,threshold)['f1']
    if best is None or rank>best[0]:best=(rank,strength)
  for seed in [42,43,44]:
   if method=='lstm':p,meta=train_lstm(seq,df,code,seed)
   else:
    model=make_pipeline(StandardScaler(),LogisticRegression(C=best[1],class_weight='balanced',solver='liblinear',max_iter=2000,random_state=seed));model.fit(x[tr],y[tr]);p=model.predict_proba(x[va])[:,1]
    path=MODELS/f'{code}_rgb_{seed}.joblib';joblib.dump(model,path);np.testing.assert_allclose(joblib.load(path).predict_proba(x[va])[:,1],p);meta=dict(C=best[1],backbone='resnet18 imagenet1k_v1 frozen',pool='mean+max',frames=32,preprocess='full_frame_letterbox224_imagenet_meanstd',weight_file=str(path))
   cut=best_threshold(y[va],p);cautious=choose_threshold(y[va],p)
   meta.update(code=code,method=method,seed=seed,research_threshold=cut,cautious_threshold=cautious,training_split='train',selection_split='valid',test_used=False)
   (MODELS/f'{code}_{method}_{seed}.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
   pd.DataFrame(dict(sample_id=df.loc[va,'sample_id'],label=y[va],probability=p)).to_csv(OUT/f'{code}_{method}_{seed}_predictions.csv',index=False,encoding='utf-8-sig')
   for policy,t in [('fixed',.5),('max_f1',cut),('cautious',cautious)]:results.append(dict(code=code,method=method,seed=seed,policy=policy,threshold=t,**metrics(y[va],p,t)))
   print(code,method,seed,'F1',metrics(y[va],p,cut)['f1'],flush=True)
  pd.DataFrame(results).to_csv(OUT/f'{method}_metrics.csv',index=False,encoding='utf-8-sig')
 pd.DataFrame(counts).to_csv(OUT/f'{method}_cohort_counts.csv',index=False,encoding='utf-8-sig')

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--method',choices=['lstm','rgb'],required=True);a=p.parse_args();run(a.method)
