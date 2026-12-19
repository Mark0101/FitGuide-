import sys; sys.path.insert(0,'.')
from lib import *
from cf import synth_windows_for_clip

TASK='shallow_squat'
X,f,y,c=load(TASK,'train'); Xv,fv,yv,cv=load(TASK,'val'); Xt,ft,yt,ct=load(TASK,'test')
neg=sorted({cc for cc in c if y[c==cc].max()==0 and '_front' not in cc})
sx=[]; sf=[]
for cc in neg:
    for w,ff,_,_ in synth_windows_for_clip(cc,0.68):
        sx.append(w); sf.append(ff)
sx=np.stack(sx).astype(np.float32); sf=np.asarray(sf,np.float32)
sf=np.where(np.isfinite(sf),sf,0.5).astype(np.float32)
XX=np.concatenate([X,sx]); ff=np.concatenate([f,sf]); yy=np.concatenate([y,np.ones(len(sx),np.float32)])
out,_=run(TASK,to_tensor(XX,ff),torch.from_numpy(yy),to_tensor(Xv,fv),torch.from_numpy(yv),to_tensor(Xt,ft),yt,ct,clip_v=cv,seeds=(44,55,66),threads=6,tag='cfS3_det_alpha0.68_seeds44_66')
out['n_synth']=int(len(sx)); out['n_clips']=len(neg); out['variant']='S3_det_alpha0.68_all38_extra_seeds'
save('cfS3x_shallow_squat',out)
print('CF_S3X DONE')
