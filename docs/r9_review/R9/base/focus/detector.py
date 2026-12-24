"""Separate detector scores after one ONNX pass. The station is set at manual selection."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'lock'))
from observe import load,cv2,np,ROOT,clothes,pose_ok,BODY
from rtmpose import letterbox,MEAN,STD
from verified import VerifiedStation
from target import center

def detect(net,bgr):
    canvas,scale,left,top=letterbox(bgr)
    rgb=cv2.cvtColor(canvas,cv2.COLOR_BGR2RGB)
    blob=((rgb.astype('f')-MEAN)/STD).transpose(2,0,1)[None]
    data,labels=net.det.run(None,{'input':blob})
    det=data[0]
    keep=(labels[0]==0)&(det[:,4]>.10)&np.isfinite(det).all(1)
    det=det[keep].copy()
    det[:,:4]=(det[:,:4]-np.array([left,top,left,top],dtype='f'))/scale
    return det

def split(det,h):
    strong=det[:,4]>.40
    big=(det[:,3]-det[:,1])>.22*h
    return det[strong&big,:4],det[~strong]

def zone(tr,boxes):
    return (np.abs(center(boxes[:,:4])[:,0]-tr.position[0])<.30*tr.height)&(np.abs(boxes[:,3]-tr.initial_bottom)<.23*tr.height)

def nearby(tr,boxes):
    return np.any(np.abs(center(boxes[:,:4])[:,0]-tr.position[0])<.38*tr.height)

def crop_det(net,frame,tr):
    x,y=tr.position
    h=max(.50*frame.shape[0],tr.height)
    l,u=np.maximum(0,np.floor([x-.54*h,y-1.15*h]).astype(int))
    r,b=np.minimum(frame.shape[1::-1],np.ceil([x+.54*h,y+.19*h]).astype(int))
    if r-l<32 or b-u<32:return np.empty((0,5),'f')
    det=detect(net,frame[u:b,l:r])
    det[:,:4]+=np.array([l,u,l,u],dtype='f')
    return det[det[:,4]>.40]

def options(tr,det,h):
    return det[zone(tr,det)&((det[:,3]-det[:,1])>.14*h)]

def proposal(net,img,det):
    """None is empty. False represents ambiguity. A tuple represents exactly one candidate."""
    if not len(det):return None
    if len(det)!=1:return False
    box=det[0,:4]
    pose=net.estimate(img,[box])[0][0]
    return box,clothes(img,box),pose,float(det[0,4])
