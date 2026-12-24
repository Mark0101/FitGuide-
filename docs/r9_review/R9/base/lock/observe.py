"""Shared target observations. Only in-memory clothing histograms, no face features."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from extract_rtm import load,cv2,np
BODY=[5,6,11,12,13,14,15,16]

def clothes(bgr,box):
    h,w=bgr.shape[:2]
    x,y,r,b=box
    result=[]
    for y0,y1 in [(.19,.51),(.52,.81)]:
        l,u=np.rint([x+.25*(r-x),x+.75*(r-x)]).astype(int).clip(0,w)
        a,d=np.rint([y+y0*(b-y),y+y1*(b-y)]).astype(int).clip(0,h)
        if d-a<3 or u-l<3:
            result.append(np.zeros(128,'f'));continue
        pix=cv2.resize(bgr[a:d,l:u],(20,24),interpolation=cv2.INTER_AREA)
        pix=cv2.cvtColor(pix,cv2.COLOR_BGR2Lab)
        hist=cv2.calcHist([pix],[0,1,2],None,[8,4,4],[0,256,80,176,80,176]).ravel()
        result.append(np.sqrt(hist/max(float(hist.sum()),1)))
    return np.concatenate(result).astype('f')
def observe(net,frame):
    boxes=net.detect_persons(frame)
    boxes=boxes[(boxes[:,3]-boxes[:,1])>.22*frame.shape[0]]
    colors=np.asarray([clothes(frame,b) for b in boxes],dtype='f').reshape(-1,256)
    return boxes,colors
def pose_ok(p):
    return bool(np.isfinite(p).all() and np.median(p[BODY,2])>=.25)
