"""Optional translation normalization for an explicitly isolated subject.

Every frame must show the same person, with no other candidate. K=1 is a
format check only: lowering the detector's limit does not guarantee identity.
Keep unmodified pixel coordinates for overlays and calibrated reconstruction.
"""
import numpy as np
from .target import MIN_SCORE


def center_single(data):
    """Return a new dict without mutating xy. Do not use with calibrated poses."""
    xy = np.asarray(data['xy'])
    if (xy.ndim != 5 or xy.shape[1:] != (1,1,17,3) or not len(xy)
            or xy.dtype.kind not in 'uif' or not np.isfinite(xy).all()):
        raise ValueError('单人平移归一化只支持非空、有限的单路 xy[T,1,1,17,3]')
    if 'P' in data:
        raise ValueError('标定与绝对定位必须保留原始像素坐标')
    if bool(data.get('single_centered',False)):
        return dict(data)
    xy = xy.astype(float,copy=True)
    p = xy[:,0,0]
    hips = p[:,11:13]
    good = hips[:,:,2]>=MIN_SCORE
    available = good.any(1)
    if available.any():
        centers = (hips[:,:,:2]*good[:,:,None]).sum(1)/np.maximum(1,good.sum(1)[:,None])
        origin = np.median(centers[available],axis=0)
        offsets = np.where(available[:,None],origin-centers,0.)
        p[:,:,:2] += offsets[:,None]*(p[:,:,2:]>0.)
    return {**data,'xy':xy,'single_centered':np.asarray(True)}
