"""PG prototype: frozen J1 temporal features plus confidence-masked pose attention.

This adapts HP-MCoRe's temporal relation idea, not its task or spatial localization.
"""
from __future__ import annotations

import math
import torch
from torch import nn

try:
    from .rtmw_pose_pilot import BODY_EDGES
except ImportError:
    from rtmw_pose_pilot import BODY_EDGES


def temporal_features(tokens):
    if tokens.ndim!=3 or tuple(tokens.shape[1:])!=(16*24*24,768):
        raise ValueError('Expected J1 final tokens B x (16*24*24) x 768')
    if not torch.isfinite(tokens).all():raise ValueError('Nonfinite visual tokens')
    return tokens.float().reshape(len(tokens),16,24*24,768).mean(2)


class SkeletonEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        adjacency=torch.eye(23)
        for a,b in BODY_EDGES:adjacency[a,b]=adjacency[b,a]=1
        self.register_buffer('adjacency',adjacency)
        self.input=nn.Linear(5,64);self.joint=nn.Parameter(torch.randn(23,64)*.02)
        self.graph=nn.ModuleList([nn.Linear(64,64),nn.Linear(64,128)])
        self.temporal=nn.Conv1d(128,128,3,padding=1)

    def forward(self,points,scores,mask):
        if points.ndim!=4 or tuple(points.shape[1:])!=(32,23,2) or scores.shape!=points.shape[:-1] or mask.shape!=scores.shape:
            raise ValueError('Expected aligned pose B x 32 x 23 with xy, scores and mask')
        valid=mask.bool()&torch.isfinite(points).all(-1)&torch.isfinite(scores)&(scores>=.3)
        p=torch.where(valid[...,None],points.float(),0.)
        # RTMW SimCC maxima can exceed one; this monotone weight is not a probability.
        response=torch.where(valid,scores.float().clamp_min(0),0.)
        weights=response/(1+response)
        # Coordinates are letterboxed xy / 384; retain camera geometry and remove translation.
        hips=valid[:,:,[11,12]];hip_count=hips.sum(2,keepdim=True)
        center=(p[:,:,[11,12]]*hips[...,None]).sum(2)/hip_count.clamp_min(1)
        center=torch.where((hip_count>0),center,(p*valid[...,None]).sum(2)/valid.sum(2,keepdim=True).clamp_min(1))
        relative=(p-center[:,:,None])*valid[...,None]
        velocity=torch.zeros_like(p)
        velocity[:,1:]=(relative[:,1:]-relative[:,:-1])*(valid[:,1:]&valid[:,:-1])[...,None]
        features=torch.cat([relative,velocity,weights[...,None]],-1)
        x=(self.input(features)+self.joint)*weights[...,None]
        neighbor=self.adjacency[None,None]*weights[:,:,None,:]
        neighbor=neighbor/neighbor.sum(-1,keepdim=True).clamp_min(1e-6)
        for layer in self.graph:
            x=torch.nn.functional.gelu(layer(neighbor@x))*valid[...,None]
        pooled=(x*weights[...,None]).sum(2)/weights.sum(2,keepdim=True).clamp_min(1e-6)
        legs=valid[:,:,[11,13,15]].all(2)|valid[:,:,[12,14,16]].all(2)
        quality=legs.float()*weights[:,:,[11,12,13,14,15,16]].sum(2)/valid[:,:,[11,12,13,14,15,16]].sum(2).clamp_min(1)
        sequence=torch.nn.functional.gelu(self.temporal(pooled.transpose(1,2)).transpose(1,2))*quality[...,None]
        pair_weight=quality.reshape(len(p),16,2)
        sequence=sequence.reshape(len(p),16,2,128).sum(2)/pair_weight.sum(2,keepdim=True).clamp_min(1e-6)
        return sequence,pair_weight.mean(2)


class PoseGuidedFusion(nn.Module):
    """Outputs a residual logit; missing or rejected pose preserves the RGB path."""
    def __init__(self):
        super().__init__();self.skeleton=SkeletonEncoder();self.heads=2;self.dim=256
        self.visual=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,self.dim))
        self.qkv=nn.Linear(self.dim,3*self.dim)
        self.pose_qk=nn.Linear(128,2*self.dim)
        self.pose_weight=nn.Parameter(torch.tensor(.001))
        self.residual=nn.Sequential(nn.LayerNorm(self.dim+128),nn.Linear(self.dim+128,1))
        nn.init.zeros_(self.residual[-1].weight);nn.init.zeros_(self.residual[-1].bias)

    def forward(self,visual,points,scores,mask,base_logits):
        if visual.ndim!=3 or tuple(visual.shape[1:])!=(16,768) or base_logits.shape!=(len(visual),):
            raise ValueError('Expected visual B x 16 x 768 and one RGB logit per video')
        if not torch.isfinite(visual).all() or not torch.isfinite(base_logits).all():raise ValueError('Nonfinite RGB features/logits')
        p,quality=self.skeleton(points,scores,mask)
        v=self.visual(visual.float());batch=len(v);channels=self.dim//self.heads
        q,k,value=self.qkv(v).reshape(batch,16,3,self.heads,channels).permute(2,0,3,1,4)
        pq,pk=self.pose_qk(p).reshape(batch,16,2,self.heads,channels).permute(2,0,3,1,4)
        visual_relation=q@k.transpose(-2,-1)/math.sqrt(channels)
        pose_relation=pq@pk.transpose(-2,-1)/math.sqrt(channels)
        reliability=quality[:,None,:,None]*quality[:,None,None,:]
        attention=(visual_relation+self.pose_weight.clamp(0,1)*reliability*pose_relation).softmax(-1)
        fused=(attention@value).transpose(1,2).reshape(batch,16,self.dim)
        den=quality.sum(1,keepdim=True).clamp_min(1e-6)
        joined=torch.cat([(fused*quality[...,None]).sum(1)/den,(p*quality[...,None]).sum(1)/den],-1)
        delta=self.residual(joined).flatten()*quality.mean(1)
        return base_logits.float()+delta

    def predict_scores(self,visual,points,scores,mask,base_logits,base_scores):
        logits=self(visual,points,scores,mask,base_logits)
        _,quality=self.skeleton(points,scores,mask)
        # Keep saved BF16 RGB sigmoid rounding on the fallback path.
        return torch.where(quality.sum(1)>0,logits.sigmoid(),base_scores)
