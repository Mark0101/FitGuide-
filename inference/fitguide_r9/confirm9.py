"""Causal secondary evidence. No delayed message is a live recommendation."""
from collections import deque
from evidence9 import Capture,np,GraceLean,LEAN,BODY
from view9 import View9,load9

def routed(frame,events,alt):
    # Restrict the comparison to lean. An unknown or side verdict blocks expansion.
    original=frame['view']
    view='diagonal' if original=='front' and alt=='diagonal' else original
    revised=[]
    for e in events:
        if LEAN not in e.get('r81_research',{}):
            revised.append(e);continue
        old=e['r81_research'][LEAN];raw=e['results'][LEAN]
        clean=not raw.get('suppressed') and not e.get('provisional_history')
        allow=bool(view=='diagonal' and frame['state']=='locked' and clean and old['hit'])
        update=dict(old,would_display=allow and old['confidence']!='低',review_only=allow and old['confidence']=='低')
        revised.append(dict(e,r81_research={**e['r81_research'],LEAN:update}))
    return dict(frame,view=view),revised

def record(f):
    return dict(f,pose=None if f['pose'] is None else np.asarray(f['pose'],dtype='f'),
                foot=None if f['foot'] is None else np.asarray(f['foot'],dtype='f'))

def link(a,b):
    if a['token']!=b['token'] or not 0<b['t']-a['t']<=.28:return False
    if a['kind']=='reject' or b['kind']=='reject':return False
    h=a['span']
    if not h or not np.isfinite(h):return False
    delta=np.linalg.norm(a['pose'][BODY,:2]-b['pose'][BODY,:2],axis=1)
    return bool(np.median(delta)<=.20*h and np.linalg.norm(a['foot']-b['foot'])<=.12*h)

class Confirm:
    def __init__(self):
        self.history=deque(maxlen=48)
        self.pending=None

    def check(self,e):
        t=e['emitted_s'];b=e['bottom_s']
        result=e['results'][LEAN];raw=e['r81_research'][LEAN]
        verdict=dict(original=float(t),bottom=float(b),score=result['score'],arms=['open'],
                     second_score=None,additional_delay_s=None,weak_frames=0)
        def no(reason):return dict(verdict,reason=reason)
        if not raw['review_only'] or not e.get('after_gap') or not raw['hit']:return no('not_candidate')
        if (e.get('interrupted') or e.get('provisional_history') or result.get('suppressed')
            or result['score']<result['threshold']+.10 or e['quality']<.46):return no('native_low')
        verdict['arms'].append('margin')
        rows=list(self.history);now=rows[-1]
        if now['kind']!='direct' or now['view']!='diagonal' or abs(t-now['t'])>1.e-6:return no('no_anchor')
        # Include the direct observation preceding every return in the 600ms guard.
        i=next(j for j,r in enumerate(rows) if r['t']>=min(b-.20,t-.60)-1.e-6)
        i=max(i-1,0)
        while i>0 and rows[i]['state']=='missing':i-=1
        window=rows[i:]
        if window[0]['t']>b-.12 or window[0]['kind']!='direct':return no('start')
        if any(r['token']!=now['token'] or r['state'] not in ('locked','missing') for r in window):return no('identity')
        miss=[r for r in window if r['state']=='missing']
        if not miss or any(r['kind']!='weak' for r in miss):return no('no_weak_match')
        verdict['weak_frames']=len(miss)
        if any(r['kind']=='reject' for r in window):return no('competitor_or_pose')
        direct=[r for r in window if r['kind']=='direct']
        if any(q['t']-p['t']>.28 for p,q in zip(direct,direct[1:])):return no('long_gap')
        if not any(abs(r['t']-b)<.07 for r in direct):return no('bottom')
        if not all(link(p,q) for p,q in zip(window,window[1:])):return no('motion')
        verdict['arms'].append('matched')
        verdict['pose_checks']=sorted({r['agreement'] for r in window if r.get('agreement')})
        # Re-score the contiguous, verified history including real weak-box poses.
        # No model state is shared with the original alert. Never interpolate joints.
        while i>0 and t-rows[i-1]['t']<=2.5 and link(rows[i-1],rows[i]):i-=1
        while i<len(rows) and rows[i]['kind']!='direct':i+=1
        scorer=GraceLean('diagonal');hits=[]
        for r in rows[i:]:
            cand=scorer.push(r['t'],r['pose'],r['token'])
            if cand and abs(cand['bottom_s']-b)<=.20 and not cand.get('interrupted'):hits.append(cand)
        if len(hits)!=1:return no('second_turn')
        new=hits[0]['results'][LEAN];verdict['second_score']=new['score']
        if not new['hit'] or new['confidence']=='低':return no('second_low')
        verdict['arms'].append('rescored')
        verdict['global_single']=all(r.get('global_single') for r in window)
        return no('pending')

    def step(self,f,events):
        t=f['t'];out=[];prev=self.history[-1] if self.history else None
        if prev is not None and f['token'] != prev['token']:
            self.history.clear()
            if self.pending:
                out.append(dict(self.pending[0],reason='cancelled'))
                self.pending=None
        self.history.append(f)
        if self.pending is not None:
            v,n=self.pending;self.pending=None
            if (t-v['original']>.36 or f['kind']!='direct' or f['view']!='diagonal'
                or not link(prev,f) or any(LEAN in e.get('results',{}) for e in events)):
                out.append(dict(v,reason='cancelled'))
            else:
                v['global_single']=bool(v['global_single'] and f.get('global_single'))
                if n==1:
                    v['arms'].append('confirmed')
                    if v['global_single']:v['arms'].append('global')
                    out.append(dict(v,reason='confirmed',additional_delay_s=t-v['original']))
                else:self.pending=(v,n-1)
        for e in events:
            r=e.get('r81_research',{}).get(LEAN)
            if not r or not r['review_only'] or not e.get('after_gap'):continue
            v=self.check(e)
            if v['reason']=='pending':self.pending=(v,2)
            else:out.append(v)
        return out

    def anchored(self, frame, bottom):
        """Require a clear direct observation at both the turn and decision."""
        if frame['kind'] != 'direct':
            return False
        return any(row['kind'] == 'direct' and row['token'] == frame['token']
                   and abs(row['t'] - bottom) < .07 for row in self.history)

    def finish(self):
        v=self.pending;self.pending=None
        return [] if v is None else [dict(v[0],reason='eof')]

class Phone9(Capture):
    def __init__(self,net,*,solo_review=False):
        self.angle=View9(load9())
        super().__init__(net,solo_review=solo_review)
    def reset(self):
        super().reset();self.verify=Confirm();self.angle.reset()
    @staticmethod
    def messages(t,updates):
        return [dict(event='r9_review',time_s=float(t),task=LEAN,shadow_only=True,
                     production_enabled=False,confidence='低',would_display=False,**v) for v in updates]
    def step(self,t,img,point=None,*,det=None):
        events=super().step(t,img,point,det=det)
        p=self.primary
        direct=self.state=='locked' and p.source=='direct' and self.last_clear==t
        alt=self.angle.push(t,p.last_pose if direct else None,p.selector.generation,self.state)
        f,modified=routed(self.latest,events,alt)
        for e,m in zip(events,modified,strict=True):
            if LEAN in m.get('r81_research',{}):
                baseline=e['r81_research'][LEAN]['would_display']
                eligible=m['r81_research'][LEAN]['would_display']
                anchored=self.verify.anchored(f,e['bottom_s'])
                if eligible and not baseline:
                    eligible=anchored
                e['r9_angle_study']=dict(view=alt,guarded_view=f['view'],shadow_only=True,
                    baseline=baseline,candidate=bool(eligible),direct_anchors=anchored)
        updates=self.verify.step(f,modified)
        return events+self.messages(t,updates)
    def finish(self):
        tail=self.verify.finish()
        return super().finish()+(self.messages(self.latest['t'],tail) if tail else [])
