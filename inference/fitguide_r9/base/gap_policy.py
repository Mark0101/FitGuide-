"""One-sample debounce for shared bottom candidates. Never synthesizes a keypoint."""
from squat_live import frame

class ConfirmGap:
    def __init__(self):
        self.reset()
    def reset(self):
        self.identity=None
        self.last=None
        self.valid=None
        self.waiting=False
        self.uncertain_until=-1e9
    def skip(self,t,pose,identity):
        if self.identity!=identity or identity is None or self.last is None or not 0<t-self.last<=.55:
            self.reset()
        self.identity=identity
        self.last=t
        if identity is None:return False
        if frame(pose) is not None:
            self.valid=t
            self.waiting=False
            return False
        self.uncertain_until=t+.55
        if self.waiting or self.valid is None or not 0<t-self.valid<=.18:
            return False
        self.waiting=True
        return True
    def tag(self,event):
        if event is not None and event['emitted_s']<=self.uncertain_until:
            event['recent_gap']=True
            for value in event.get('results',{}).values():value['confidence']='低'
        return event
