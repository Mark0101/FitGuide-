"""Optional interruption policy. It can veto a selection, never introduce one."""
import numpy as np

class ReturnGuard:
    def __init__(self,change=False):
        self.change=change
        self.last=None
        self.clothes=None
        self.reason=None
    def check(self,t,state,color):
        if self.reason:return self.reason
        if state=='ambiguous':self.reason='ambiguous'
        elif self.last is not None and (t<=self.last or t-self.last>.55):self.reason='gap'
        elif state=='locked':
            if color is None or not np.isfinite(color).all():self.reason='invalid'
            elif self.change and self.clothes is not None and 1.-float(color@self.clothes)/2.>.34:
                self.reason='appearance'
            else:
                self.last=t
                self.clothes=color.copy()
        if self.reason:self.clothes=None
        return self.reason
