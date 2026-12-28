"""Standalone streaming H/R prototype. No test data, labels, or future arrays at fit time."""
from collections import deque
import numpy as np
from .online import Model,draw_indices
from .controller import stability

class DualMonitor:
    """Initial history has shape (8, rows, columns). The fixed H is a report at R confirmations."""
    def __init__(self,initial,seed=42,*,fixed=False,energy=False):
        hist=np.asarray(initial,float)
        if hist.ndim!=3 or len(hist)!=8 or not np.isfinite(hist).all():
            raise ValueError('Pass eight complete initial chunks of finite numeric observations.')
        self.m,self.d=hist.shape[1:]
        if energy:
            if (self.m,self.d)!=(336,1):
                raise ValueError("Energy requires 336 by 1 per week.")
        elif self.m<25 or self.m%25 or self.d<1:
            raise ValueError("The paper screen requires a positive multiple of 25 rows.")
        self.screen_rows=48 if energy else 25
        self.policy='H8' if fixed else 'R8P'
        self.seed=int(seed)
        self.t=8;self.first=None;self.streak=0;self.quiet=0
        self.buf=deque((a.copy() for a in hist),maxlen=8)
        self.H=self._fit(hist,0,4)
        self.R=self.H
    def _fit(self,h,i,f):
        mod=Model(np.vstack(h[:f]),self.seed+i,0.)
        cal=np.vstack(h[f:])
        if not mod.k:bank=None
        else:bank=mod.describe(cal[draw_indices(self.seed+i,len(cal),self.m,32)])
        return (i,f,len(h)-f),mod,bank,mod.flags(cal)
    @staticmethod
    def _score(view,x):
        key,m,b,flags=view
        if not m.k:return 300,None,None
        q=m.describe(x)
        pp,tail=m.scores(b,q,'guard')
        return int(round(pp[0]*300)),q,tail[0]
    @staticmethod
    def _explain(view,x,e):
        key,model,bank,flags=view
        rank,q,tail=e
        z=dict(reference=key,K=model.k,full=rank/300 if model.k else None,constant_changes=model.flags(x),
               calibration_flags=flags,status='no_varying_coordinate',order=[])
        if q is not None:z.update(model.diagnose(x,q,0,'guard',tail))
        return z
    def _prepare(self):
        # At t the buffer ends at t-1. The current observation has no vote on adoption.
        if self.policy=='H8' or self.first is None or self.t-self.first<8:
            return None,None
        if self.streak<2:
            return 'defer',None
        hist=np.stack(self.buf)
        p=stability(hist,self.seed+500+self.t,L=self.screen_rows)
        if p<=.05:
            return 'reject',p
        new=self._fit(hist,self.t-8,4)
        if not new[1].k:
            return 'constant_reference_skipped',p
        self.R=new
        self.first=None;self.streak=0;self.quiet=0
        return 'adopt',p
    def step(self,chunk):
        x=np.asarray(chunk,float)
        if x.shape!=(self.m,self.d) or not np.isfinite(x).all():
            raise ValueError('Inconsistent or nonfinite chunk.')
        action,p=self._prepare()
        rank,q,tail=self._score(self.R,x)
        candidate=rank<=7;started=False
        self.streak=self.streak+1 if candidate else 0
        if self.first is None:
            if self.streak>=2:
                self.first=self.t-1;self.quiet=0;started=True
        else:
            self.quiet=0 if candidate else self.quiet+1
            if self.quiet>=2:self.first=None;self.quiet=0
        record=dict(t=self.t,source=self.R[0],action=action,screen=p,candidate=candidate,
                    full=rank/300 if self.R[1].k else None,started=started,active=self.first is not None,
                    K=self.R[1].k,constant_changes=self.R[1].flags(x),calibration_flags=self.R[3],
                    historical_constant_changes=self.H[1].flags(x))
        if started:
            rec=self._explain(self.R,x,(rank,q,tail))
            hrec=rec.copy() if self.R is self.H else self._explain(self.H,x,self._score(self.H,x))
            record.update(H=hrec,R=rec)
        self.buf.append(x.copy());self.t+=1
        return record
