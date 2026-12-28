"""Optional current-reference retry rule. The main paper's unchanged rule is 'primary'."""
from collections import deque
import numpy as np
from .online import THRESHOLD, VARIANTS
Q = 1.7939461795083627

def scales(model,bank):
    if bank is None:return np.full(4,np.nan)
    raw=bank.raw.copy()
    if not model.dependency:raw[:,2]=np.nan
    raw[:,3]=bank.region[:,VARIANTS.index('guard')].max(1)
    if model.k<2:raw[:,3]=np.nan
    else:raw[~((bank.count>=THRESHOLD)&(model.rc[None,:]>=THRESHOLD)).any(1),3]=np.nan
    return np.array([np.ptp(np.quantile(v[np.isfinite(v)],[.25,.75])) if np.isfinite(v).sum()>1 else np.nan for v in raw.T])

class Retry:
    """Record one vector per completed R query, in a separate six-block buffer."""
    def __init__(self):
        self.buffer=deque(maxlen=6)
        self.source=None
        self.last=None
    def observe(self,view,report):
        source,model,bank,_=view
        if source!=self.source:
            self.source=source;self.buffer.clear()
            self.iqr=scales(model,bank)
        self.buffer.append([report['channels'][c]['raw'] for c in 'GMDV'])
        self.last={'state':'no_test','strength':None}
    def accept(self):
        x=np.array(self.buffer,float)
        valid=np.isfinite(x).all(axis=0)&np.isfinite(self.iqr)&(self.iqr>0)
        if len(x)<6 or not valid.any():
            self.last['state']='pass_without_history'
            return True
        dif=(x[-2:,valid]-np.median(x[:4,valid],axis=0))/self.iqr[valid]
        strength=max(0.,float(np.maximum(dif.min(0),-dif.max(0)).max()))
        accepted=strength>Q
        self.last=dict(state='confirmed' if accepted else 'retry',strength=strength)
        return accepted

class RetryStep:
    """Use the base monitor's preparation, scores and explanations with one extra check before opening."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.retry=Retry()
    def step(self,chunk):
        x=np.asarray(chunk,float)
        if x.shape!=(self.m,self.d) or not np.isfinite(x).all():
            raise ValueError('Inconsistent or nonfinite chunk.')
        action,p=self._prepare()
        rank,q,tail=self._score(self.R,x)
        self.retry.observe(self.R,self.observed[self.R[0]])
        candidate=rank<=7;started=False
        self.streak=self.streak+1 if candidate else 0
        if self.first is None:
            if self.streak>=2:
                if self.retry.accept():
                    self.first=self.t-1;self.quiet=0;started=True
                else:
                    self.streak=1
        else:
            self.quiet=0 if candidate else self.quiet+1
            if self.quiet>=2:self.first=None;self.quiet=0
        record=dict(t=self.t,source=self.R[0],action=action,screen=p,candidate=candidate,
                    full=rank/300 if self.R[1].k else None,started=started,active=self.first is not None,
                    K=self.R[1].k,constant_changes=self.R[1].flags(x),calibration_flags=self.R[3],
                    historical_constant_changes=self.H[1].flags(x))
        if started:
            r=self._explain(self.R,x,(rank,q,tail))
            h=r.copy() if self.R is self.H else self._explain(self.H,x,self._score(self.H,x))
            record.update(H=h,R=r)
        self.buf.append(x.copy());self.t+=1
        return record
