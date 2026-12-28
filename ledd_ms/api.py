"""Streaming interface with a bounded diagnostic history."""
from collections import deque
from itertools import combinations
import numpy as np
from .online_candidate import AlignedMonitor
from .monitor import MaxDual, MaxDiagnostic
from .readout import Explanation
from .online import VARIANTS,THRESHOLD
from .signed_features import profile, pair
from .motion import describe,bank_spread
from .retry_confirmation import RetryStep

def channel_table(view,scored):
    key,model,bank,_=view
    rank,query,tail=scored
    state=dict(source=tuple(int(k) for k in key),K=int(model.k),
               J=int(rank) if query is not None else None,channels={})
    for i,name in enumerate('GMDV'):
        status='available'
        if query is None:status='unscorable'
        elif name=='D' and not model.dependency:status='disabled'
        elif name=='V':
            if model.k<2:status='single_component'
            elif not ((query.count[0]>=THRESHOLD)&(model.rc>=THRESHOLD)).any():status='unsupported'
        row=dict(status=status,raw=None,tail=None,above_bank=None,delta=None)
        if status=='available':
            if name=='V':
                variant=VARIANTS.index('guard')
                val=float(query.region[0,variant].max())
                cap=float(bank.region[:,variant].max())
            else:
                val=float(query.raw[0,i]);cap=float(bank.raw[:,i].max())
            row.update(raw=val,tail=float(tail[i]),above_bank=bool(val>cap))
        state['channels'][name]=row
    return state
class _Instrumented(MaxDual):
    def _score(self,view,x):
        result=super()._score(view,x)
        self.observed[view[0]]=channel_table(view,result)
        return result
class _WithRetry(RetryStep,_Instrumented):
    pass
class _Diagnostics(MaxDiagnostic):
    def __init__(self,initial,seed,confirmation):
        a=np.asarray(initial,float)
        self.base=(_WithRetry if confirmation=="retry" else _Instrumented)(a,seed=seed)
        self.H=Explanation(self.base.H[1],np.vstack(a[4:]),self.base.m,0)
        self.R=self.H
def _corr(z):
    if z.shape[1]>32:return {}
    return {(i,j):pair(z[:,i],z[:,j]) for i,j in combinations(range(z.shape[1]),2)}
def _minus(a,b):return None if a is None or b is None else float(a-b)

class LEDDMS(AlignedMonitor):
    """Eight-record evidence ring by default. No labels or future blocks."""
    def __init__(self,initial,seed=42,*,capacity=8,include_motion=True,confirmation="primary"):
        if not isinstance(capacity,int) or capacity<2:raise ValueError('capacity must be an integer >= 2')
        a=np.array(initial,float,copy=True)
        if confirmation not in ("primary","retry"):raise ValueError("confirmation must be primary or retry")
        self.confirmation=confirmation
        self._detector=_Diagnostics(a,seed,confirmation)
        self.initial=np.vstack(a[:4])
        self.current=self.initial
        self._corrH=self._corrR=_corr(self.initial)
        self.history=deque(maxlen=capacity)
        self.include_motion=bool(include_motion)
        self._sd=self.initial.std(axis=0)
        self._iqr=bank_spread(self._detector.base.H[2])
    @property
    def latest(self):
        return self.history[-1] if self.history else None
    def step(self,chunk):
        b=self._detector.base
        x=np.asarray(chunk,float)
        before=list(b.buf)
        old=b.R[0];prev=self.latest;before_fit=self.current
        b.observed={}
        result=super().step(x)
        if b.H[0] not in b.observed:b._score(b.H,x)
        h=b.observed[b.H[0]];r=b.observed[b.R[0]]
        if old!=b.R[0]:
            self.current=np.vstack(before[:4]);self._corrR=_corr(self.current)
        if prev is not None:
            for which,z in [('R',r),('H',h)]:
                if prev[which]['source']==z['source']:
                    for k,v in z['channels'].items():
                        v['delta']=_minus(v['raw'],prev[which]['channels'][k]['raw'])
        w=np.vstack(before[-4:]);features=[]
        for j,col in enumerate(x.T):
            z=profile(self.initial[:,j],w[:,j],col)
            cr=profile(self.current[:,j],self.current[:,j],col) if r is not h else z
            dist=float(cr['initial_W1'])
            item=dict(axis=j,mean=float(col.mean()),mean_vs_H=float(col.mean()-self.initial[:,j].mean()),
                mean_vs_R=float(col.mean()-self.current[:,j].mean()),mean_vs_W=float(z['mean_delta']),
                sd_vs_W=float(col.std()-w[:,j].std()),W1_H_W=float(z['previous_W1']),
                W1_H_Q=float(z['initial_W1']),W1_R_Q=dist,W1_W_Q=float(z['recent_W1']),
                recent_up=float(z['up']),recent_down=float(z['down']),cancelled=float(z['cancelled']),
                data_part=None,reference_part=None,observed_change=None)
            if prev is not None:
                old_now=dist if old==b.R[0] else float(profile(before_fit[:,j],before_fit[:,j],col)['initial_W1'])
                old_then=prev['features'][j]['W1_R_Q']
                item.update(data_part=old_now-old_then,reference_part=dist-old_now,observed_change=dist-old_then)
            features.append(item)
        c=_corr(x);cw=_corr(w)
        pairs=[dict(left=i,right=j,corr=c[i,j],corr_minus_H=_minus(c[i,j],self._corrH[i,j]),
                    corr_minus_R=_minus(c[i,j],self._corrR[i,j]),corr_minus_W=_minus(c[i,j],cw[i,j])) for i,j in c]
        row={k:result[k] for k in ['t','candidate','started','active','action','scorable']}
        row.update(shared=r is h,refreshed=old!=b.R[0],H=h,R=r,previous_R=old,W_from=int(result['t']-4),
                   features=features,pairs=pairs,pairs_available=bool(c))
        if self.confirmation=="retry":row["confirmation"]=dict(b.retry.last)
        self.history.append(row)
        if self.include_motion:row["motion"]=describe(self.history,self._sd,self._iqr)
        return result
