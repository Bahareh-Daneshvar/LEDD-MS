"""Exploratory explanation at primary openings. Never used by the alarm logic."""
import numpy as np
from .readout import Explanation
from .online import draw_indices

def spread(model,z):
    a=model.x.std(axis=0)
    b=model.project(z).std(axis=1)
    return np.divide(abs(a-b),a+b,out=np.zeros_like(b),where=(a+b)>0)
class PairEvidence:
    """Two m-row candidates, same reference, original 4m calibration rows."""
    def __init__(self,model,cal,m):
        self.model=model
        self.e=Explanation(model,cal,2*m)
        if not model.k:return
        ix=draw_indices(model.seed,len(cal),2*m,32)
        data=cal[ix]
        M,E=self.e.raw(data)[:2]
        b=np.column_stack([M.max(axis=(1,2)),E.max(axis=(1,2),initial=0),spread(model,data).max(axis=1)])
        scale=np.sort(b,axis=0)[-7]
        self.scale=np.where(scale>0,scale,np.inf)
        self.law=np.maximum.accumulate(b/self.scale,axis=1)
        self.e.law=(scale[:2],self.law[:,1])
    def flags(self,previous,now):
        if not self.model.k:return [],[]
        y=np.vstack([previous,now]);z=self.e.score(y)
        score=np.maximum(np.array(z['feature_scores']),spread(self.model,y[None])[0]/self.scale[2])
        order=1+(self.law[:,2,None]>=score[None,:]).sum(0)
        return sorted(z['supported']),self.model.kept[(order<=7)&(score>0)].astype(int).tolist()
def at_opening(monitor,previous,now,output,extra=False):
    """Call just after a primary step. Supply exactly the two candidate blocks."""
    if not output['started']:return None
    det=monitor._detector
    if int(output['t'])-1<output['source'][0]+8:raise ValueError('Previous source mismatch')
    reports={}
    for name,ref in [('current',det.R),('historical',det.H)]:
        if name=='historical' and det.H is det.R:continue
        calc=PairEvidence(ref.model,ref.cal,ref.m)
        a,b=calc.flags(previous,now)
        ranked=output['explanation'].get(name) or output['explanation']['shared']
        v=b if extra else a
        reports[name if det.H is not det.R else 'shared']=dict(
            source=list(map(int,ranked['source'])),supported=v,
            exploratory=[int(j) for j in ranked['ranking'] if j not in v],
            annotation=('two-block + spread' if extra else 'two-block'),
            regional_status=ranked['component_status'])
    return reports
