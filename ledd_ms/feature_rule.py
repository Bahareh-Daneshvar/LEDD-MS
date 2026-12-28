"""Experimental side-by-side output for the active reference. No alert feedback."""
import numpy as np
from . import reference as c
def two_readouts(model,x,q,tails):
    native=model.diagnose(x,q,0,'guard',tails)
    if not model.dependency:return native,native
    cur=model.project(x)
    diff=abs(c.safe_corr_matrix(cur)-c.safe_corr_matrix(model.x))
    assert abs(diff.max()-q.raw[0,2])<1e-7
    score=model.d._normalise(diff.max(axis=1))
    r=model.diagnose(x,q,0,'guard',tails,cache={'common':(model.d._marginal(cur)[1],score)})
    for name in native:
        if name not in ('feature_scores','order'):assert native[name]==r[name]
    return native,r

def current_alternative(dual,chunk):
    """Call immediately after a start, before the next query."""
    key,m,b,_=dual.R
    q=m.describe(chunk);v,t=m.scores(b,q,'guard')
    native,new=two_readouts(m,chunk,q,t[0])
    return dict(reference=key,rank=int(round(v[0]*300)),native=native['order'],maximum=new['order'])
