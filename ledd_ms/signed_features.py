"""Bounded, signed summaries for the same physical feature, with no decision feedback."""
import numpy as np
def values(x):
    a=np.asarray(x,float)
    if a.ndim!=1 or not len(a) or not np.isfinite(a).all():raise ValueError("Expected one finite nonempty column")
    return a
def profile(h,w,x):
    """Exact empirical quantile integrals, including unequal sample sizes."""
    z=[np.sort(values(v)) for v in (h,w,x)]
    u=np.unique(np.concatenate([np.arange(len(t)+1)/len(t) for t in z]))
    mid=(u[1:]+u[:-1])/2
    a,b,c=[t[np.minimum((mid*len(t)).astype(int),len(t)-1)] for t in z]
    def area(v):return np.diff(u)@v
    up=area(np.maximum(c-b,0))
    dn=area(np.maximum(b-c,0))
    cancelled=area(np.where((b-a)*(c-b)<0,np.minimum(abs(b-a),abs(c-b)),0))
    return dict(up=up,down=dn,mean_delta=up-dn,recent_W1=up+dn,initial_W1=area(abs(c-a)),previous_W1=area(abs(b-a)),cancelled=cancelled)
def bridge(prev,x,old,new):
    old0=profile(old,old,prev)['initial_W1']
    old1=profile(old,old,x)['initial_W1']
    new1=profile(new,new,x)['initial_W1']
    return dict(data=old1-old0,reference=new1-old1,total=new1-old0)
def pair(a,b):
    a=values(a);b=values(b)
    if len(a)!=len(b):raise ValueError('Unpaired rows')
    if np.ptp(a)==0 or np.ptp(b)==0:return None
    da=a-a.mean();db=b-b.mean()
    return float((da@db)/np.sqrt((da@da)*(db@db)))
