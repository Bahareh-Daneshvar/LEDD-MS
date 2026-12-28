import numpy as np
import scipy.stats as ss
def upper(y,cali):
    a=np.sort(cali);i=np.searchsorted(a,y,'left');n=len(a)
    lo=a[np.clip(i-1,0,n-1)];hi=a[np.clip(i,0,n-1)]
    z=np.divide(y-lo,hi-lo,out=np.full(y.shape,.5),where=hi>lo)
    rk=np.where(i==0,0,np.where(i==n,n,(i-1)+np.clip(z,0,1)))
    return (n-rk+1)/(n+1)
def probs(null,cur,dep=True):
    # Empirical ranks for the bank and interpolated tails for the query.
    select=[0,1,2,3] if dep else [0,1,3]
    null=null[:,select];cur=cur[:,select]
    rank=lambda v:ss.rankdata(-v,method='max',axis=0)/len(v)
    def agg(p):
        u=-np.log(np.clip(p,1e-12,1.0))
        return np.column_stack([u.max(1),2*u.sum(1)])
    def pv(z,r):return np.column_stack([upper(w,v) for w,v in zip(z.T,r.T)])
    a=agg(rank(null));m=rank(a);p=pv(cur,null);q=pv(agg(p),a)
    ret={}
    for key,x,y in [('Full',m.min(1),q.min(1)),('MaxOnly',m[:,0],q[:,0]),('FisherOnly',m[:,1],q[:,1])]:
        ret[key]=(1+np.searchsorted(np.sort(x),y,'right'))/(1+len(x))
    return ret,p
