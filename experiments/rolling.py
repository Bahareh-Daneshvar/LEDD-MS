"""Four-block Rolling detector used in the development study."""
import numpy as np
from ledd_ms.online import draw_indices

def moments(x):
    mu=x.mean(axis=1); v=x-mu[:,None,:]
    sd=x.std(axis=1)
    v/=np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-100)
    corr=v.transpose(0,2,1)@v
    j=np.arange(x.shape[-1]);corr[:,j,j]=0.
    return mu,sd,corr
def discrepancy(old,new):
    u,s,c=old;v,h,r=new
    a=abs(u-v)/(s+1e-8)
    b=np.sqrt(2)*abs(s-h)/(s+1e-8)
    return np.maximum(np.maximum(a,b),abs(r-c).max(axis=-1))
def rolling(x,seed):
    m,d=x.shape[1:]
    f=moments(x[:4].reshape(1,-1,d))
    y=x[4:8].reshape(-1,d)
    idx=draw_indices(seed,len(y),m,32)
    bk=discrepancy(f,moments(y[idx])).max(axis=1)
    prev=moments(np.stack([x[t-4:t].reshape(-1,d) for t in range(8,len(x))]))
    feat=discrepancy(prev,moments(x[8:]))
    ranks=1+(bk[:,None]>=feat.max(axis=1)).sum(axis=0)
    return ranks,feat
def rolled(rf,cut,m):
    ranks,feat=rf
    on=quiet=act=0;opened=False;al=[]
    for j,q in enumerate(ranks):
        bit=q<=cut
        on=on+1 if bit else 0
        if not opened:
            if on>=2:
                opened=True;quiet=0
                al.append((8+j,m-1,np.argsort(-feat[j],kind='stable').tolist()))
        else:
            quiet=0 if bit else quiet+1
            if quiet>=2:opened=False;quiet=0
        act+=int(opened)
    return al,act
