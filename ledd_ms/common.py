"""Maximum pairwise difference used in the dependence view."""
import numpy as np
from . import reference as c
from .online import Model

def dmax(m,arr):
    z=m.project(arr)
    if z.ndim==2:z=z[None]
    assert m.dependency and 2<=z.shape[2]<=32
    ref=c.safe_corr_matrix(m.x)
    parts=[]
    for x in (z[i:i+75] for i in range(0,len(z),75)):
        y=x-x.mean(1,keepdims=True)
        np.copyto(y,0.,where=np.ptp(x,axis=1,keepdims=True)==0)
        u=y/np.maximum(np.linalg.norm(y,axis=1,keepdims=True),1e-100)
        co=u.transpose(0,2,1)@u
        r=np.arange(co.shape[-1]);co[:,r,r]=0
        parts.append(abs(co-ref).max(axis=(1,2)))
    return np.concatenate(parts)

class DmaxModel(Model):
    def describe(self,X):
        v=super().describe(X)
        if self.dependency:v.raw[:,2]=dmax(self,X)
        return v
