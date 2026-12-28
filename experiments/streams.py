"""Paired Gaussian and AR(1) continuations from Principal Replication."""
import numpy as np
from scipy.signal import lfilter

def replicate(f,r):
    seed=11300000+1000*f+r
    gen=np.random.default_rng(seed)
    z=gen.normal(size=(38*250,10))
    if f:
        z[1:]*=np.sqrt(1-.4**2)
        z=lfilter([1],[1,-.4],z,axis=0)
    z=z.reshape(38,250,10)
    perm=gen.permutation(10)
    first,second=np.argsort(perm)[:2].tolist(),np.argsort(perm)[2:4].tolist()
    h=z.copy();h[14:,:,:2]+=[.75,-.75]
    mu=h.copy();mu[26:,:,2:4]+=[.5,-.5]
    scale=h.copy();scale[26:,:,2:4]*=1.5
    def pair(rho):
        tmp=h.copy();tmp[26:,:,3]=rho*h[26:,:,2]+np.sqrt(1-rho**2)*h[26:,:,3];return tmp
    paths={k:np.ascontiguousarray(x[:,:,perm]) for k,x in [('natural',z),('hold',h),('mean',mu),('scale',scale),('pair',pair(.55)),('weak',pair(.35))]}
    assert all(np.array_equal(x[:26],paths['hold'][:26]) for k,x in paths.items() if k!='natural')
    return seed,paths,first,second

