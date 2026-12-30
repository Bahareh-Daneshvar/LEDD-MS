"""Independent Suite 1 sensitivity check. Never substitute this for missing archived event logs."""
import json, hashlib, argparse
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
from experiments.development import development
from experiments.rolling import rolled
from ledd_ms.online import draw_indices
from scipy.spatial.distance import pdist,cdist
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent
A=pd.read_csv(ROOT/'reference/development.csv').query("method=='LEDD-MS'").set_index(['seed','scenario'])
def calculate(item,seed):
    a=item.x
    m=a.shape[1];D=200
    sha=hashlib.sha256(a.tobytes()).hexdigest()
    assert sha==A.loc[seed,item.name].sha
    s=np.vstack(a[:4]);mu=s.mean(0);sig=s.std(0)
    fit=(s-mu)/sig;cal=(np.vstack(a[4:8])-mu)/sig
    bw=np.median(pdist(fit))
    def kernel(x,y):return np.exp(-cdist(x,y,'sqeuclidean')/(2*bw*bw))
    def within(x):return (kernel(x,x).sum()-len(x))/(len(x)*(len(x)-1))
    def mmd(x,y):return within(x)+within(y)-2*kernel(x,y).mean()
    idx=draw_indices(seed,len(cal),m,32)
    w=np.stack([np.bincount(t,minlength=len(cal)) for t in idx]).astype(float)
    b_mmd=within(fit)+((w@kernel(cal,cal)*w).sum(1)-m)/(m*(m-1))-2*(w@kernel(cal,fit).mean(1))/m
    for i in (0,131,298):assert abs(b_mmd[i]-mmd(fit,cal[idx[i]]))<1e-10
    rng=np.random.default_rng(seed)
    frequency=rng.normal(size=(a.shape[-1],D))/bw
    phase=rng.uniform(0,2*np.pi,size=D)
    def phi(x):return np.cos(x@frequency+phase)*np.sqrt(2./D)
    rates=np.array([1./m,1./(4*m)])
    z0=phi(fit).mean(0)
    phi_c=phi(cal)
    def weights(n):
        l=rates[:,None]
        return (1-l)**n,l*(1-l)**np.arange(n-1,-1,-1)
    def boot(n):
        tail,wt=weights(n)
        indices=draw_indices(seed,len(cal),n,32)
        u=np.stack([np.bincount(t,weights=wt[0]-wt[1],minlength=len(cal)) for t in indices])
        return np.linalg.norm(u@phi_c+(tail[0]-tail[1])*z0,axis=1)
    banks={'MMD':b_mmd,'NEWMA_m':boot(m),'NEWMA_4m':boot(4*m)}
    l,w=weights(4*m);start=l*z0+w@phi_c
    l,w=weights(m)
    def advance(state,block):return l*state+w@phi(block)
    x=(a-mu)/sig
    state=start.copy()
    vals=[];mvals=[]
    for i in range(8,len(x)):
        state=advance(state,x[i])
        vals.append(np.linalg.norm(state[0]-state[1]))
        mvals.append(mmd(np.vstack(x[i-4:i]),x[i]))
    out=[]
    for method,bank in banks.items():
        v=mvals if method=='MMD' else vals
        ranks=1+(bank[:,None]>=v).sum(0)
        alerts,act=rolled((ranks,np.zeros((len(ranks),1))),7,m)
        ts=[int(t) for t,_,_ in alerts]
        out.append(dict(seed=seed,scenario=item.name,sha=sha,events=json.dumps(item.onsets),n=len(x)-8,method=method,times=json.dumps(ts)))
    return out
def one(job):
    seed,data=job
    with threadpool_limits(limits=1):
        return [v for item in development(seed,data) for v in calculate(item,seed)]
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('data',type=Path)
    parser.add_argument('--workers',type=int,default=1)
    args=parser.parse_args()
    jobs=[(351000+37*r,args.data) for r in range(14)]
    with Pool(args.workers) as p:
        out=[]
        for j,chunk in enumerate(p.imap(one,jobs)):
            out+=chunk;print(j,len(out),flush=True)
    (ROOT/'build').mkdir(exist_ok=True)
    pd.DataFrame(out).to_csv(ROOT/'build/kernels.csv',index=False)
