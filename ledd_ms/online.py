"""Online experimental LEDD-MS. No historical regional ratio is evaluated.
Global constants are monitored separately. The automatic Full rule is unchanged.
"""
from dataclasses import dataclass
import numpy as np
from scipy.stats import ks_2samp
from . import reference as c
from .reference import newfit
from .evaluate import probs
VARIANTS=('guard','taper')
THRESHOLD=12

def first_three(d,y):
    r=d.reference;x=r.ref_X_original_; z=np.asarray(y);b,n,p=z.shape;flat=z.reshape(-1,p)
    ll=r.score_samples(flat).reshape(b,n)
    lo,hi=np.quantile(ll,[.1,.9],axis=1)
    keep=(ll>=lo[:,None])&(ll<=hi[:,None]); g=(ll*keep).sum(1)/np.maximum(1,keep.sum(1))
    if np.any(keep.sum(1)==0):g[keep.sum(1)==0]=ll[keep.sum(1)==0].mean(1)
    # 1-D empirical W1 for equal integer mass multiples, equivalent to repeating each order statistic.
    k=min(p,5); xs=np.sort(x,axis=0)
    cur=np.sort(z,axis=1)
    if len(x)%n==0:
        xs=xs.reshape(n,-1,p)
        dist=sum(np.abs(cur-xs[:,i,:]).mean(axis=1) for i in range(xs.shape[1]))/xs.shape[1]
    else:
        u=np.unique(np.r_[np.arange(len(x)+1)*n,np.arange(n+1)*len(x)])
        a=xs[u[:-1]//n];cc=cur[:,u[:-1]//len(x)]
        dist=np.einsum('ijk,j->ik',np.abs(cc-a),np.diff(u)/(n*len(x)))
    w=np.sort(dist/r.ref_scale_,axis=1)[:,-k:].mean(1)
    dep=np.zeros(b)
    if d.dependency_enabled_ and p>1:
        mu=z-z.mean(1,keepdims=True)
        np.copyto(mu,0.,where=np.ptp(z,axis=1,keepdims=True)==0)
        u=mu/np.maximum(np.linalg.norm(mu,axis=1,keepdims=True),1e-100)
        R=u.transpose(0,2,1)@u
        R[:,np.arange(p),np.arange(p)]=0
        dep=np.linalg.norm(R-c.safe_corr_matrix(x),axis=(1,2))/np.sqrt(p*(p-1))
    return np.column_stack((g,w,dep,np.zeros(b)))

def safe_terms(u,s,w,p):
    """Positive anchor, in units of NLL per transformed coordinate."""
    scale=max(abs(float(u)),float(s),1/np.sqrt(2*p))
    return np.maximum(0.,1+(w-u)/scale)

def compute_terms(u,s,w,p,delta,ls,rob,cnt,n0,mass):
    """Arguments delta and ls include varying reference coordinates only."""
    if np.any(rob<=0):raise ValueError("A globally flat coordinate requires the separate flag path.")
    nll=safe_terms(u,s,w,p)
    offset=(delta/np.maximum(ls,.05*rob)).mean(axis=1)
    valid=cnt>=THRESHOLD
    ok=n0>=THRESHOLD
    hard=np.where(valid & ok,.5*nll+.3*offset+.2*mass,0.)
    wgt=np.minimum(cnt/float(THRESHOLD),1.)*int(ok)
    # At zero support, .5 is the common neutral NLL baseline. No missing mean is evaluated.
    taper=.5+wgt*(.5*(nll-1)+.3*offset)+.2*mass
    taper=np.where(valid & ok,hard,taper)
    return hard,taper

def decide_status(k,cnt,rc,score,n):
    """Diagnostic eligibility. Indices are zero-based. Unavailable means no component ranking."""
    if k<2:return None,'single_component',[]
    absent=np.where((cnt==0)&(rc>=THRESHOLD))[0].tolist()
    expected=n*rc/rc.sum()
    if any(expected[j]>=THRESHOLD for j in absent):return None,'expected_component_absent',absent
    top=int(np.argmax(score))
    if not np.any((cnt>=THRESHOLD)&(rc>=THRESHOLD)):return None,'no_supported_component',absent
    if cnt[top]<THRESHOLD or rc[top]<THRESHOLD:return None,'low_support_winner',absent
    if score[top]<=0:return None,'no_positive_score',absent
    if np.sum(np.isclose(score,score[top],rtol=1e-10,atol=1e-13))!=1:return None,'tied',absent
    return top,'available',absent

def draw_indices(seed,n,m,block=1,B=299):
    # A short bank draw must have every valid start available.
    block = min(block,m)
    if n<block or m<2 or block<1 or B<2:raise ValueError('Invalid bank dimensions.')
    r=np.random.default_rng(seed)
    if block==1:return r.integers(n,size=(B,m))
    return (r.integers(n-block+1,size=(B,(m+block-1)//block,1))+np.arange(block)).reshape(B,-1)[:,:m]

@dataclass
class Batch:
    raw:np.ndarray
    count:np.ndarray
    region:np.ndarray

class Model:
    """No test rows, intervention labels or outcomes enter the immutable fit."""
    def __init__(self,ref,seed=42,tolerance=0.):
        x=np.asarray(ref,float)
        if x.ndim!=2 or min(x.shape)<1 or len(x)<THRESHOLD or not np.isfinite(x).all():
            raise ValueError('Reference must be a finite matrix with at least 12 rows.')
        self.dim=x.shape[1];self.seed=seed
        self.tol=np.broadcast_to(np.asarray(tolerance,float),(self.dim,)).copy()
        if not np.isfinite(self.tol).all() or (self.tol<0).any():raise ValueError('Invalid measurement tolerance.')
        self.anchor=x[0].copy()
        self.fixed=(x==x[0]).all(axis=0)
        self.kept=np.where(~self.fixed)[0]
        self.x=x[:,self.kept].copy()
        self.k=0;self.d=None;self.dependency=False;self.rc=np.zeros(0,int)
        if not len(self.kept):return
        self.d=newfit(self.x,seed);r=self.d.reference; self.r=r;self.k=r.k_
        self.dependency=self.d.dependency_enabled_=(2<=len(self.kept)<=32)
        self.rc=np.bincount(r.ref_assignments_,minlength=self.k)
        sd=self.x.std(0);mad=1.4826*np.median(abs(self.x-np.median(self.x,0)),0)
        self.rob=np.where(mad>0,mad,sd)
        if not (np.isfinite(self.rob).all() and np.all(self.rob>0)):raise ValueError('Unresolved reference scale.')
        ll=r.score_samples(self.x)
        self.sd=np.array([ll[r.ref_assignments_==j].std() if self.rc[j] else ll.std() for j in range(self.k)])
        self.local=np.stack([self.x[r.ref_assignments_==j].std(axis=0) if self.rc[j]>=2 else sd for j in range(self.k)])
    def project(self,x):
        x=np.asarray(x,float)
        if x.ndim not in (2,3) or x.shape[-1]!=self.dim or x.shape[-2]<2 or not np.isfinite(x).all():
            raise ValueError('Expected a finite chunk or stack of chunks, with fitted columns.')
        return x[...,self.kept]
    def flags(self,x):
        x=np.asarray(x,float);self.project(x)
        if x.ndim!=2:raise ValueError('Pass exactly one chunk.')
        ann={}
        for j in np.where(self.fixed)[0]:
            delta=abs(x[:,j]-self.anchor[j]);n=int(np.count_nonzero(delta>self.tol[j]))
            if n:ann[int(j)]=dict(count=n,fraction=n/len(x),max_delta=float(max(delta)),tol=float(self.tol[j]))
        return ann
    def describe(self,X):
        if not self.k:raise ValueError('Continuous channels unavailable.')
        y=self.project(X)
        if y.ndim==2:y=y[None,:,:]
        b,n,p=y.shape;r=self.r
        # Do not compute the singular archived score, including in diagnostic calls.
        v=np.concatenate([first_three(self.d,y[i:i+75]) for i in range(0,b,75)])
        if not np.isfinite(v).all():raise FloatingPointError('Non-finite primary score.')
        z=np.zeros((b,len(VARIANTS),self.k));ns=np.zeros((b,self.k),int)
        if self.k==1:
            ns[:]=n
            return Batch(v,ns,z)
        flat=y.reshape(-1,p)
        a=r.predict_clusters(flat).reshape(b,n)
        nll=r.score_samples(flat).reshape(b,n)
        for j in range(self.k):
            m=a==j;cnt=m.sum(1);ns[:,j]=cnt
            active=cnt>0;den=np.maximum(cnt,1)
            u=r.ref_cluster_mean_nll_[j];sd=self.sd[j]
            w=np.where(active,(nll*m).sum(1)/den,u)
            delta=np.abs(np.einsum('ij,ijk->ik',m,y)/den[:,None]-r.ref_cluster_mu_[j])
            delta[~active]=0.
            mass=np.abs(cnt/n-r.ref_cluster_mass_[j])
            z[:,0,j],z[:,1,j]=compute_terms(u,sd,w,r.n_active_dims_,delta,self.local[j],self.rob,cnt,self.rc[j],mass)
        if not np.isfinite(z).all():raise FloatingPointError('Non-finite regional output.')
        return Batch(v,ns,z)
    def scores(self,bank,queries,variant):
        idx=VARIANTS.index(variant)
        b=bank.raw.copy();y=queries.raw.copy()
        b[:,3]=bank.region[:,idx,:].max(axis=1)
        y[:,3]=queries.region[:,idx,:].max(axis=1)
        # With K=1, the all-zero R column has empirical tail 1 and zero evidence.
        ps,p=probs(b,y,self.dependency)
        tails=np.ones((len(y),4))
        tails[:,[0,1,2,3] if self.dependency else [0,1,3]]=p
        if not np.isfinite(tails).all() or not np.isfinite(ps['Full']).all():raise FloatingPointError('Invalid tail score.')
        return ps['Full'],tails
    def diagnose(self,x,q,i,variant,p,cache=None):
        idx=VARIANTS.index(variant);c0=q.count[i];s=q.region[i,idx]
        top,status,absent=decide_status(self.k,c0,self.rc,s,len(x))
        if cache is None:cache={}
        xx=self.project(x)
        if 'common' not in cache:
            cache['common']=(self.d._marginal(xx)[1],self.d._dependency(xx)[1] if self.dependency else np.zeros(xx.shape[1]))
        m,d=cache['common'];names=[1]+([2] if self.dependency else []);parts=[m]+([d] if self.dependency else [])
        tc=top
        if tc is not None:
            if tc not in cache:
                ref=self.x[self.r.ref_assignments_==tc];cur=xx[self.r.predict_clusters(xx)==tc]
                ks=np.zeros(xx.shape[1])
                if min(len(cur),len(ref))>=self.d.cfg.explanation_min_points:
                    ks=np.array([ks_2samp(a,b).statistic for a,b in zip(ref.T,cur.T)])
                cache[tc]=self.d._normalise(ks)
            names.append(3);parts.append(cache[tc])
        w=-np.log(p[names]);w=w/w.sum() if w.sum()>0 else np.ones(len(names))/len(names)
        wt=np.zeros(4);wt[names]=w
        comb=np.zeros(xx.shape[1])
        for v,f in zip(w,parts):comb+=v*f
        order=self.kept[np.argsort(-comb,kind='stable')].tolist() if np.any(comb>0) else []
        return dict(region=top,status=status,absent=absent,counts=c0.tolist(),reference_counts=self.rc.tolist(),
            region_scores=s.tolist(),weights=wt[1:].tolist(),order=order,feature_scores=comb.tolist(),variable_columns=self.kept.tolist())
