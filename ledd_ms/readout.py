"""Read-only reports based on a fixed fit and held-out calibration rows."""
import numpy as np
from .online import draw_indices,THRESHOLD
from .dual_monitor import DualMonitor
from . import reference as c

def ks_batch(xs,y,mask):
    vals=np.sort(np.where(mask[:,:,None],y,np.inf),axis=1)
    n=mask.sum(axis=1)
    row=np.arange(y.shape[1])[None,:]
    out=np.zeros((len(y),y.shape[2]))
    denom=np.maximum(n[:,None],1)
    for j,q in enumerate(xs.T):
        a=vals[:,:,j]
        left=np.searchsorted(q,a,side='left')/len(q)-row/denom
        right=(row+1)/denom-np.searchsorted(q,a,side='right')/len(q)
        out[:,j]=np.where(row<n[:,None],np.maximum(left,right),0).max(1)
    return out

def corr_batch(y,mask):
    n=mask.sum(1)
    mu=np.einsum('bni,bn->bi',y,mask)/np.maximum(n[:,None],1)
    z=np.where(mask[:,:,None],y-mu[:,None,:],0.)
    norm=np.linalg.norm(z,axis=1)
    ok=norm>np.maximum(1e-13*np.abs(mu)*np.sqrt(n[:,None]),0)
    z=np.divide(z,norm[:,None,:],out=np.zeros_like(z),where=ok[:,None,:])
    return np.clip(z.transpose(0,2,1)@z,-1,1),ok

def winner(scores,eligible):
    best=np.max(scores,initial=0)
    if len(scores)<2 or not eligible.all() or best<=0:return None
    idx=np.flatnonzero(np.isclose(scores,best,rtol=1e-10,atol=1e-13))
    return int(idx[0]) if len(idx)==1 else None

def top_order(scores,kept):
    return kept[np.argsort(-scores,kind='stable')].tolist() if scores.max(initial=0)>0 else []

class Explanation:
    def __init__(self,model,cal,m,bank_offset=0):
        self.model=model;self.cal=np.array(cal,float,copy=True);self.m=m
        self.offset=bank_offset;self.law=None
        self.d=len(model.kept)
        self.ii,self.jj=np.triu_indices(self.d,1) if model.dependency else (np.array([],int),np.array([],int))
        self.ref=[]
        for j in range(model.k):
            x=model.x[model.r.ref_assignments_==j]
            r,v=corr_batch(x[None],np.ones((1,len(x)),bool))
            mu=x.mean(0) if len(x) else np.zeros(self.d)
            self.ref.append((np.sort(x,axis=0),r[0],v[0],mu))
    def raw(self,Y):
        model=self.model
        y=model.project(Y);b,n,d=y.shape
        assert n==self.m
        g=model.r.predict_clusters(y.reshape(-1,d)).reshape(b,n) if model.k>1 else np.zeros((b,n),int)
        cnt=np.zeros((b,model.k),int)
        m=np.zeros((b,model.k,d));e=np.zeros((b,model.k,len(self.ii)));dc=np.zeros_like(e);dm=np.zeros_like(m)
        for j,(xs,rf,vf,mu) in enumerate(self.ref):
            mask=g==j
            k=mask.sum(1);cnt[:,j]=k
            N=len(xs)
            if N<THRESHOLD:continue
            w=np.where(k>=THRESHOLD,np.sqrt(N*k/(N+k)),0)
            if w.max()==0:continue
            dm[:,j]=np.where(k[:,None]>0,np.einsum('bni,bn->bi',y,mask)/np.maximum(k[:,None],1)-mu,0.)
            m[:,j]=ks_batch(xs,y,mask)*w[:,None]
            if len(self.ii):
                r,v=corr_batch(y,mask)
                ok=v&vf[None,:]
                dc[:,j]=np.where(ok[:,self.ii]&ok[:,self.jj],(r-rf)[:,self.ii,self.jj],0)
                e[:,j]=abs(dc[:,j])*w[:,None]
        return m,e,cnt,dc,dm
    def bank(self):
        if self.law is None:
            indices=draw_indices(self.model.seed+self.offset,len(self.cal),self.m,32)
            m,e,*_=self.raw(self.cal[indices])
            b=np.stack([m.max((1,2)),e.max((1,2),initial=0)],axis=1)
            scale=np.sort(b,axis=0)[-7]
            self.law=scale,(b/np.where(scale>0,scale,np.inf)).max(1)
        return self.law
    def score(self,x):
        model=self.model;indices=model.kept
        if not model.k:return dict(K=0,status='no_varying_coordinate',max_rank=300,supported=[],ranking=[],pair=None,pairs=[],candidate_region=None,region=None,W=[],KS=[],simple=[],simple_region=None,ks_region=None)
        scale,law=self.bank()
        def rank(scores):return 1+np.sum(law>=np.asarray(scores)[...,None],axis=-1)
        m,e,cnt,dc,dm=[v[0] for v in self.raw(x[None])]
        use=(cnt>=THRESHOLD)&(model.rc>=THRESHOLD)
        m0=m/scale[0] if scale[0] else m*0
        l0=e/scale[1] if scale[1] else e*0
        primary=m0.max(0)
        scores=primary.copy();simp=m.max(0);edges=l0.max(0)
        for pos in (self.ii,self.jj):
            np.maximum.at(scores,pos,edges)
            np.maximum.at(simp,pos,e.max(0)/2)
        region=np.maximum(m0.max(1),l0.max(1,initial=0))
        sreg=np.maximum(m.max(1),e.max(1,initial=0)/2)
        base_region=winner(region,use)
        order=top_order(scores,indices);ranks=rank(scores);maxrank=int(rank(scores.max(initial=0)))
        passed=top_order(np.where(ranks<=7,scores,0),indices)
        passed=[int(j) for j in passed if j in indices[ranks<=7]]
        pairs=[]
        for t in np.argsort(-edges,kind='stable'):
            if edges[t]<=0:break
            w=int(np.argmax(l0[:,t]))
            pairs.append(dict(i=int(indices[self.ii[t]]),j=int(indices[self.jj[t]]),score=float(edges[t]),delta=float(dc[w,t]),component=winner(l0[:,t],use),rank=int(rank(edges[t]))))
        pair=pairs[0] if pairs and (len(pairs)==1 or not np.isclose(pairs[0]['score'],pairs[1]['score'],rtol=1e-10,atol=1e-13)) else None
        n_eff=cnt*model.rc/np.maximum(1,cnt+model.rc)
        raw=m/np.sqrt(np.maximum(n_eff[:,None],1))
        xx=model.project(x)
        wa=c.mean_feature_wasserstein(model.x,xx)/(model.x.std(axis=0)+1e-8)
        pp=None
        if model.dependency:
            v=(c.safe_corr_matrix(xx)-c.safe_corr_matrix(model.x))[self.ii,self.jj]
            t=np.argmax(abs(v))
            if abs(v[t])>0:pp=[int(indices[self.ii[t]]),int(indices[self.jj[t]]),float(v[t])]
        status='no_usable_evidence' if not order else 'weak' if maxrank>7 else 'supported_pooled_only' if model.k==1 else 'supported_region_unavailable' if base_region is None else 'supported'
        return dict(K=model.k,status=status,reference_counts=model.rc.tolist(),counts=cnt.tolist(),variable_columns=indices.tolist(),eligible=use.tolist(),scales=scale.tolist(),max_rank=maxrank,ranking=order,feature_scores=scores.tolist(),feature_ranks=ranks.tolist(),supported=passed,region=base_region if passed else None,candidate_region=base_region,W=top_order(wa,indices),pooled_w=wa.tolist(),pooled_pair=pp,KS=top_order(raw.max(0),indices),ks_region=winner(raw.max(1),use),simple=top_order(simp,indices),simple_region=winner(sreg,use),marginal=top_order(primary,indices),local_ks=raw.tolist(),signed_mean=dm.tolist(),local_scores=m0.tolist(),region_scores=region.tolist(),pairs=pairs,pair=pair,mass_delta=(cnt/self.m-model.rc/model.rc.sum()).tolist())

def display(z):
    r=z['recent_report'];h=z['historical_report']
    separate=z['source'][0]!=0
    p=r['pair'];old=z['R'].get('region')
    strong=bool(p and p['rank']<=7 and p['score']>np.max(r.get('local_scores',[0])))
    loc=p['component'] if strong else None
    ho=z['R']['order']
    if separate:
        ho=[]
        if h['K']:
            cols=np.array(h['variable_columns'],int);s=np.max(h['local_scores'],axis=0)
            for pair in h['pairs']:
                if pair['rank']<=7:
                    j=np.isin(cols,[pair['i'],pair['j']]);s[j]=np.maximum(s[j],pair['score'])
            ho=top_order(s,cols)
    return dict(time=z['t'],source=z['source'],distinct_reference=separate,historical_order=ho,recent_order=z['R']['order'],original_region=old,relation_region=loc,reported_region=old,dominant_pair=p if strong else None,recent_flag=r['status'],historical_flag=h['status'],recent_supported_features=r['supported'],historical_supported_features=h['supported'])

class DiagnosticMonitor:
    def __init__(self,initial,seed=42,*,fixed=False,energy=False):
        initial=np.asarray(initial,float)
        self.base=DualMonitor(initial,seed=seed,fixed=fixed,energy=energy)
        self.H=Explanation(self.base.H[1],np.vstack(initial[4:]),self.base.m,0)
        self.R=self.H
    def step(self,chunk):
        chunk=np.asarray(chunk,float)
        b=self.base
        prev=list(b.buf)[-4:] if b.first is not None and b.t-b.first>=8 else None
        ev=b.step(chunk)
        if ev['action']=='adopt':
            assert prev is not None and b.R[0]==(ev['t']-8,4,4)
            self.R=Explanation(b.R[1],np.vstack(prev),b.m,0)
        if ev['started']:
            r=self.R.score(chunk)
            h=self.H.score(chunk) if self.H is not self.R else r
            ev.update(recent_report=r,historical_report=h)
            ev['display']=display(ev)
        return ev
