"""Independent paired ranking check. Forest seeds follow the same fixed rule for all paths."""
from pathlib import Path
import numpy as np, pandas as pd
from experiments.development import development
from threadpoolctl import threadpool_limits
from multiprocessing import Pool
import argparse,hashlib,json,time
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier,ExtraTreesClassifier
from sklearn.inspection import permutation_importance
ROOT=Path(__file__).resolve().parent
anchor=pd.read_csv(ROOT/'reference/references_at_alarms.csv').set_index(['scenario','seed'])
development_data=pd.read_csv(ROOT/'reference/development.csv').query('method=="LEDD-MS"').set_index(['scenario','seed'])
def standard(x,q):
    m=np.median(x,axis=0);s=1.4826*np.median(np.abs(x-m),axis=0)
    assert (s>0).all()
    return (x-m)/s,(q-m)/s
def fisher(x,y):
    ridge=np.eye(x.shape[1])*1e-4
    C=np.cov(y,rowvar=False)+ridge;Pi=np.linalg.inv(np.cov(x,rowvar=False)+ridge)
    A=Pi-np.linalg.inv(C)
    return ((A@C)*A).sum(1)+(Pi@(y.mean(0)-x.mean(0)))**2
def forest(x,y,sd,K):
    X=np.vstack((x,y));labels=np.repeat([0,1],[len(x),len(y)])
    vals=[]
    for k,(a,b) in enumerate(StratifiedKFold(K,shuffle=True,random_state=sd).split(X,labels)):
        tree=RandomForestClassifier if K==3 else ExtraTreesClassifier
        model=tree(n_estimators=40,class_weight='balanced',max_depth=10,n_jobs=1,random_state=sd+k).fit(X[a],labels[a])
        if K==3:v=model.feature_importances_
        else:v=permutation_importance(model,X[b],labels[b],scoring='balanced_accuracy',n_repeats=3,n_jobs=1,random_state=sd+k).importances_mean
        vals.append(v)
    return np.mean(vals,axis=0)
def run(job):
    seed,folder=job
    rows=[]
    with threadpool_limits(limits=1):
        for item in development(seed,folder):
            row=anchor.loc[item.name,seed]
            assert row.sha==hashlib.sha256(item.x.tobytes()).hexdigest()==development_data.loc[item.name,seed].sha
            for event,b in enumerate(item.onsets,1):
                found=[(t,i) for t,i in zip(json.loads(row.times),json.loads(row.sources)) if b<=t<=b+2]
                if not found:continue
                t,i=found[0]
                assert i+8<=t
                a,y=standard(np.vstack(item.x[i:i+4]),item.x[t])
                out=dict(scenario=item.name,seed=seed,event=event,t=t,origin=i,sha=row.sha)
                for method,v in [('FSD',fisher(a,y)),('RF',forest(a,y,seed,3)),('ET',forest(a,y,seed,2))]:
                    out[method]=json.dumps(np.argsort(-v,kind='stable').tolist())
                rows.append(out)
    return rows
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('--workers',type=int,default=1)
    args=p.parse_args()
    d=ROOT/'build';d.mkdir(exist_ok=True)
    s=time.monotonic()
    with Pool(args.workers) as pool:
        rows=[]
        for j,z in enumerate(pool.imap(run,[(351000+37*r,args.data) for r in range(14)]),1):
            rows+=z;print(j,len(rows),round(time.monotonic()-s,2),flush=True)
            pd.DataFrame(rows).to_csv(d/'external.csv',index=False)
    assert len(rows)==324
