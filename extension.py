"""Post-hoc Figure 3a extension. Only evaluate the two displayed policies through the common deadline."""
from pathlib import Path
import argparse,json,time
from multiprocessing import Pool
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.mixtures import Rolling,digest
from experiments.rolling import rolling,rolled
from experiments.streams import replicate
from ledd_ms.readout import Explanation,top_order

ROOT=Path(__file__).resolve().parent
ref=pd.read_csv(ROOT/'reference/replication.csv').set_index(['seed','path'])
def component(m,x,t):
    model=m.fit(x,t-4)
    ex=Explanation(model,np.vstack(x[t-8:t-4]),x.shape[1])
    w=ex.score(x[t])
    v=np.max(w['local_scores'],axis=0)
    for p in w['pairs']:
        if p['rank']<=7:
            ix=np.isin(model.kept,[p['i'],p['j']])
            v[ix]=np.maximum(v[ix],p['score'])
    return top_order(v,model.kept)

def path(job):
    with threadpool_limits(limits=1):
        seed,paths,first,second=replicate(*job)
        m=Rolling(seed)
        union=first+second
        rows=[]
        for case in ['hold','mean','scale','pair','weak']:
            raw=paths[case]; sha=digest(raw)
            assert sha==ref.loc[seed,case].sha
            x=raw[:29]
            m8,_,_=m.run(x,'chronological')
            m4={t:r for t,_,r in rolled(rolling(x,seed),7,len(x[0]))[0]}
            for method,alarms in [('Matched rolling',m8),('Roll+Readout',m4)]:
                ts=list(alarms)
                t=next((v for v in ts if 26<=v<=28),None)
                r,h=[],[]; dual=0
                if t is not None and case!='hold':
                    r,h=m8[t] if method=='Matched rolling' else (component(m,x,t),m.cumulative(x,t))
                    dual=int(set(r[:2])==set(second) and set(h[:4])==set(union))
                rows.append(dict(seed=seed,case=case,sha=sha,method=method,times_through_28=json.dumps(ts),
                        window=int(t is not None),dual=dual,second=json.dumps(second),union=json.dumps(union),
                        recent=json.dumps(list(map(int,r))),cumulative=json.dumps(list(map(int,h)))))
    return rows
def summary(df):
    for name,subs in [('Replication',['mean','scale','pair']),('Weak pair',['weak'])]:
        d=df[df['case'].isin(subs)]
        print(name,d.groupby('method').agg(paths=('seed','size'),timely=('window','sum'),both=('dual','sum')))
    print('Hold',df[df['case']=='hold'].groupby('method').window.sum())
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--summary',action='store_true')
    args=p.parse_args()
    if args.summary:
        summary(pd.read_csv(ROOT/'reference/extension.csv'))
    else:
        tic=time.monotonic()
        out=ROOT/'build';out.mkdir(exist_ok=True)
        with Pool(args.workers) as pool:
            rows=[]
            for j,r in enumerate(pool.imap(path,[(k,i) for i in range(30) for k in [0,1]]),1):
                rows+=r
                if j==1 or j%5==0:
                    print(j,round(time.monotonic()-tic,2),flush=True)
                    pd.DataFrame(rows).to_csv(out/'extension.csv',index=False)
        summary(pd.DataFrame(rows))
