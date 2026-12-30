"""Compare onset-only scoring, ignoring return windows, and counting each observed return."""
from pathlib import Path
import numpy as np, pandas as pd, json
import audit
ROOT=Path(__file__).resolve().parent
def run():
    old=pd.read_csv(ROOT/'reference/development.csv')
    new=pd.read_csv(ROOT/'reference/kernels.csv')
    rows=[]
    for r in pd.concat([old,new]).itertuples():
        b=json.loads(r.events);w=audit.DURATION[r.scenario.removesuffix('_twoevent')]
        untouched=json.loads(r.times)
        ts=untouched.copy();last=7+int(r.n)
        ret=[s+w for s in b if s+w<=last] if w else []
        assert not w or len(ret)==2
        assert all(x>=8 and x<=last for x in ts)
        assert all(abs(t-z)>2 for t in ret for z in b)
        hits=[]
        for z in b+ret:
            h=next((v for v in ts if z<=v<=min(z+2,last)),None)
            hits.append(int(h is not None))
            if h is not None:ts.remove(h)
        n=len(untouched)
        h=sum(hits[:2])
        u=n-h
        near=sum(any(z<=t<=z+2 for z in ret) for t in untouched)
        rows.append(dict(method=r.method,scenario=r.scenario,seed=r.seed,returns=len(ret),hits=h,U=u,near=near,ret_hits=sum(hits[2:]),F1=2*h/(n+2),ignore=2*h/(n+2-near),score_returns=2*sum(hits)/(n+2+len(ret))))
    a=pd.DataFrame(rows)
    assert (a.groupby('method').size()==168).all()
    print('Method    hits  unmatched   near   matchedReturns  F1   ignore   score_returns')
    for k,g in a.groupby('method'):
        print(k,*g[['hits','U','near','ret_hits']].sum(),*[round(v,7) for v in g[['F1','ignore','score_returns']].mean()])
    f=a[a.method.isin(['LEDD-MS','Rolling'])].groupby(['scenario','method'])[['F1','ignore','score_returns']].mean()
    gap=f.xs('LEDD-MS',level=1)-f.xs('Rolling',level=1)
    ii=np.random.default_rng(20261229).integers(0,len(gap),(20000,len(gap)))
    print('Paired differences, resampling scenarios, seed 20261229')
    for col in gap:
        print(col,gap[col].mean(),np.quantile(gap[col].values[ii].mean(1),[.025,.975]))
    (ROOT/'build').mkdir(exist_ok=True)
    a.to_csv(ROOT/'build/return_paths.csv',index=False)
if __name__=='__main__':run()
