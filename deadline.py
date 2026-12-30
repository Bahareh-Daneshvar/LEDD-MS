"""Post-hoc gap-six deadline check. Preserve original paths through b+2 and extend to b+6."""
from pathlib import Path
from copy import deepcopy
from multiprocessing import Pool
import argparse,time,json
import numpy as np, pandas as pd
from threadpoolctl import threadpool_limits
from experiments.mixtures import Rolling, digest
from experiments.mixture_streams import CONTEXTS, history, suffix
from ledd_ms.online_candidate import AlignedMonitor
P=Path(__file__).resolve().parent
A=pd.read_csv(P/'reference/t9_matched.csv.gz').query('gap==6').set_index(['seed','case','method'])
def path(job):
    ctxid,r=job
    seed=531000+1000*ctxid+r
    ctx=CONTEXTS[ctxid]
    data=history(ctx,seed)
    a=AlignedMonitor(data[0][:8],seed=seed)
    pre=[a.step(c) for c in data[0][8:22]]
    roll=Rolling(seed)
    rows=[]
    for case in ('hold','mean','relation'):
        tail,gt,allgt,*_=suffix(data,ctx,seed,22,case)
        # Use the same masked transformation, on the next draws of the same history.
        x=np.concatenate([data[0][:22],tail,suffix(data,ctx,seed,25,case)[0],
                          suffix(data,ctx,seed,28,case)[0][:1]])
        assert len(x)==29
        for method in ('LEDD','chronological'):
            old=A.loc[seed,case,method]
            assert digest(x[:25])==old.sha
            if method=='LEDD':
                m=deepcopy(a)
                logs=pre+[m.step(c) for c in x[22:]]
                ts=[z['t'] for z in logs if z['started']]
                state=[int(z['active']) for z in logs]
                regs=[z['t'] for z in logs if z['action']=='adopt']
            else:
                # The old block ranks suffice to replay the unchanged episode state.
                rs=json.loads(old.ranks)
                assert len(rs)==17
                rs+= [roll.compare(x,t,method) for t in range(25,29)]
                opened=on=off=0
                ts=[];state=[];regs=[]
                for t,rank in enumerate(rs,8):
                    on=on+1 if rank<=7 else 0
                    off=off+1 if rank>7 else 0
                    if not opened and on>=2:opened=1;ts.append(t)
                    elif opened and off>=2:opened=0
                    state.append(opened)
            assert [t for t in ts if t<=24]==json.loads(old.times) and sum(state[:17])==old.active
            t=next((j for j in ts if j>=22),-1)
            current=hist=[]
            if case!='hold' and t>=0:
                if method=='LEDD':
                    z=logs[t-8]['explanation']
                    current=(z.get('current') or z['shared'])['ranking']
                    hist=z.get('historical',{}).get('ranking',[])
                else:
                    current=roll.compare(x,t,method,read=True)
                    hist=roll.cumulative(x,t)
            exact=int(bool(gt) and set(current[:len(gt)])==set(gt) and set(hist[:len(allgt)])==set(allgt))
            assert int(22<=t<=24)==old.window and int(exact and t<=24)==old.dual
            rows.append(dict(context=ctx,seed=seed,case=case,method=method,sha=digest(x),t=t,dual=exact,active=sum(state),starts=len(ts),
                first=old['first'],renewals=json.dumps(regs),times=json.dumps(ts),recent=json.dumps(list(map(int,current))),cumulative=json.dumps(list(map(int,hist))),target=json.dumps(gt),union=json.dumps(allgt)))
    return rows
def summary(d):
    assert len(d)==2160 and d.groupby(['seed','case']).sha.nunique().eq(1).all()
    assert not d.duplicated(['seed','case','method']).any()
    for a in d.itertuples():
        v=json.loads(a.times)
        assert a.t==next((y for y in v if y>=22),-1)
        assert [y for y in v if y<=24]==json.loads(A.loc[a.seed,a.case,a.method].times)
        assert a.first==int(any(16<=t<=18 for t in v))
        assert a.dual==int(a.t>=0 and a.case!='hold' and all(set(json.loads(r)[:len(json.loads(t))])==set(json.loads(t)) for r,t in [(a.recent,a.target),(a.cumulative,a.union)]))
    for stop in [24,28]:
        f=d.copy()
        f['hit']=f.t.between(22,stop).astype(int)
        f['dual']=f.dual*f.hit
        f['n']=f.times.map(lambda v:sum(t<=stop for t in json.loads(v)))
        hold=f[f.case=='hold'][['seed','method','hit']].rename(columns={'hit':'control'})
        print('Last block',stop,'control histories with a start',hold.groupby('method').control.sum().to_dict())
        g=f[f.case!='hold'].merge(hold,on=['seed','method'],validate='many_to_one')
        g['exclusive']=g.hit*(1-g.control)
        g['exclusive_exact']=g.dual*(1-g.control)
        g['U']=g.n-g['first']-g.hit
        print(g.groupby('method')[['hit','exclusive','dual','exclusive_exact','n','U']].sum().to_string())
        print(g.groupby(['method','case'])[['hit','dual']].sum())
        if stop==28:
            print('Active counts out of 15120',g.groupby('method').active.sum().to_dict())
            print(g.groupby(['method','t']).size().unstack(fill_value=0))
def run():
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=1); p.add_argument('--summary',action='store_true')
    args=p.parse_args()
    if args.summary:
        summary(pd.read_csv(P/'reference/deadline.csv.gz'))
        return
    B=P/'build'; B.mkdir(exist_ok=True)
    tasks=[(c,i) for i in range(60) for c in range(6)]
    start=time.monotonic(); results=[]
    with threadpool_limits(limits=1),Pool(args.workers) as pool:
        for i,rows in enumerate(pool.imap(path,tasks),1):
            results.extend(rows)
            if i==1 or i%24==0:
                pd.DataFrame(results).to_csv(B/'deadline.csv.gz',index=False)
                print(i,round(time.monotonic()-start,2),flush=True)
    summary(pd.DataFrame(results))
if __name__=='__main__': run()
