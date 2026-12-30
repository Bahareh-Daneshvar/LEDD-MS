"""Replay the primary monitor only, saving block states across both mixture gaps."""
import argparse,hashlib,json,time
from pathlib import Path
from copy import deepcopy
from multiprocessing import Pool
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
from experiments.mixture_streams import CONTEXTS,history,suffix
from ledd_ms.online_candidate import AlignedMonitor
ROOT=Path(__file__).resolve().parent
A=pd.read_csv(ROOT/'reference/mixtures.csv.gz').query('method=="LEDD"').set_index(['gap','seed','case'])
def one(job):
    j,index=job;seed=531000+j*1000+index;ctx=CONTEXTS[j]
    data=history(ctx,seed);h=data[0];rows=[]
    with threadpool_limits(limits=1):
        m=AlignedMonitor(h[:8],seed=seed)
        prefix=[]
        for gap in [6,16]:
            b=16+gap
            for t in range(8+len(prefix),b):prefix.append(m.step(h[t]))
            for kind in ['hold','mean','relation']:
                a=deepcopy(m);y,r,u,*_=suffix(data,ctx,seed,b,kind)
                sha=hashlib.sha256(np.vstack([h[:b],y]).tobytes()).hexdigest()
                z=prefix+[a.step(v) for v in y]
                ts=[i['t'] for i in z if i['started']]
                updates=[i['t'] for i in z if i['action']=='adopt']
                hit=next((i for i in z[-3:] if i['started']),None)
                rc=hc=0
                if hit and kind!='hold':
                    d=hit['explanation']
                    rc=int(set((d.get('current') or d['shared'])['ranking'][:len(r)])==set(r))
                    hc=int(set(d.get('historical',{}).get('ranking',[])[:len(u)])==set(u))
                ref=A.loc[gap,seed,kind]
                assert sha==ref.sha and json.loads(ref.times)==ts and ref.window==int(hit is not None)
                assert sum(v['active'] for v in z)==ref.active and ref.dual==rc*hc
                row=dict(seed=seed,context=ctx,gap=gap,case=kind,starts=json.dumps(ts),updates=json.dumps(updates),
                  first=int(any(16<=v<=18 for v in ts)),prev_open=int(z[-4]['active']),window=int(hit is not None),recent=rc,historical=hc,dual=rc*hc,sha=sha)
                for i,v in enumerate(z[-4:]):
                    tag='pre' if i==0 else 'plus'+str(i-1)
                    row[tag+'_rank']=int(round(v['full']*300)) if v['full'] is not None else 300
                    row[tag+'_active']=int(v['active']);row[tag+'_action']=v['action'] or 'none'
                    row[tag+'_source']=v['source'][0]
                rows.append(row)
    return rows
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=1);n=p.parse_args().workers
    out=ROOT/'build';out.mkdir(exist_ok=True);tic=time.monotonic();R=[]
    with Pool(n) as pool:
        for i,z in enumerate(pool.imap(one,[(j,k) for k in range(60) for j in range(6)]),1):
            R+=z
            if i==1 or i%30==0:
                print(i,round(time.monotonic()-tic,1),flush=True)
                pd.DataFrame(R).to_csv(out/'gap_audit.csv',index=False)
    d=pd.DataFrame(R)
    print(d.groupby(['gap','case'])[['first','prev_open','window','dual']].sum())
