"""Post-hoc observation of active episodes around returns on Suite 1."""
from pathlib import Path
from multiprocessing import Pool
import argparse,hashlib,json
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.development import development
from ledd_ms.online_candidate import AlignedMonitor
from audit import DURATION
ROOT=Path(__file__).resolve().parent
ref=pd.read_csv(ROOT/'reference/development.csv').query('method=="LEDD-MS"').set_index(['scenario','seed'])
def run(job):
    s,folder=job
    a=[]
    with threadpool_limits(limits=1):
        for item in development(s,folder):
            w=DURATION[item.name.removesuffix('_twoevent')]
            if not w:continue
            x=item.x
            r=ref.loc[item.name,s]
            assert hashlib.sha256(x.tobytes()).hexdigest()==r.sha
            m=AlignedMonitor(x[:8],seed=s)
            z={i:m.step(x[i]) for i in range(8,len(x))}
            assert [t for t in z if z[t]['started']]==json.loads(r.times)
            for b in item.onsets:
                e=b+w
                win=list(range(e,min(e+3,len(x))))
                before=int(z[e-1]['active'])
                closes=[i for i in win if z[i-1]['active'] and not z[i]['active']]
                assert not any(z[i]['started'] for i in win)
                a.append(dict(scenario=item.name,seed=s,onset=b,return_at=e,blocks=len(win),open_before=before,closed=int(bool(closes)),close_at=closes[0] if closes else -1,renewed=sum(z[t]['action']=='adopt' for t in win),sha=r.sha))
    return a
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('--workers',type=int,default=1)
    args=p.parse_args()
    with Pool(args.workers) as pool:
        rows=[]
        for j,z in enumerate(pool.imap(run,[(351000+37*r,args.data) for r in range(14)]),1):
            rows+=z;print(j,len(rows),flush=True)
    a=pd.DataFrame(rows)
    print(a[['open_before','closed','renewed']].sum())
    assert len(a)==280
    (ROOT/'build').mkdir(exist_ok=True)
    a.to_csv(ROOT/'build/closure.csv',index=False)
