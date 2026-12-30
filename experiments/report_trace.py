"""Read-only checks of the Figure 2 reports and the non-global ranking weights."""
import csv, json, math
from .figure2 import ROOT, BUILD, replicate, threadpool_limits

def main():
    data=json.loads((BUILD/'replay.json').read_text())
    from ledd_ms.monitor import MaxDual
    from ledd_ms.feature_rule import two_readouts
    seed, paths, _, _=replicate(0,2)
    series=data['series']['pair']
    model=MaxDual(paths['pair'][:8],seed=seed)
    counts=[]
    for i,chunk in enumerate(paths['pair'][8:],8):
        z=model.step(chunk)
        a=series[i]
        assert bool(z['started'])==a['started']
        assert round(z['full']*300)==a['R']['J']
        if not z['started']:continue
        _, query, tails = model._score(model.R,chunk)
        native,r=two_readouts(model.R[1],chunk,query,tails)
        assert native['order']==z['R']['order']
        label='shared' if i==15 else 'current'
        assert a['explanation'][label]['ranking']==r['order']
        assert z['R']['K']==1
        m,d=[-math.log(a['R']['channels'][v]['tail']) for v in 'MD']
        assert abs(m/(m+d)-r['weights'][0])<1e-10 and abs(d/(m+d)-r['weights'][1])<1e-10
        assert abs(r['weights'][2])<1e-10
        scores=dict(zip(r['variable_columns'],r['feature_scores']))
        for rank,j in enumerate(r['order'],1):
            counts.append(dict(block=i,rank=rank,feature=j,score=scores[j],w_M=r['weights'][0],w_D=r['weights'][1],w_V=r['weights'][2],One=int(j in a['explanation'][label]['supported_features']),Pool=int(j in a['pool'][label])))
        print(i, r['weights'], r['order'])
    assert len(counts)==20
    with (BUILD/'recent_scores.csv').open('w', newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(counts[0]));out.writeheader();out.writerows(counts)
    records=list(csv.DictReader((ROOT/'reference/blocks.csv').open()))
    assert len(records)==114
    for r in records:
        a=data['series'][r['path']][int(r['t'])]
        assert a['state']==r['state']
        for k in ['mean6','mean9','corr28']:assert math.isclose(a[k],float(r[k]),abs_tol=1e-10)
        if int(r['t'])<8:continue
        for view in 'RH':
            assert int(r[view+'_rank'])==a[view]['J']
            for key,ch in a[view]['channels'].items():
                for field in ('raw','tail'):
                    saved=r[view+'_'+key+'_'+field]
                    assert (ch[field] is None and not saved) or math.isclose(ch[field],float(saved),abs_tol=1e-10)
    print("Checked all 114 records including view scores, tails and ranks.")

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
