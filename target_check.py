"""Audit archived and enlarged annotations. Hold each method's rankings and alarm times fixed."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
from audit import scores
ROOT=Path(__file__).resolve().parent
def read(name):return pd.read_csv(ROOT/'reference'/(name+'.csv')).fillna('[]')
def summary():
    key=['scenario','seed','event']
    a=read('feature_sets').merge(read('explainers'),on=key,validate='1:1').merge(read('other_rankings'),on=key,validate='1:1')
    if (ROOT/'reference/external.csv').exists():
        a=a.merge(read('external')[key+['FSD','RF','ET']],how='left',on=key,validate='1:1').fillna('[]')
        assert len(a)==336 and (a.FSD!='[]').sum()==324
    keys=[m for m in ['cur','Rolling','KS-W','CorrMax','ABCD','Shapley','LIME','SumEdge','Equal','FSD','RF','ET'] if m in a]
    ext=read('air_extra').set_index('seed')
    results=[]
    for mode in ['archive','all']:
        for row in a.to_dict('records'):
            targets=set(json.loads(row['target']))
            if mode=='all' and row['scenario'].startswith('airquality') and row['event']==2:
                targets.update(json.loads(ext.loc[row['seed'],'other']))
                assert len(targets)==6
            result={k:row[k] for k in key}
            result.update(mode=mode,eligible=len(targets))
            for m in keys:
                order=json.loads(row[m])
                exact,ap=scores(order,targets)
                result.update({m:exact,m+'_ap':ap,m+'_hit':int(len(order)>0)})
            for m in ['R1','R2']:
                pred=set(json.loads(row[m]))
                result.update({m:int(pred==targets),m+'_tp':len(pred&targets),m+'_n':len(pred)})
            results.append(result)
    df=pd.DataFrame(results)
    for mode,g in df.groupby('mode',sort=False):
        print(mode,'method, n matched, exact, iAP, mean AP at matches, Air Quality exact')
        for m in keys:
            print(m,int(g[m+'_hit'].sum()),int(g[m].sum()),round(g[m+'_ap'].mean(),6),round(g[m+'_ap'].sum()/g[m+'_hit'].sum(),6),g[g.scenario.str.startswith('airquality')][m].sum())
        print('order',g.groupby('event')['cur'].sum().values,'features',g.eligible.sum())
        print('one/pool',*[g[[m,m+'_tp',m+'_n']].sum().values for m in ['R1','R2']])
        gg=g[g.cur_hit==1]
        print('flag / no flag',gg.groupby(gg.R1_n>0)['cur_ap'].mean())
        diff=(g.R2-g.R1).groupby(g.scenario).mean().values
        ii=np.random.default_rng(20261229).integers(0,len(diff),size=(20000,len(diff)))
        print('pool minus one (pp)',100*diff.mean(),np.quantile(100*diff[ii].mean(1),[.025,.975]))
    (ROOT/'build').mkdir(exist_ok=True)
    df.to_csv(ROOT/'build/target_scores.csv',index=False)
if __name__=='__main__':summary()
