"""Verify decision-rule ablations and matched versus full-panel counts, using the saved ledgers."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
P=Path(__file__).resolve().parent
R=P/'reference'
def read(n):return pd.read_csv(R/(n+'.csv.gz'),keep_default_na=False)
def exact(order,target):
    v=json.loads(target)
    return bool(v) and set(json.loads(order)[:len(v)])==set(v)
d=read('t9_paths')
for a in d.itertuples():
    first=16 if a.panel.startswith("mix") else 14
    assert (first+a.gap<=a.t<=first+a.gap+2)==a.hit and (first<=a.start and a.start+a.width<=first+a.gap)==a.contained
    assert a.strict==a.both*a.contained
    assert a.both==int(a.t>=0 and exact(a.cur,a.target) and exact(a.hist,a.union)),a
assert d.groupby(['panel','seed','case']).sha.nunique().eq(1).all()
print('Fixed alarms. Non-mixtures')
z=read('t9_same_rule')
print(z.groupby('panel')[['valid','current_twice','historical_twice','same_dual','dual']].sum())
print(z.query('panel=="replica"').groupby('kind')[['valid','same_dual','dual']].sum())
l=read('t9_local')
print('Fixed alarms. Mixtures')
print(l.groupby(['gap','case'])[['valid','R_only','H_only','same_dual','joint','joint_region']].sum())
print('Own alarms')
print(d.groupby(['panel','method'])[['hit','both','strict']].sum())
print(d.groupby(['panel','case','method']).both.sum().unstack())
print(d.query('panel=="additional"').groupby(['context','method']).both.sum().unstack())
a=read('t9_readout')
b=d.query('method=="Rolling2" and hit==1 and panel in ("mix6","mix16")')
v=a.merge(b,on=['seed','case','gap','sha'],validate='one_to_one')
assert len(v)==len(a)==len(b) and (v.time==v.t).all()
print('Rolling with two component readouts on mixtures')
print(a.groupby(['gap','case']).roll_c_c.agg(['size','sum']))
c=pd.read_csv(R/'extension.csv').query('method=="Roll+Readout" and case!="hold"')
print(c.groupby('case').dual.sum())
e=pd.read_csv(R/'extra_readout.csv')
v=e.merge(d.query('panel=="additional" and method=="RollingH"'),on=['sha','seed','t'],suffixes=('_calc','_original'),validate='one_to_one')
assert len(v)==len(e)==120
for r in v.itertuples():
    assert int(exact(r.cur_calc,r.target) and exact(r.hist_calc,r.union))==r.both_calc
print('Additional families',len(v),sum(v.t>=0),v.both_calc.sum())
for label,x in d.groupby('panel'):
    w=x.pivot(index=['context','seed','case'],columns='method',values='both')
    rng=np.random.default_rng(1912026)
    v=(w.Aligned-w.Rolling2).groupby(['context','seed']).mean()
    bs=np.zeros(20000)
    for _,h in v.groupby('context'):
        bs+=h.to_numpy()[rng.integers(0,len(h),(20000,len(h)))].sum(axis=1)
    print(label,'pp and 95% limits',round(100*v.mean(),3),np.round(100*np.quantile(bs/len(v),[.025,.975]),3))
for gap in (16,6):
    v=d[d.panel=='mix'+str(gap)].pivot(index=['context','seed','case'],columns='method',values='both')
    rng=np.random.default_rng(1912026)
    u=(v.Aligned-v.Rolling2).unstack()
    assert u.shape==(360,2)
    boot=np.zeros((20000,2))
    for key,block in u.groupby(level=0):
        assert len(block)==60
        boot+=block.to_numpy()[rng.integers(0,60,(20000,60))].sum(axis=1)
    print(gap,u.columns.tolist(),'delta and percentile limits in pp')
    print((100*u.mean()).round(2).to_dict(),np.round(100*np.quantile(boot/360,[.025,.975],axis=0),3))
    print('Combined',np.round(100*np.quantile(boot.sum(axis=1)/720,[.025,.975]),3))
q=pd.read_csv(R/'gap_audit.csv')
g=q.query('gap==6 and case!="hold"')
assert len(g)==720 and (g.prev_open==1).all() and (g.plus0_active==1).all() and not g.window.any()
print('Short-gap renewal times',g.updates.value_counts().to_dict())
print('Early renewal ranks',g[g.updates=='[23]'][['plus1_rank','plus2_rank']].values.tolist())
print('Long-gap prior open, timely, dual',q.query('gap==16 and case!="hold"')[['prev_open','window','dual']].sum().tolist())
x=read('t9_provisional')
print('Provisional check only')
print(x.groupby('case').agg(n=('seed','size'),alerts=('window','sum'),dual=('dual','sum')))
assert len(x)==1080 and (x.dual*x.local_clean).sum()==244
print('Table 10')
events=pd.read_csv(R/'development.csv').query('method=="LEDD-MS"').set_index(['scenario','seed'])
y=read('t10_results')
res=[]
for r in y.itertuples():
    ts=json.loads(r.times)
    assert len(ts)==r.starts and r.repeat==int(len(ts)>=2)
    if r.panel=='null':continue
    if r.panel=='rep': ev=[14,26]
    else:
        j=events.loc[r.scenario,r.seed]
        ev=json.loads(j.events)
        assert j.sha==r.sha
    assert ev[0]+2<ev[1]
    h=[int(any(k<=t<=k+2 for t in ts)) for k in ev]
    f=2*sum(h)/(len(ts)+2)
    assert sum(h)==r.tp and abs(f-float(r.F1))<1e-8
    res.append([r.panel,r.method,r.scenario,h[1],f])
w=pd.DataFrame(res,columns='panel method scenario second f'.split())
rep=w.query('panel=="rep"')
out=w.groupby(['method','panel']).f.mean().unstack().join(rep.groupby(['method','scenario']).second.sum().unstack()).join(y.query('panel=="null"').groupby('method')[['starts','repeat','active']].sum())
out['second']=out[['mean','scale','pair']].sum(axis=1)
print(out.round(4).to_string())
print(pd.read_csv(R/'cutoffs.csv').merge(read('t10_cutoffs'),on=['J','starts']).round(4).to_string(index=False))
(P/'build').mkdir(exist_ok=True)
out.to_csv(P/'build/ablation_results.csv')
print('Same views and readouts, earlier fit')
h=read('t9_matched').query('case!="hold"')
p=h[h.method=='LEDD'].merge(q,on=['gap','seed','case','sha'],validate='one_to_one')
assert len(p)==1440 and (p.dual_x==p.dual_y).all()
print(h.groupby(['gap','method'])[['first','window','dual','U','active','n']].sum())
k=h.query('gap==16 and seed%1000>=5')
print('Excluding pilot')
print(k.groupby(['context','method']).dual.sum().unstack())
print(k.groupby('method').dual.agg(['size','sum']))
for name in ['balanced','local']:
    l=read('evidence_'+name).query('case!="hold"').copy()
    for suffix in ['1','2','S']:
        l[suffix]=[int(x['hit'] and all(set(json.loads(x[key+suffix]))==set(json.loads(x[target])) for key,target in [('R','target'),('H','union')])) for _,x in l.iterrows()]
    print(name,len(l),l[['hit','1','2','S']].sum().to_dict())
    print(l.groupby('case')[['hit','1','2','S']].sum())
print(read('evidence_post_adoption').groupby('mode')[['all_blocks','all_starts','any_after','repeat_after']].sum())
v=q[q.gap==6]
assert len(v)==1080 and (v.pre_rank==1).all() and (v.plus0_rank==1).all()
print('Rank 1 immediately before and at second onset, including controls',len(v))
print('Primary and matched rolling by change type')
print(h.groupby(['gap','case','method'])[['window','dual']].sum())
