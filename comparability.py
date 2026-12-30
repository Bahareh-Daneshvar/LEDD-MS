"""Recount stored decisions, applying the same onset windows to each method."""
from pathlib import Path
import json, numpy as np, pandas as pd
P=Path(__file__).resolve().parent
R=P/'reference'
def combine(key):return pd.concat([pd.read_csv(R/(p+key+'.csv.gz')) for p in ['t11_','sensitivity_']],ignore_index=True)
s=combine('stream'); markers=pd.read_csv(R/'sensitivity_markers.csv.gz')
assert len(markers.merge(pd.read_csv(R/'t11_markers.csv.gz'),on=['dataset','record','onset']))==len(markers[markers.dataset!='Dam'])
assert not s.duplicated(['dataset','m','record','method']).any()
assert not markers.duplicated(['dataset','record','onset']).any()
def hits(times,windows):
    v=list(times);n=0
    for l,u in windows:
        i=next((j for j,x in enumerate(v) if l<=x<u),None)
        if i is not None:n+=1;v.pop(i)
    return n
out=[]
for (ds,rec),d in s.groupby(['dataset','record']):
    m0={'HAPT':100,'Insects':250,'Dam':25}[ds]
    assert d.groupby('m').method.nunique().eq(4).all()
    z=markers[(markers.dataset==ds)&(markers.record==rec)].sort_values('onset')
    if ds=='HAPT':assert z.code.between(7,12).all()
    for a in d.itertuples():
        m=a.m;times=json.loads(a.times); stop=(8+a.monitored)*m
        assert sorted(set(times))==times and len(times)==a.starts
        if a.method!='ABCD': assert all((t+1)%m==0 for t in times)
        tests=['native','elapsed','wide']
        if ds=='Dam':tests+=['from_zero']
        for k in tests:
            w=[]
            for r in z.itertuples():
                if k=='from_zero' and not r.from_zero:continue
                end=(r.onset//m+3)*m
                if k=='elapsed':end=r.onset+3*m0
                elif k=='wide':end=(r.onset//m+7)*m
                if r.onset>=8*m and end<=stop:w.append((int(r.onset),int(end)))
            out.append((ds,m,rec,a.person,k,a.method,len(w),hits(times,w),a.starts,a.monitored))
v=pd.DataFrame(out,columns='dataset m record person rule method eligible matches starts blocks'.split())
u=v.groupby(['dataset','m','rule','method'])[['eligible','matches','starts']].sum()
u['score']=2*u.matches/(u.eligible+u.starts)
print('Common endpoints. Pooled scores count marker alignment.')
print(u.round(4).to_string())
h=v.query('dataset=="HAPT" and m==100 and rule=="native"')
m=h.groupby(['person','method'])[['eligible','matches','starts']].sum().unstack()
assert len(m)==30 and (m.eligible.nunique(axis=1)==1).all()
i=np.random.default_rng(677042).integers(0,len(m),size=(20000,len(m)))
def f(method):
    return 2*m.matches[method].values[i].sum(1)/(m.eligible[method]+m.starts[method]).values[i].sum(1)
print('HAPT LEDD minus Rolling in pp, 95% paired participant interval',np.quantile(100*(f('LEDD')-f('Rolling')),[.025,.975]).round(2))
d=pd.read_csv(R/'replication_subsets.csv')
assert len(d)==180 and d.hit.sum()==176
z=[]
for a in d.itertuples():
    gt=set(json.loads(a.recent))
    if a.hit: assert a.source+8<=a.t-1 and a.t in (26,27,28)
    for key in ['LED','DF']:
        g=set(json.loads(getattr(a,key+'R2')))
        total=set(json.loads(getattr(a,key+'H2')))
        if not a.hit:assert not g and not total
        z.append([a.path,key,len(gt),len(g),len(g.intersection(gt)),int(g==gt and total==set(json.loads(a.cumulative)))])
y=pd.DataFrame(z,columns='case method targets flagged correct dual'.split())
print('Same alarms, no preset count. Recent feature counts and dual exact recovery')
print(y.groupby(['case','method']).sum())
print(y.groupby('method').sum(numeric_only=True))
x=pd.read_csv(R/'t9_paths.csv.gz').query('panel=="additional" and method in ("Aligned","Rolling2")').copy()
x['kind']=x.context.str[0]
print('Family 0 is Gaussian, 1 is heavy tailed. Recent and cumulative use known set sizes.')
print(x.groupby(['kind','method'])[['hit','recent','net','both']].sum())
gas=pd.read_csv(R/'sensitivity_gas.csv')
print('Gas time horizons, sums of archived counts')
print(gas.groupby(['method','seconds'])[['markers','hits','starts']].sum())
(P/'build').mkdir(exist_ok=True)
u.to_csv(P/'build/clock_sensitivity.csv')
v.to_csv(P/'build/clock_by_record.csv',index=False)
