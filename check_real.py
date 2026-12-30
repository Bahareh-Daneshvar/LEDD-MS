"""Rescore chronological alarm ledgers. No sensor records or detector refitting required."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
P=Path(__file__).resolve().parent
def read(n): return pd.read_csv(P/'reference'/('t11_'+n+'.csv.gz'))
S,T,B=map(read,('stream','trace','markers'))
rows=[]; detail=[]
def match(times,windows):
    i=0;res=[]
    for l,r in windows:
        while i<len(times) and times[i]<l:i+=1
        if i<len(times) and times[i]<r:
            res.append(times[i]);i+=1
        else:res.append(-1)
    return res
for (ds,m,rec),g in S.groupby(['dataset','m','record']):
    t=T.query('dataset==@ds and m==@m and record==@rec').sort_values('t').set_index('t')
    M=int(g.monitored.iloc[0])
    assert list(t.index)==list(range(8,8+M))
    state=on=off=0
    for block,a in t.iterrows():
        if a.action=='adopt': state=on=off=0
        on=on+1 if a['rank']<=7 else 0
        off=0 if on else off+1
        start=not state and on>=2
        state=int(start or (state and off<2))
        assert start==a.new and state==a.active,(ds,m,rec,block)
    w=[(int(x),int(x//m+3)*m) for x in sorted(B.query('dataset==@ds and record==@rec').onset) if x>=8*m and x//m+3<=8+M]
    offsets=np.random.default_rng(677000+m*100+rec).integers(1,M,999)
    roll=match(json.loads(g[g.method=="Rolling"].iloc[0].times),w)
    for a in g.itertuples():
        times=json.loads(a.times)
        assert times==sorted(set(times)) and len(times)==a.starts
        hits=match(times,w)
        if a.method=='LEDD':
            assert times==[(i+1)*m-1 for i in t.index[t.new==1]] and a.active==t.active.sum()
            for (l,r),h,rs in zip(w,hits,roll):
                b=l//m; q=t.loc[b:b+2];prev=t.loc[b-1] if b>8 else None
                same=q.origin.eq(prev.origin if b>8 else 0)
                detail.append(dict(dataset=ds,m=m,record=rec,person=a.person,onset=l,t=b,hit=int(h>=0),matched_row=h,rolling_hit=int(rs>=0),pre=int(prev.active if b>8 else 0),active=q.active.sum(),same=same.sum(),rank1=q['rank'].eq(1).sum(),same_rank1=(same & q['rank'].eq(1)).sum(),adopt=q.action.eq('adopt').sum(),reject=q.action.eq('reject').sum()))
        shifted=0
        for of,n in zip(*np.unique(offsets,return_counts=True)):
            ts=sorted(8*m+(i-8*m+m*of)%(M*m) for i in times)
            shifted+=n*sum(v>=0 for v in match(ts,w))
        rows.append([ds,m,a.method,len(w),sum(v>=0 for v in hits),len(times),a.active,M,shifted/999])
u=pd.DataFrame(rows,columns='dataset m method events matches starts active blocks shifted'.split()).groupby(['dataset','m','method']).sum(min_count=1)
u['pct']=100*u.active/u.blocks
u['pooled_F1']=2*u.matches/(u.events+u.starts)
print(u.round(4).to_string())
d=pd.DataFrame(detail)
print(d.groupby(['dataset','m','pre','hit']).size().unstack(fill_value=0))
print(d.query('dataset=="Insects" and m==250').to_string(index=False))
z=d.query('dataset=="HAPT" and pre==1 and hit==0')
print('Open misses',len(z),'all 3 active',sum(z.active==3),'all 3 rank one',sum(z.rank1==3),'all 3 same rank one',sum(z.same_rank1==3))
print(z.sum(numeric_only=True).to_dict())
ex=read('example').sort_values('t')
assert np.isclose(ex.W1_R_Q.diff().iloc[-1],ex.data_part.iloc[-1]+ex.reference_part.iloc[-1])
print('HAPT example',ex.iloc[-1][['data_part','reference_part','observed_change']].to_dict())
c=read('cap').query('m==250')
assert c.starts_at.nunique()==1 and c.hits_at.nunique()==1
print('Pair cap check, m=250',c[['cap','D_enabled_blocks','hits','starts']].to_dict('records'))
(P/'build').mkdir(exist_ok=True)
d.to_csv(P/'build/window_details.csv',index=False)
u.to_csv(P/'build/timing.csv')

hap=d.query('dataset=="HAPT"')
print('Same HAPT markers split by LEDD-MS state on the preceding block')
print(hap.groupby('pre')[['hit','rolling_hit']].sum())
print(hap.groupby(['pre','hit','rolling_hit']).size())
# These two methods are available here only as published table counts.
# Never treat them as event records or as independent detector runs.
aggregates=[('HAPT',100,'Rolling MMD',287,504,358),('HAPT',100,'NEWMA',63,203,358),
            ('Insects',250,'Rolling MMD',3,9,5),('Insects',250,'NEWMA',1,7,5)]
summ=u.reset_index().query('(dataset=="HAPT" and m==100) or (dataset=="Insects" and m==250)')[['dataset','m','method','matches','starts','events']].copy()
summ['source']='timing ledger'
combined=pd.concat([summ,pd.DataFrame(aggregates,columns=summ.columns[:-1]).assign(source='aggregate counts')])
combined['precision']=combined.matches/combined.starts
combined['recall']=combined.matches/combined.events
combined['F1']=2*combined.matches/(combined.starts+combined.events)
combined=combined.sort_values(['dataset','F1'],ascending=[True,False])
print(combined.round(4).to_string(index=False))
combined.to_csv(P/'build/pooled_scores.csv',index=False)
post=read('posture')
v=hap[hap.hit==1].merge(post,on=['record','onset'],validate='one_to_one')
assert len(v)==206 and (v.matched_row//100==v.t_y).all()
clean=v[v.clean_R==1]
print('Matched HAPT markers with eight blocks in preceding posture and differing first ranks',
      len(clean),sum(json.loads(a.ranking)[0]!=json.loads(a.historical)[0] for a in clean.itertuples()))
