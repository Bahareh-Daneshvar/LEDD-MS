"""Recompute the follow-up counts from alarm times and rankings."""
from pathlib import Path
import csv, json
from collections import Counter

R=Path(__file__).resolve().parent/'reference'
def table(f):
    with (R/(f+'.csv')).open() as src:
        return list(csv.DictReader(src))
def hit(starts):
    return next((v for v in json.loads(starts) if 26<=v<=28),None)
def both(a,b,r,h):
    return int(set(a[:len(r)])==set(r) and set(b[:len(h)])==set(h))
d={(v['seed'],v['path']):v for v in table('replication')}
f={v['Panel']:v for v in table('recovery')}
x=table('extension')
assert len({(v['seed'],v['case'],v['method']) for v in x})==len(x)==600
for k,names in [('Replication',['mean','scale','pair']),('Weak pair',['weak'])]:
    for m in ['Matched rolling','Roll+Readout']:
        a=Counter()
        for row in x:
            if row['method']!=m: continue
            e=d[row['seed'],row['case']]
            assert e['sha']==row['sha']
            t=hit(row['times_through_28'])
            assert (t is not None)==int(row['window'])
            if row['case']=='hold':
                assert t is None
                a['controls']+=1
            if row['case'] not in names: continue
            b=hit(e['times'])
            r,h=[set(json.loads(row[c])) for c in ['second','union']]
            assert len(r)==2 and len(h)==4 and r<h
            i=0 if b is None else both(json.loads(e['rankings'])[json.loads(e['times']).index(b)],json.loads(e['anchor_order']),r,h)
            j=0 if t is None else both(json.loads(row['recent']),json.loads(row['cumulative']),r,h)
            assert j==int(row['dual'])
            a.update(n=1,led_hit=int(b is not None),other_hit=int(t is not None),led=i,other=j)
            if b is not None and t is not None:
                a.update(common=1,common_led=i,common_other=j)
                if b==t:a.update(same=1,same_led=i,same_other=j)
        assert a['controls']==60 and a['n']==int(f[k]['n'])
        assert a['led']==int(f[k]['LEDD-MS']) and a['other']==int(f[k][m])
        print(k,m,dict(a))
g=table('closure')
assert len(g)==280 and sum(int(v['closed']) for v in g)==262
assert sum(int(v['open_before']) for v in g)==270
assert sum(int(v['blocks'])==2 for v in g)==14
print('Return episodes checked')
