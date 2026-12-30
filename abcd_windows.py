"""Recount the archived ABCD-PCA emission blocks. No detector training here."""
import json, csv
from statistics import mean
from pathlib import Path
root=Path(__file__).resolve().parent/'reference'
def load(name):
    with (root/name).open() as f:return [json.loads(s) for s in f]
dev=load("suite1_checked.jsonl")
paired=load("rep_checked.jsonl")
main=[x for x in paired if x['case']!='hold']
controls={x['seed']:x for x in paired if x['case']=='hold'}
assert (len(dev),len(main),len(controls))==(168,180,60)
assert all(r['verified'] for r in dev+paired)
with (root/'development.csv').open() as f:
    reference={(x['scenario'],int(x['seed'])):x for x in csv.DictReader(f) if x['method']=='ABCD-PCA'}
for x in dev:
    y=reference[x['case'],x['seed']]
    assert x['sha']==y['sha'] and [a[0] for a in x['alarms']]==json.loads(y['times'])
def score(rows,lag):
    f1=[];hits=[0,0];unmatched=0
    for row in rows:
        first,second=row.get('b',[14,26])
        alarms=row['alarms'] if 'alarms' in row else row['events']
        used=set()
        for col,(a,b) in enumerate([(first,second-1),(second,10**8)]):
            if lag is not None:b=min(a+lag,b)
            match=next((i for i,e in enumerate(alarms) if i not in used and a<=e[0]<=b),None)
            if match is not None:
                hits[col]+=1;used.add(match)
        unmatched+=len(alarms)-len(used)
        f1.append(2*len(used)/(2+len(alarms)))
    return hits,unmatched,round(mean(f1),4)
for name,rows,expected in [('Suite 1',dev,[.1091,.1716,.1716]),('Replication',main,[.3509,.5065,.5630])]:
    for lag,target in zip([2,6,None],expected):
        result=score(rows,lag)
        assert result[2]==target,(name,lag,result)
        print(name,lag if lag is not None else 'before next onset or end',result)
timely=lambda z:any(26<=a[0]<=28 for a in z['events'])
for case in ['mean','scale','pair']:
    group=[a for a in main if a['case']==case and timely(a)]
    print(case,len(group),'exclusive',sum(not timely(controls[a['seed']]) for a in group))
