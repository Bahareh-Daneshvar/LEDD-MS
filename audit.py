"""Recount selected archived metrics. Run from the package with Python 3.12."""
import csv
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent / "reference"
# Length of each intervention. A zero denotes a direct switch with no
# intervening baseline. Check the generator itself for the actual windows.
DURATION = {
    "icd3_local_mean": 3, "icd3_local_cov": 4,
    "synth_highdim_sparse": 4, "synth_dependency_only": 3,
    "synth_cluster_local_corr": 5, "synth_small_cluster_imbalance": 4,
    "synth_recurrent_local": 3, "synth_mixed_local_global": 0,
    "synth_heavytail_local": 0, "gradual_clustered_gaussian": 7,
    "gas_sensor16_balanced": 3, "airquality_sensor_localized": 3,
}


def read(name):
    with (ROOT/name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def timings():
    by_method = defaultdict(list)
    for r in read("development.csv"):
        times = json.loads(r["times"])
        n = len(times)
        events = json.loads(r["events"])
        # A start can be matched only once. No return window overlaps an onset window.
        for b in events:
            match = next((t for t in times if b <= t <= b+2), None)
            if match is not None:
                times.remove(match)
        hits, u = n-len(times), len(times)
        w = DURATION[r["scenario"].removesuffix("_twoevent")]
        returns = [b+w for b in events] if w else []
        last = 7 + int(r["n"])
        for b in returns:
            assert all(abs(b-a) > 2 for a in events)
        near = [t for t in times if any(b <= t <= min(last, b+2) for b in returns)]
        # A post-hoc sensitivity discards unmatched starts in those windows.
        # The onset count and the original matches are unchanged.
        by_method[r["method"]].append((hits,u,len(near),2*hits/(2+n),2*hits/(2+n-len(near))))
    print("Development alarms | method, paths, hits, U, U near returns, primary F1, masked-window F1")
    for k, rows in sorted(by_method.items()):
        hit, u, near, main, alt = zip(*rows)
        assert len(rows)==168
        print(k, len(rows), sum(hit), sum(u), sum(near), round(mean(main),6), round(mean(alt),6))


def scores(order, goal):
    hits = 0
    ap = 0.
    for i,j in enumerate(order,1):
        if j in goal:
            hits += 1
            ap += hits/i
    return int(set(order[:len(goal)]) == goal), ap/len(goal)


def features():
    def key(r):
        return r["scenario"], r["seed"], r["event"]
    extra = {r['seed']: set(json.loads(r['other'])) for r in read("air_extra.csv")}
    comp = {key(r):r for r in read("explainers.csv")}
    assert len(comp)==336 and len(extra)==14
    print("Matched alarm rankings | panel, targets, matches, LEDD-MS, Shapley, LIME, LEDD-MS iAP")
    for mode in ("archived", "expanded", "excluding_Air"):
        out, flags, air = [], [], []
        for r in read("feature_sets.csv"):
            aq = r['scenario'].startswith('airquality_')
            if mode=='excluding_Air' and aq:
                continue
            truth = set(json.loads(r['target']))
            if aq and mode=='expanded' and r['event']=='2':
                truth |= extra[r['seed']]
            order = json.loads(r["cur"])
            exact, ap = scores(order,truth)
            posthoc = [scores(json.loads(comp[key(r)][col] or '[]'), truth)[0]
                       for col in ("Shapley","LIME")]
            out.append([bool(order), exact, *posthoc, ap])
            if aq:
                air.append(exact)
            row = [len(truth)]
            for method in ("R1","R2"):
                pred = set(json.loads(r[method]))
                row.extend([int(pred==truth),len(pred & truth),len(pred)])
            flags.append(row)
        hit, led, shap, lime, ap = zip(*out)
        print(mode,len(out),sum(hit),sum(led),sum(shap),sum(lime),round(mean(ap),6))
        if air:
            print("   Air Quality exact",sum(air),"of",len(air))
        print("   Features, One exact/TP/predicted, Pool exact/TP/predicted",*map(sum,zip(*flags)))


def mixtures():
    with gzip.open(ROOT/"mixtures.csv.gz","rt",encoding="utf8") as f:
        data = list(csv.DictReader(f))
    groups = defaultdict(dict)
    for r in data:
        if r['case']!='hold' and r['gap']=='16':
            idx = (r['context'],int(r['seed']),r['case'],r['sha'])
            groups[idx][r['method']] = tuple(int(r[c]) for c in ['window','dual'])
    assert len(groups)==720
    comparison = defaultdict(list)
    for k,r in groups.items():
        (a,x),(b,y)=r['LEDD'],r['chronological']
        comparison[a,b].append((x,y))
    print("Timely pair | n, LEDD-MS dual, earlier-fit rolling dual")
    for k,v in sorted(comparison.items()):
        print(k,len(v),*map(sum,zip(*v)))
    for m in ['LEDD','chronological']:
        off = [r[m][1] for (_,seed,_,_),r in groups.items() if seed%1000>=5]
        assert len(off)==660
        print(m,"excluding pilot",sum(off),"of",len(off))


if __name__=="__main__":
    timings()
    features()
    mixtures()
