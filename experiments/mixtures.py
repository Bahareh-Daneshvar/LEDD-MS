"""Regenerate multi-cluster paths and check LEDD-MS and two rolling controls."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np
from threadpoolctl import threadpool_limits

from ledd_ms.common import DmaxModel
from ledd_ms.feature_rule import two_readouts
from ledd_ms.online import draw_indices
from ledd_ms.online_candidate import AlignedMonitor
from ledd_ms.readout import Explanation, top_order
from .mixture_streams import CONTEXTS, history, suffix

ROOT = Path(__file__).resolve().parents[1]
METHODS = ('LEDD', 'chronological', 'latest')


def archived():
    with gzip.open(ROOT / 'reference/mixtures.csv.gz', 'rt', encoding='utf8') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6 * 60 * 2 * 3 * 3
    return rows


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def monitor(x, seed):
    model = AlignedMonitor(x[:8], seed=seed)
    records = [model.step(chunk) for chunk in x[8:]]
    alarms = {}
    for z in records:
        if z['started']:
            d = z['explanation']
            alarms[z['t']] = ((d.get('current') or d['shared'])['ranking'],
                              d.get('historical', {}).get('ranking', []))
    return alarms, sum(r['active'] for r in records), None


class Rolling:
    """Eight preceding blocks. Reuse only identical past fits and comparisons."""

    def __init__(self, seed):
        self.seed = seed
        self.models = {}
        self.banks = {}
        self.ranks = {}
        self.initial = None

    def fit(self, x, start):
        key = start, digest(x[start:start + 4])
        if key not in self.models:
            self.models[key] = DmaxModel(np.vstack(x[start:start + 4]), self.seed + start, 0.)
        return self.models[key]

    def compare(self, x, t, order, read=False):
        fit, cal = (t - 8, t - 4) if order == 'chronological' else (t - 4, t - 8)
        key = fit, cal, digest(x[t - 8:t + 1])
        if not read and key in self.ranks:
            return self.ranks[key]
        model = self.fit(x, fit)
        bank = fit, cal, digest(x[t - 8:t])
        if bank not in self.banks:
            rows = np.vstack(x[cal:cal + 4])
            ix = draw_indices(self.seed + fit, len(rows), x.shape[1], 32)
            self.banks[bank] = model.describe(rows[ix])
        q = model.describe(x[t])
        p, tails = model.scores(self.banks[bank], q, 'guard')
        if read:
            return two_readouts(model, x[t], q, tails[0])[1]['order']
        self.ranks[key] = int(round(p[0] * 300))
        return self.ranks[key]

    def cumulative(self, x, t):
        m = self.fit(x, 0)
        if self.initial is None:
            self.initial = Explanation(m, np.vstack(x[4:8]), x.shape[1])
        w = self.initial.score(x[t])
        scores = np.max(w['local_scores'], axis=0)
        for pair in w['pairs']:
            if pair['rank'] <= 7:
                ix = np.isin(m.kept, [pair['i'], pair['j']])
                scores[ix] = np.maximum(scores[ix], pair['score'])
        return top_order(scores, m.kept)

    def run(self, x, order):
        active = on = quiet = 0
        opened = False
        alarms, ranks = {}, []
        for t in range(8, len(x)):
            rank = self.compare(x, t, order)
            ranks.append(rank)
            on = on + 1 if rank <= 7 else 0
            if not opened and on >= 2:
                opened, quiet = True, 0
                alarms[t] = self.compare(x, t, order, read=True), self.cumulative(x, t)
            elif opened:
                quiet = quiet + 1 if rank > 7 else 0
                if quiet >= 2:
                    opened = False
            active += int(opened)
        return alarms, active, ranks


def run_history(context, seed):
    data = history(context, seed)
    rolling = Rolling(seed)
    for gap in (16, 6):
        b = 16 + gap
        for case in ('hold', 'mean', 'relation'):
            tail, recent, total, *_ = suffix(data, context, seed, b, case)
            x = np.vstack([data[0][:b], tail])
            for method in METHODS:
                alarms, active, ranks = (monitor(x, seed) if method == 'LEDD'
                                          else rolling.run(x, method))
                # Only evaluation below uses the onset window and injected targets.
                first = int(any(16 <= t <= 18 for t in alarms))
                match = next((t for t in alarms if b <= t <= b + 2), None)
                dual = 0
                if match is not None and case != 'hold':
                    r, h = alarms[match]
                    dual = int(set(r[:len(recent)]) == set(recent)
                               and set(h[:len(total)]) == set(total))
                hits = first + int(match is not None and case != 'hold')
                yield dict(context=context, seed=seed, case=case, sha=digest(x), gap=gap,
                           method=method, first=first, window=int(match is not None),
                           dual=dual, starts=len(alarms), U=len(alarms) - hits, active=active,
                           n=len(x) - 8, F1=2 * hits / (1 + (case != 'hold') + len(alarms)),
                           times=json.dumps(list(alarms)), ranks=json.dumps(ranks))


def key(r):
    return (r['context'], int(r['seed']), r['case'], int(r['gap']), r['method'])


def summarise(rows):
    print('gap method         paths timely dual unmatched active% mean_F1')
    for gap in (16, 6):
        for method in METHODS:
            a = [r for r in rows if int(r['gap']) == gap and r['method'] == method
                 and r['case'] != 'hold']
            def count(k):
                return sum(int(r[k]) for r in a)
            load = 100 * count('active') / count('n')
            f1 = mean(float(r['F1']) for r in a)
            print(f"{gap:3} {method:14} {len(a):4} {count('window'):6} {count('dual'):4}"
                  f" {count('U'):9} {load:7.2f} {f1:7.4f}")


def main():
    if not __debug__:
        raise RuntimeError('Run with assertions enabled.')
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--summary', action='store_true', help='Aggregate the archive only')
    group.add_argument('--all', action='store_true', help='Recompute all 360 histories')
    group.add_argument('--index', type=int, choices=range(60), metavar='0..59',
                       help='Recompute one index across all six families')
    args = parser.parse_args()
    saved = archived()
    ref = {key(r): r for r in saved}
    assert len(ref) == len(saved)
    if args.summary:
        print('Archived results only. No detector was run.')
        summarise(saved)
        return
    jobs = [(c, 531000 + j * 1000 + i) for j, c in enumerate(CONTEXTS)
            for i in (range(60) if args.all else [args.index or 0])]
    if args.index is None and not args.all:
        jobs = jobs[:1]
    out = ROOT / 'build'
    out.mkdir(exist_ok=True)
    tag = 'all' if args.all else 'sample' if args.index is None else f'index{args.index}'
    rows = []
    with threadpool_limits(limits=1), (out / f'mixtures_{tag}.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=saved[0].keys())
        w.writeheader()
        for n, job in enumerate(jobs, 1):
            for row in run_history(*job):
                original = ref[key(row)]
                for k, v in row.items():
                    if k == 'F1':
                        assert abs(v - float(original[k])) < 1e-12, (key(row), k)
                    elif k in ('times', 'ranks'):
                        assert json.loads(v) == json.loads(original[k]), (key(row), k)
                    else:
                        assert str(v) == original[k], (key(row), k, v, original[k])
                rows.append(row)
                w.writerow(row)
            f.flush()
            print(f'{n}/{len(jobs)} histories verified', *job, flush=True)
    assert len(rows) == 18 * len(jobs)
    summarise(rows)


if __name__ == '__main__':
    main()
