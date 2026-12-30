"""Replay the LEDD-MS and four-block Rolling arms against the locked development inputs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ledd_ms.online_candidate import AlignedMonitor
from ledd_ms.support import at_opening
from .development import development, choose_var_features
from .rolling import rolling, rolled

ROOT = Path(__file__).resolve().parents[1]
INPUTS = {
    'GasSensorArray.csv': '353890809de7f9c3e0ff3185a38dbddbbb87b9d67274eeafcfa4e6c3204217e7',
    'AirQualityUCI.csv': '13277ae5d8581e80b7be09d47c7d3d06fe9b8e957078f2cf6e859f955e62f996',
}


def replay(item, seed, row, feature, anchors):
    x = item.x
    key = seed, item.name
    assert hashlib.sha256(x.tobytes()).hexdigest() == row.loc[key + ('LEDD-MS',)].sha, key
    fast, _ = rolled(rolling(x, seed), 7, len(x[0]))
    assert [int(t) for t, _, _ in fast] == json.loads(row.loc[key + ('Rolling',)].times), key
    m = AlignedMonitor(x[:8], seed=seed)
    sources = []
    alarms = {}
    for t in range(8, len(x)):
        z = m.step(x[t])
        if z['started']:
            d = z['explanation']
            one = d.get('current') or d['shared']
            sources.append(int(one['source'][0]))
            both = at_opening(m, x[t-1], x[t], z)
            pool = both.get('current') or both['shared']
            alarms[t] = one['ranking'], one['supported_features'], pool['supported']
    ref = row.loc[key + ('LEDD-MS',)]
    record = anchors.loc[key]
    assert record.sha == ref.sha and sources == json.loads(record.sources), key
    assert list(alarms) == json.loads(ref.times), (key, list(alarms), ref.times)
    assert item.onsets == json.loads(ref.events)
    for event, b in enumerate(item.onsets, 1):
        saved = feature.loc[key + (event,)]
        assert set(item.targets[event-1]) == set(json.loads(saved.target)), key
        t = next((k for k in alarms if b <= k <= b+2), None)
        order, one, pool = alarms.get(t, ([], [], []))
        assert list(order) == json.loads(saved.cur), (key, t, order, saved.cur)
        assert sorted(one) == sorted(json.loads(saved.R1)), (key, t, one, saved.R1)
        assert sorted(pool) == sorted(json.loads(saved.R2)), (key, t, pool, saved.R2)
        if 'airquality' in item.name and event == 2:
            # Auxiliary injection, recorded separately from the original local target.
            other = choose_var_features(np.vstack(x[:4]), 2, avoid=sum(item.targets, []))
            print('Air Quality', seed, 'local', sorted(item.targets[1]), 'additional', sorted(other), flush=True)


def main():
    if not __debug__:
        raise RuntimeError('Use the standard interpreter with assertions enabled.')
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--all', action='store_true', help='All 14 seeds')
    arg.add_argument('--data', type=Path, help='Include the two semi-real scenarios')
    opt = arg.parse_args()
    if opt.data:
        for name, sha in INPUTS.items():
            path = opt.data / name
            if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
                raise ValueError(f'Input does not match the recorded bytes of {name}')
    row = pd.read_csv(ROOT/'reference/development.csv').set_index(['seed','scenario','method'])
    feature = pd.read_csv(ROOT/'reference/feature_sets.csv').set_index(['seed','scenario','event'])
    anchors = pd.read_csv(ROOT/'reference/references_at_alarms.csv').set_index(['seed','scenario'])
    count = 0
    with threadpool_limits(limits=1):
        for r in range(14 if opt.all else 1):
            seed = 351000 + 37*r
            for item in development(seed, opt.data):
                replay(item, seed, row, feature, anchors)
                count += 1
            print(f'{count} input hashes, LEDD-MS and Rolling alarm paths, and matched LEDD-MS rankings and flags verified.',flush=True)


if __name__ == '__main__':
    main()
