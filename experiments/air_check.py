"""Audit which Air Quality columns change under the second injection."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .development import (AIRQUALITY_SCENARIO_NAME, CFG, _build_semireal_twoevent,
                          choose_var_features, load_air)
from .suite1 import ROOT, INPUTS


def check(data):
    path = data / 'AirQualityUCI.csv'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == INPUTS[path.name]
    raw = load_air(path)
    assert raw.shape == (8991, 8)
    rows = pd.read_csv(ROOT/'reference/development.csv')
    rows = rows[(rows.scenario==AIRQUALITY_SCENARIO_NAME) & (rows.method=='LEDD-MS')]
    extra = pd.read_csv(ROOT/'reference/air_extra.csv').set_index('seed')
    assert len(rows)==len(extra)==14
    for r in rows.itertuples():
        seed = int(r.seed)+531
        item = _build_semireal_twoevent(AIRQUALITY_SCENARIO_NAME, raw, CFG, seed, 300,
                                         15, 24, 30, weak_global_second=True)
        assert hashlib.sha256(item.x.tobytes()).hexdigest()==r.sha
        # Recreate the unperturbed rows with their original order and no reselection.
        base = raw[np.random.default_rng(seed).choice(len(raw), size=8700, replace=False)]
        base = base.reshape(29,300,8)
        assert np.array_equal(item.x[:15],base[:15])
        other = sorted(choose_var_features(np.vstack(base[:4]),2,avoid=sum(item.targets,[])))
        assert other==json.loads(extra.loc[r.seed,'other'])
        mask = np.abs(item.x[24:27]-base[24:27]) > 1e-8
        changed = np.flatnonzero(mask.any(axis=(0,1))).tolist()
        assert changed==sorted(item.targets[1]+other)
        assert mask[:,:,other].all()
        assert mask[:,:,other].any(axis=2).sum(axis=1).tolist()==json.loads(extra.loc[r.seed,'counts'])
        print(r.seed, 'archived local target', sorted(item.targets[1]), 'additional columns', other)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run without optimisations.')
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('data', type=Path)
    with threadpool_limits(limits=1):
        check(arg.parse_args().data)
