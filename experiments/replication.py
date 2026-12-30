"""Replay the controlled paired study. Compare outputs only after streaming ends."""
import argparse
import csv
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from statistics import mean
from time import monotonic

import numpy as np
from threadpoolctl import threadpool_limits

from ledd_ms.online_candidate import AlignedMonitor
from .streams import replicate
from ledd_ms.support import at_opening

ROOT = Path(__file__).resolve().parents[1]
CASES = ("natural", "hold", "mean", "scale", "pair", "weak")


def ap(order, target):
    target = set(target)
    hits = 0
    score = 0
    for n, item in enumerate(order, 1):
        if item in target:
            hits += 1
            score += hits / n
    return score / len(target)


def matched(times, onset):
    return next((t for t in times if onset <= t <= onset + 2), None)


def run_history(family, index, reference, subsets):
    seed, streams, first, second = replicate(family, index)
    # Identical input prefixes have identical states. Each branch gets a deep copy.
    base = AlignedMonitor(streams["natural"][:8], seed=seed)
    prefix = [base.step(block) for block in streams["natural"][8:14]]
    shifted = deepcopy(base)
    common = prefix + [shifted.step(block) for block in streams["hold"][14:26]]
    rows = {}
    for key in CASES:
        x = streams[key]
        stop, saved, events = (14, base, prefix) if key == "natural" else (26, shifted, common)
        assert np.array_equal(x[:stop], streams["hold"][:stop])
        model = deepcopy(saved)
        output = list(events)
        pooled = {}
        for t in range(stop, len(x)):
            info = model.step(x[t])
            output.append(info)
            if info['started'] and key in ('mean', 'scale', 'pair'):
                pooled[t] = at_opening(model, x[t-1], x[t], info)
        starts = {r["t"]: r["explanation"] for r in output if r["started"]}
        recent = {t: (v.get("current") or v["shared"])["ranking"] for t, v in starts.items()}
        updates = [r["t"] for r in output if r["action"] == "adopt"]
        active = sum(r["active"] for r in output)
        # Evaluation only. No labels or archival decisions enter the detector.
        ref = reference[seed, key]
        assert hashlib.sha256(x.tobytes()).hexdigest() == ref["sha"], (seed, key, "samples")
        assert list(starts) == json.loads(ref["times"]), (seed, key, "starts")
        assert list(recent.values()) == json.loads(ref["rankings"]), (seed, key, "ranking")
        assert updates == json.loads(ref["adopt"]), (seed, key, "renewals")
        assert active == int(ref["active"]), (seed, key, "active")
        if key in ("hold", "natural"):
            rows[key] = {"times": list(starts)}
            continue
        a = matched(starts, 14)
        b = matched(starts, 26)
        hold = matched(rows["hold"]["times"], 26)
        hits = int(a is not None) + int(b is not None)
        old = starts[b].get("historical", {}).get("ranking", []) if b is not None else []
        assert old == json.loads(ref["anchor_order"]), (seed, key, "historical ranking")
        current = set(recent.get(b, [])[:len(second)]) == set(second)
        target = set(first + second)
        if key in ('mean', 'scale', 'pair'):
            saved_sets = subsets[seed, key]
            assert ref['sha'] == saved_sets['sha']
            assert set(second) == set(json.loads(saved_sets['recent']))
            assert target == set(json.loads(saved_sets['cumulative']))
            assert (b if b is not None else -1) == int(saved_sets['t'])
            if b is not None:
                result = pooled[b]
                assert result['current']['source'][0] == int(saved_sets['source'])
                for section, col in [('current','LEDR2'), ('historical','LEDH2')]:
                    assert set(result[section]['supported']) == set(json.loads(saved_sets[col])), (seed, key, col)
        both = current and set(old[:len(target)]) == target
        rows[key] = dict(seed=seed, path=key, first=int(a is not None),
                         second=int(b is not None), unmatched=len(starts)-hits,
                         exclusive=int(b is not None and hold is None),
                         f1=2*hits/(2+len(starts)), iap=(ap(recent.get(a, []), first)
                         + ap(recent.get(b, []), second))/2, exact_recent=int(current),
                         exact_dual=int(both))
    return [rows[k] for k in CASES[2:]]


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so that validation checks are enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Run the 60 histories instead of the example seed.")
    args = parser.parse_args()
    with (ROOT / "reference/replication.csv").open() as f:
        reference = {(int(r["seed"]), r["path"]): r for r in csv.DictReader(f)}
    with (ROOT / "reference/replication_subsets.csv").open() as f:
        subsets = {(int(r["seed"]), r["path"]): r for r in csv.DictReader(f)}
    jobs = [(f, i) for f in range(2) for i in range(30)] if args.all else [(0, 2)]
    rows = []
    start = monotonic()
    with threadpool_limits(limits=1):
        for n, job in enumerate(jobs, 1):
            rows.extend(run_history(*job, reference, subsets))
            if n == 1 or n % 5 == 0:
                print(f"{n}/{len(jobs)} histories checked in {monotonic()-start:.1f} s", flush=True)
    out = ROOT / "build"
    out.mkdir(exist_ok=True)
    filename = "replication.csv" if args.all else "one_history.csv"
    with (out / filename).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    for name, part in [("Principal", [r for r in rows if r["path"] != "weak"]),
                       ("Weak pair", [r for r in rows if r["path"] == "weak"])]:
        totals = {k: sum(r[k] for r in part) for k in
                  ("first","second","unmatched","exclusive","exact_recent","exact_dual")}
        totals.update({k: round(mean(r[k] for r in part),4) for k in ("f1","iap")})
        print(name, len(part), totals)


if __name__ == "__main__":
    main()
