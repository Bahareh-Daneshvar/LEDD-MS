"""Audit the event-order breakdown and the held-out comparison with DF-Locate.

Scores archived outputs. No external packages or newly fitted models are required.
"""
from collections import defaultdict
from json import loads
from audit import read


def index(rows, *cols):
    rows = list(rows)
    data = {tuple(r[c] for c in cols): r for r in rows}
    assert len(data) == len(rows)
    return data


def development():
    monitors = index((r for r in read("development.csv") if r["method"] == "LEDD-MS"),
                     "scenario", "seed")
    anchors = index(read("references_at_alarms.csv"), "scenario", "seed")
    assert len(monitors) == 168 and monitors.keys() == anchors.keys()
    methods = index(read("explainers.csv"), "scenario", "seed", "event")
    features = index(read("feature_sets.csv"), "scenario", "seed", "event")
    assert len(features) == 336 and features.keys() == methods.keys()
    groups = defaultdict(list)
    for key, monitor in monitors.items():
        anchor = anchors[key]
        assert anchor["sha"] == monitor["sha"]
        times = loads(anchor["times"])
        origins = loads(anchor["sources"])
        assert times == loads(monitor["times"]) and len(origins) == len(times)
        pending = list(zip(times, origins))
        for event, onset in enumerate(loads(monitor["events"]), 1):
            k = key + (str(event),)
            row, post = features[k], methods[k]
            goal = set(loads(row["target"]))
            assert goal
            match = next((p for p in pending if onset <= p[0] <= onset+2), None)
            ranks = [loads(row["cur"])] + [loads(post[c] or "[]") for c in ("Shapley", "LIME")]
            assert all(bool(order) == bool(match) for order in ranks)
            if match is None:
                continue
            pending.remove(match)
            assert all(sorted(order) == list(range(len(ranks[0]))) for order in ranks)
            assert goal.issubset(ranks[0])
            exact = [set(order[:len(goal)]) == goal for order in ranks]
            flags = [set(loads(row[c])) == goal for c in ("R1", "R2")]
            record = [match[1] != 0, *exact, *flags]
            groups[event, "all"].append(record)
            if not key[0].startswith("airquality_") and len(goal) < len(ranks[0]):
                groups[event, "sensitivity"].append(record)
    print("Suite 1 (post hoc) | onset, panel, matches, distinct references, "
          "ranked LEDD-MS/Shapley/LIME, automatic One/Pool")
    for (event, panel), rows in sorted(groups.items()):
        print(event, panel, len(rows), *map(sum, zip(*rows)))
    assert sum(len(groups[e, "all"]) for e in (1,2)) == 324


def replication():
    original = index(read("replication.csv"), "seed", "path")
    pools = index(read("replication_subsets.csv"), "seed", "path")
    assert len(pools) == 180
    groups = defaultdict(list)
    for key, r in pools.items():
        ref = original[key]
        assert ref["sha"] == r["sha"]
        t = next((v for v in loads(ref["times"]) if 26 <= v <= 28), -1)
        assert t == int(r["t"]) and (t >= 0) == bool(int(r["hit"]))
        start = int(r["source"])
        valid = 14 <= start and start+8 <= 26
        assert valid == bool(int(r["placed"]))
        if t >= 0:
            assert start+8 in loads(ref["adopt"]) and start+8 <= t
        targets = [set(loads(r[k])) for k in ("recent","cumulative")]
        assert len(targets[0]) == 2 and len(targets[1]) == 4 and targets[0] < targets[1]
        both = []
        for method in ("LED","DF"):
            lists = [set(loads(r[method+c])) for c in ("R2","H2")]
            both.append(t >= 0 and lists == targets)
        result = [t >= 0, *both, *(b and valid for b in both)]
        groups[key[1]].append(result)
        groups["all"].append(result)
    print("Replication | shift, paths, matched, both LEDD-MS/DF-Locate, "
          "both with strict containment LEDD-MS/DF-Locate")
    for name in ("mean","scale","pair","all"):
        rows = groups[name]
        print(name, len(rows), *map(sum, zip(*rows)))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so the audit checks are active.")
    development()
    replication()
