"""Regenerate the three Figure 2 paths and test them against the archived traces."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from ledd_ms import LEDDMS, at_opening
from .streams import replicate

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"


def compare(actual, expected):
    """Check archived fields recursively, accepting round-off in float scores."""
    if isinstance(expected, dict):
        for key, value in expected.items():
            compare(actual[key], value)
    elif isinstance(expected, list):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            compare(a, b)
    elif isinstance(expected, float):
        assert abs(actual - expected) < 1e-10, (actual, expected)
    else:
        assert actual == expected, (actual, expected)


def summary(t, block):
    return dict(t=t, mean6=float(block[:, 6].mean()), mean9=float(block[:, 9].mean()),
                corr28=float(np.corrcoef(block[:, [2, 8]].T)[0, 1]))


def collect(model, t, path):
    rec = summary(t, path[t])
    if t < 8:
        rec["state"] = "fit" if t < 4 else "calibrate"
        return rec
    out = model.step(path[t])
    trace = model.latest
    for field in ("candidate", "active", "started", "screen", "explanation", "K"):
        rec[field] = out[field]
    for field in ("R", "H", "refreshed"):
        rec[field] = trace[field]
    pair = next(p for p in trace["pairs"] if (p["left"], p["right"]) == (2, 8))
    rec["signed"] = {
        ref: dict(mean6=trace["features"][6]["mean_vs_" + ref],
                  mean9=trace["features"][9]["mean_vs_" + ref],
                  corr28=pair["corr_minus_" + ref])
        for ref in ("R", "H")
    }
    if out["started"]:
        rec["state"] = "confirm"
        # The One ranking and flags use the current block. Pool is a separate
        # read-only computation on both candidates with a 2m calibration draw.
        reports = at_opening(model, path[t-1], path[t], out)
        rec["pool"] = {name: report["supported"] for name, report in reports.items()}
        for name, flags in rec["pool"].items():
            single = sorted(out["explanation"][name]["supported_features"])
            assert single == flags, (t, name, single, flags)  # Specific to this example.
            print(f"  block {t}  {name:<10}  One={single}  Pool={flags}")
    elif out["active"]:
        rec["state"] = "open"
    elif out["candidate"]:
        rec["state"] = "warning"
    else:
        rec["state"] = "renew" if trace["refreshed"] else "quiet"
    return rec


def generate():
    seed, paths, first, second = replicate(0, 2)
    archive = json.loads((ROOT / "reference/figure2.json").read_text())
    assert seed == archive["seed"] and first == archive["first"] and second == archive["second"]
    replay = dict(seed=seed, first=first, second=second, check={}, series={})
    for name in ("pair", "hold", "natural"):
        print(name)
        x = paths[name]
        model = LEDDMS(x[:8], seed, confirmation="primary")
        steps = [collect(model, t, x) for t in range(len(x))]
        steps = json.loads(json.dumps(steps, default=lambda x: x.tolist(), allow_nan=False))
        check = dict(input_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                     warnings=[r["t"] for r in steps if r["state"] == "warning"],
                     confirmations=[r["t"] for r in steps if r.get("started")],
                     renewals=[r["t"] for r in steps if r.get("refreshed")])
        compare(check, archive["check"][name])
        compare(steps, archive["series"][name])
        print("  alarms", check["confirmations"], "renewals", check["renewals"])
        replay["series"][name] = steps
        replay["check"][name] = check
    assert replay["series"]["pair"][:26] == replay["series"]["hold"][:26]
    assert replay["series"]["pair"][:14] == replay["series"]["natural"][:14]
    BUILD.mkdir(exist_ok=True)
    (BUILD / "replay.json").write_text(json.dumps(replay, indent=1), encoding="utf-8")
    np.savez_compressed(BUILD / "samples.npz", **{k: paths[k] for k in replay["series"]})
    with (BUILD / "flags.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "block", "reference", "one", "pool", "ranking"])
        for path, steps in replay["series"].items():
            for step in steps:
                for ref, flags in step.get("pool", {}).items():
                    obs = step["explanation"][ref]
                    writer.writerow([path, step["t"], ref, sorted(obs["supported_features"]),
                                     flags, obs["ranking"]])
    print("All three inputs and 114 block records match the archived example.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so that validation checks are enabled.")
    with threadpool_limits(limits=1):
        generate()
