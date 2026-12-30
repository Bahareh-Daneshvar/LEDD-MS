"""Offline integrity checks. Uses only Python's standard library."""
import argparse
import base64
import csv
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verify_files():
    manifest = (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    for line in manifest:
        sha, name = line.split("  ", 1)
        p = ROOT / name
        if hashlib.sha256(p.read_bytes()).hexdigest() != sha:
            raise ValueError(f"Changed file: {name}")
    print(f"Verified {len(manifest)} packaged files.")


def verify_replay(rebuilt):
    text = (ROOT / "replay/Figure_2_Interactive.html").read_text(encoding="utf-8")
    raw = re.search(r'type="application/json">(.*?)</script>', text, re.S).group(1)
    log = json.loads(raw)["log"]
    assert set(log) == {"pair", "hold", "natural"}
    preview = re.search(r'data:image/png;base64,([^"]+)', text).group(1)
    assert base64.b64decode(preview) == (ROOT / "figures/LEDD-MS_Figure2.png").read_bytes()
    for rel in ["docs/index.html", "replay/Interactive_Supplement_I1.html"]:
        html = (ROOT / rel).read_text(encoding="utf-8")
        saved = json.JSONDecoder().raw_decode(html.split("const DS=", 1)[1])[0]
        assert saved["series"] == log, rel
        for href in re.findall(r'(?:href|src|poster)="([^"]+)"', html.split("<script>")[0]):
            target = href.split("#")[0]
            if target:
                assert (ROOT / rel).parent.joinpath(target).is_file(), target
    for case, starts in (("pair", [15, 27]), ("hold", [15]), ("natural", [])):
        path = log[case]
        assert [z["t"] for z in path] == list(range(38))
        assert [z["t"] for z in path if z.get("started")] == starts
    assert [z["t"] for z in log["pair"] if z.get("refreshed")] == [22, 34]
    if rebuilt:
        fresh = json.loads((ROOT / "build/replay.json").read_text(encoding="utf-8"))
        assert fresh["series"] == log, "Rebuilt trace differs from Supplement I1."
        print("All 114 rebuilt records match the interactive supplement.")
    else:
        print("Verified replay structure, alarm times and renewal times.")


def verify_mixtures():
    with gzip.open(ROOT / "reference/mixtures.csv.gz", "rt", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6480
    records = {}
    for r in rows:
        k = r["context"], r["seed"], r["case"], int(r["gap"])
        methods = records.setdefault(k, {})
        assert r["method"] not in methods
        methods[r["method"]] = r
        t = json.loads(r["times"])
        b = 16 + int(r["gap"])
        assert int(r["starts"]) == len(t)
        assert int(r["window"]) == int(any(b <= v <= b + 2 for v in t))
        first = int(any(16 <= v <= 18 for v in t))
        assert first == int(r["first"])
        hits = first + int(r["window"]) * int(r["case"] != "hold")
        assert len(t) - hits == int(r["U"])
        assert 0 <= int(r["dual"]) <= int(r["window"])
        assert abs(2*hits/(1 + (r["case"] != "hold") + len(t)) - float(r["F1"])) < 1e-12
    for methods in records.values():
        assert set(methods) == {"LEDD", "chronological", "latest"}
        assert len({v["sha"] for v in methods.values()}) == 1
    for gap, totals in [(16, (320, 202, 94)), (6, (0, 134, 1))]:
        paths = [v for k,v in records.items() if k[2] != "hold" and k[3] == gap]
        assert len(paths) == 720
        for method, expected in zip(("LEDD", "chronological", "latest"), totals):
            assert sum(int(p[method]["dual"]) for p in paths) == expected
    print("Checked pairing and totals for 6,480 stored method-path records.")


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Use Python without -O.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuilt", action="store_true", help="Also check build/replay.json")
    args = parser.parse_args()
    verify_files()
    verify_replay(args.rebuilt)
    verify_mixtures()
