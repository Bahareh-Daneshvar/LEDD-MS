"""Build a self-contained interactive replay with optional block-specific links."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
data = json.loads((ROOT / "build/replay.json").read_text())
for series in data["series"].values():
    for r in series:
        if r.get("started"):
            assert r["pool"], "Explicit two-block support is required"
page = (ROOT / "scripts/template.html").read_text(encoding="utf-8")
assert page.count("__BUNDLE__") == 1
page = page.replace("__BUNDLE__", json.dumps(data, separators=(",", ":"), allow_nan=False))
(ROOT / "docs").mkdir(exist_ok=True)
(ROOT / "docs/index.html").write_text(page, encoding="utf-8")
