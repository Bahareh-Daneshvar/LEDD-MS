"""Rebuild the bilingual replay. Use --pages for a complete static site in build/pages."""
from pathlib import Path
import argparse
import json
import shutil

ROOT = Path(__file__).resolve().parents[1]
REPLAY = ROOT / "replay"


def build(pages=False):
    data = json.loads((ROOT / "build/replay.json").read_text(encoding="utf-8"))
    for series in data["series"].values():
        for r in series:
            if r.get("started"):
                assert r["pool"], "Explicit two-block support is required"
    template = (ROOT / "scripts/template.html").read_text(encoding="utf-8")
    assert template.count("__BUNDLE__") == 1
    site = ROOT / ("build/pages" if pages else "docs")
    site.mkdir(exist_ok=True, parents=True)
    assets = "" if pages else "../replay/"
    fig = "Figure_2" if pages else "../figures/LEDD-MS_Figure2"
    page = template.replace("__BUNDLE__", json.dumps(data, separators=(",", ":"), allow_nan=False))
    for key, value in {"FIG": fig, "VISUAL": assets + "Figure_2_Interactive.html",
                       "OFFLINE": assets + "Interactive_Supplement_I1.html", "MEDIA": assets}.items():
        page = page.replace("__" + key + "__", value)
    (site / "index.html").write_text(page, encoding="utf-8")
    if pages:
        (site / ".nojekyll").write_text("")
        for name in ("Figure_2_Interactive.html", "Interactive_Supplement_I1.html",
                     "Video_S1_Still.png", "Video_S1_Figure_2.mp4"):
            shutil.copyfile(REPLAY / name, site / name)
        for ext in ("pdf", "png"):
            shutil.copyfile(ROOT / ("figures/LEDD-MS_Figure2." + ext), site / ("Figure_2." + ext))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pages", action="store_true", help="Also prepare a deployable directory under build")
    build()
    if p.parse_args().pages:
        build(pages=True)
