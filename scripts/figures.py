"""Render the current vector figures and their high-resolution previews."""
from pathlib import Path
import shutil
import sys

import fitz

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.plots import fig2, fig3


def export():
    dest = ROOT / 'build/figures'
    dest.mkdir(parents=True, exist_ok=True)
    if not (ROOT / 'build/replay.json').is_file():
        raise SystemExit("Run python -m experiments.figure2 before plotting.")
    fig2()
    fig3()
    for n in (2, 3):
        source = ROOT / f'build/Figure_{n}.pdf'
        stem = dest / f'LEDD-MS_Figure{n}'
        shutil.copyfile(source, stem.with_suffix('.pdf'))
        with fitz.open(source) as doc:
            page = doc[0]
            page.get_pixmap(matrix=fitz.Matrix(3, 3), alpha=False).save(stem.with_suffix('.png'))
            stem.with_suffix('.svg').write_text(page.get_svg_image(text_as_path=True), encoding='utf-8')
        match = (ROOT / 'figures' / stem.with_suffix('.pdf').name).read_bytes() == source.read_bytes()
        print(f'Figure {n} written to {dest}. Exact PDF match with archive: {match}')


if __name__ == '__main__':
    export()
