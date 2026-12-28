# LEDD-MS

**Label-free detection and diagnosis of successive distribution shifts**

This private research snapshot contains the streaming implementation, the Figure 2 walkthrough and selected reproducible experiments.

## Start here

Download and extract the repository ZIP. No installation is needed to view the following files.

| File | How to use it |
| --- | --- |
| [Interactive Supplement I1](replay/Figure_2_Interactive.html) | Open the downloaded HTML file in a browser with JavaScript enabled. Press **Play** or use the slider. The replay works offline. |
| [Video S1](replay/Video_S1_Figure_2.mp4) | Watch the captioned 96-second walkthrough without audio. |
| [Figure 2](figures/LEDD-MS_Figure2.pdf) | Zoom in on the five panels in the vector PDF. |
| [Python example](examples/monitor.py) | Run the monitor on the same stream, one block at a time. |

## Reading Figure 2

**Why are four features flagged at the second alarm when only two have just changed?**

In the worked example, features 6 and 9 keep the new means they acquired at block 14. At block 26 a correlation appears between features 2 and 8. The current reference has already absorbed the first shift. It determines alarms and helps isolate the new change. The fixed reference retains the original baseline for the cumulative report.

The selected Gaussian example uses seed 11300002. A [compact replay](docs/index.html) also includes Persian explanations. Open it locally to use the following block links. Use the path selector to compare the two shifts with a stream that has only the first shift and a stream that has neither. The replay displays stored monitor outputs. The Python scripts below regenerate those outputs from the seed.

| Jump to | What to inspect |
| --- | --- |
| [Block 15](docs/index.html#pair-15) | The first alarm has one shared report. |
| [Block 22](docs/index.html#pair-22) | Renewal puts the current rank at 294. The historical rank remains 1. |
| [Block 27](docs/index.html#pair-27) | The recent report flags 2 and 8. The cumulative report also flags 6 and 9. |
| [First shift only](docs/index.html#hold-27) | The second alarm disappears. |
| [Neither shift](docs/index.html#natural-33) | A warning at 33 clears at 34. |

[Figure 2 as a vector PDF](figures/LEDD-MS_Figure2.pdf)

![Two successive shifts, alarm decisions and reports from two references](figures/LEDD-MS_Figure2.png)

## Scope

This package contains the streaming monitor, a worked example, its two controls, and the LEDD-MS runs for Principal Replication and Weak Pair. All inputs are generated locally. The worked example is a selected successful trajectory. Use panel aggregates to assess performance.

The multi-cluster experiment includes both gap lengths and two matched-view rolling controls. The remaining baselines, Suite 1, dedicated stationary tests, real-world data runs and other ablations are outside this snapshot. All included experiments generate their inputs locally. No raw participant data, passwords or access tokens are needed.

## Run the code

Run commands from the root directory in a fresh CPython 3.12 environment. On Linux or macOS run the first two lines below. On Windows activate the environment with `.venv\Scripts\activate` instead of the second line. The tested system used CPython 3.12.16 on Linux x86-64.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-figures.txt
python -m examples.monitor
python -m experiments.figure2
python tests/verify.py --rebuilt
python scripts/site.py
python scripts/figures.py
```

For monitoring and replication alone, install `requirements.txt`. The example processes a finite numeric stream one block at a time. The first eight blocks initialise the model. All subsequent blocks have the same shape. Diagnostics are read only. The primary configuration uses two consecutive candidate blocks. This example uses zero-based block and feature indices.

- `experiments.figure2` regenerates the three streams, verifies their SHA-256 hashes and the 114 archived block records, and writes `build/replay.json`, `build/samples.npz` and `build/flags.csv`. The first eight records in each stream document initialisation.
- `scripts/site.py` rebuilds `docs/index.html` from the regenerated trace. Run `node tests/check_site.js` for an optional JavaScript smoke test. It exercises the rendering functions with a simulated DOM, playback, the language toggle, and selected block links.
- `scripts/figures.py` writes combined and split figures in PDF, SVG and PNG to `build/figures/`. The PDF and PNG in `figures/` are the ready-to-read copies. The Inter font licence is in `fonts/OFL.txt`.

## Replicate the controlled panels

```sh
python -m experiments.replication
python -m experiments.replication --all
```

The first command checks one history. The second runs 30 independent Gaussian histories and 30 AR(1) histories with coefficient 0.4. Each history produces six paths of 38 blocks, each with 250 rows and ten features. Identical input prefixes share a saved monitor state. Each continuation then uses a separate deep copy. The three principal continuations introduce a second mean, scale or correlation shift. A fourth introduces weaker correlation. Two more are controls. This gives 360 paths grouped into 60 histories, including 240 paths with two shifts.

| LEDD-MS panel | Paths | First matched | Second matched | Unmatched starts | Mean event F1 | Mean iAP | Recent exact | Dual exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Principal Replication | 180 | 180 | 176 | 7 | 0.9861 | 0.9889 | 176 | 166 |
| Weak Pair | 60 | 60 | 38 | 27 | 0.8022 | 0.8167 | 38 | 36 |

The full run writes `build/replication.csv` for comparison with `reference/controlled_results.csv`. The one-history check writes `build/one_history.csv`. Match the first alarm start in each inclusive window [14, 16] and [26, 28]. Average F1 across paths. A missed event receives zero average precision. Exact recovery uses the known target sizes for evaluation. The two-block green flags in Figure 2 are a separate diagnostic that estimates the supported set without target sizes.

## Multi-cluster mixtures

Run these commands separately according to the desired coverage.

| Command | Coverage |
| --- | --- |
| `python -m experiments.mixtures --summary` | Print the stored results immediately. |
| `python -m experiments.mixtures` | Recompute one history for both gaps and all three methods. |
| `python -m experiments.mixtures --index 0` | Recompute one history from each of the six families. |
| `python -m experiments.mixtures --all` | Recompute all 360 histories. This is the longest job. |

The archive contains 6,480 method-path records. Each of the six families contributes 60 histories. Each history branches into mean, correlation and first-change-only paths for gaps of 16 and 6 blocks. The first-change-only controls are excluded from the following denominators. The inclusive second-event window covers the onset block and its two successors. Dual recovery requires a timely alarm and exact recent and cumulative sets at the known target sizes.

| Gap | Reference policy | Timely second starts | Exact dual | Unmatched starts | Active blocks |
| ---: | --- | ---: | ---: | ---: | ---: |
| 16 | LEDD-MS | 355/720 | 320/720 | 14 | 29.85% |
| 16 | Rolling, fit earlier four | 223/720 | 202/720 | 8 | 13.66% |
| 16 | Rolling, fit later four | 102/720 | 94/720 | 14 | 8.74% |
| 6 | LEDD-MS | 0/720 | 0/720 | 6 | 43.77% |
| 6 | Rolling, fit earlier four | 155/720 | 134/720 | 2 | 20.56% |
| 6 | Rolling, fit later four | 1/720 | 1/720 | 8 | 12.12% |

Both rolling controls use the eight blocks immediately preceding each query. The four fit blocks are the earlier half for `chronological` and the later half for `latest`. The other half supplies calibration. Both keep the initial reference for cumulative reporting. The observed advantage at gap 16 comes with more active blocks and does not carry over to gap 6.

## Verification and limitations

Run `python tests/verify.py` from the project root for a standard-library check of the packaged files, the alarm sequence and the stored mixture totals. After running `python -m experiments.figure2`, add `--rebuilt` to compare all 114 regenerated records against the full interactive supplement. The compact replay can be regenerated independently. The full HTML and MP4 are supplied as rendered media.

`reference/mixtures.csv.gz` contains the archived path hashes, alarm times, active counts and evaluation fields. The two rolling methods also include rank sequences. Each mixture rerun checks its own records before writing them to `build/`.


The numerical routines are drawn from the archived research implementation. The drivers and presentation layer were reorganised for this package. Run Python with assertions enabled. The detector never receives onset labels, feature targets or archived answers. The scripts use one numerical thread and compare results with saved records after processing.

- `reference/figure2.json` and `reference/blocks.csv` document the original example, including the confirmation-block scores. The replay computes two-block support separately using `at_opening`. The support sets happen to agree for this example. See `build/flags.csv` for both calculations.
- `reference/replication.csv` contains the archived input digests, alarms, rankings, renewal times and active counts. Each full run checks those fields, including historical rankings at matched second events when available.
- `reference/controlled_results.csv` is the derived summary by path from a checked run. It is not an independent source of observations. Numerical libraries can differ across platforms. Investigate any failing checks before accepting a changed trace.

### Checks performed for this snapshot

On Linux with CPython 3.12.16 the example matched all 114 stored interactive records. The 60-history replication reproduced the full controlled-results CSV byte for byte. We reran mixture index 0 in each of the six families and checked all 108 resulting records against the archive. The full mixture table above was aggregated from the archived runs. The remaining 354 mixture histories were not rerun during packaging.
