# LEDD-MS

**Explainable Drift Detection and Feature-Level Diagnosis in Unlabelled Data Streams**

[**Play Figure 2**](https://bahareh-daneshvar.github.io/LEDD-MS/) · [Second alarm](https://bahareh-daneshvar.github.io/LEDD-MS/#pair-27) · [Video S1](https://bahareh-daneshvar.github.io/LEDD-MS/Video_S1_Figure_2.mp4) · [Experiment guide](CODE_S1.md)

LEDD-MS uses the evidence behind a drift alarm to rank measurements for inspection. It also selects features without requiring a known set size. The current reference governs alarm decisions. Once it has been renewed, the initial reference provides a second report on cumulative change.

This repository accompanies version **18.3**. The streaming monitor is unchanged. This update adds the current artwork and interactive supplement, checks of automatic feature selection, and analyses of event matching and alarm deadlines.

## Follow one stream

At block 27, why does one report flag two features and the other four? Use the slider or jump to one of the blocks below. Switch paths to see what happens with the same random draws when one or both interventions are absent. The **توضیح فارسی** button shows a Persian explanation of the current block.

| Jump to a block | What happens |
| --- | --- |
| [14 · Warning](https://bahareh-daneshvar.github.io/LEDD-MS/#pair-14) | The means of features 6 and 9 move in opposite directions. |
| [15 · First alarm](https://bahareh-daneshvar.github.io/LEDD-MS/#pair-15) | A second candidate confirms the change. The two references still agree. |
| [22 · Renewal](https://bahareh-daneshvar.github.io/LEDD-MS/#pair-22) | The new current reference represents the changed means. Its rank is 294, while the historical rank remains 1. |
| [27 · Second alarm](https://bahareh-daneshvar.github.io/LEDD-MS/#pair-27) | The recent report flags the new correlation between features 2 and 8. The cumulative report also flags 6 and 9. |
| [27 · First shift only](https://bahareh-daneshvar.github.io/LEDD-MS/#hold-27) | Without the new correlation, the second alarm disappears. |
| [33 · No injected changes](https://bahareh-daneshvar.github.io/LEDD-MS/#natural-33) | A warning clears at block 34. |

The replay displays recorded outputs for a selected Gaussian history, seed 11300002. Each path has 38 blocks of 250 observations. Block and feature indices start at zero. The Python example runs the monitor on the stream. Aggregate results are evaluated separately.

[![Figure 2. Observations, evidence, alarm decisions and feature reports.](figures/LEDD-MS_Figure2.png)](figures/LEDD-MS_Figure2.pdf)

### Offline and print versions

Download the repository ZIP and extract it before opening the files. To use a single file, download the standalone interactive supplement and open it in a browser with JavaScript enabled.

- [Interactive Supplement I1](replay/Interactive_Supplement_I1.html) contains the standalone replay used in the paper.
- [Bilingual replay](docs/index.html) includes the same trace, a Persian guide, playback speed controls and links to the other formats.
- [Visual walkthrough](replay/Figure_2_Interactive.html) and [Video S1](replay/Video_S1_Figure_2.mp4) present five views of the same example. The 95.8-second video has on-screen explanations and no audio. The paper groups this information into three panels.
- Vector artwork includes [Figure 1](figures/LEDD-MS_Figure1.pdf), [Figure 2](figures/LEDD-MS_Figure2.pdf), [Figure 3](figures/LEDD-MS_Figure3.pdf) and [Figure S1](figures/LEDD-MS_FigureS1.pdf).

## Run the example

Run from the repository root with CPython 3.12 and assertions enabled. These activation commands are for Linux and macOS. In Windows PowerShell use `.venv\Scripts\Activate.ps1`.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-figures.txt
python -m examples.monitor
python -m experiments.figure2
python -m experiments.report_trace
python scripts/figures.py
python scripts/site.py --pages
python tests/verify.py --rebuilt
```

The figure scripts check the block-level outputs and write vector figures and previews under `build/figures/`. The site builder refreshes `docs/index.html` and assembles the static site under `build/pages/`. The video, standalone supplement and visual walkthrough are supplied as rendered media. An optional `node tests/check_site.js` checks the compact interface, including all 114 states, playback, language toggle and direct links.

## Check the reported results

The [Code S1 guide](CODE_S1.md) covers the inputs, scripts, recorded outputs and limits of each check. Use `requirements.txt` for the experiments alone. The archived comparisons do not require raw sensor files.

| Command | Coverage |
| --- | --- |
| `python tests/verify.py` | Verify the file manifest, the three replay paths and 6,480 mixture records using only the Python standard library. |
| `python audit.py` | Recount key results from archived outputs. |
| `python -m experiments.suite1` | Replay one seed across ten synthetic development scenarios. The two semi-real scenarios require separate inputs. |
| `python -m experiments.replication --all` | Run all 60 histories, including 360 paths, and verify the pooled LEDD-MS sets on the principal panel. Omit `--all` to try one history. |
| `python diagnosis.py` | Recount automatic feature selection and DF-Locate at common alarm times. |
| `python -m experiments.mixtures --summary` | Summarise both gaps and both rolling reference orders. Use `--index 0` in place of `--summary` to run one history in each context. |
| `python check_controlled.py` | Recount controlled comparisons, ablations and stationary alarm counts. |
| `python check_real.py` | Recount recorded alarm timing and workload. |
| `python comparability.py` | Compare common deadlines, the participant-level HAPT interval and recent feature selections. |
| `python deadline.py --summary` | Recount the post-hoc extension of the short-gap streams. Use `--workers 1` in place of `--summary` to regenerate the extension. |

### Reading the results

On Principal Replication, LEDD-MS confirmed 176 of 180 second changes on time. At the annotated feature counts, both rankings were exact on 166 paths. Without supplying the counts, the pooled screen recovered both sets on 121 paths and DF-Locate on 86. Both selectors used the same alarms, with the four missed events counted as failures for each. DF-Locate recovered more scale shifts.

For the mixtures, exact recovery requires a timely second confirmation and both feature sets at their annotated sizes. The matched rolling control uses the preceding eight blocks, fitting on the earlier four. Each row includes 720 intervention paths.

| Gap | Second deadline | LEDD-MS | Matched rolling |
| --- | --- | ---: | ---: |
| 16 blocks | Onset through two blocks later | 320 | 202 |
| 6 blocks | Onset through two blocks later | 0 | 134 |
| 6 blocks | Onset through six blocks later, follow-up | 63 | 137 |

The advantage at the longer gap mainly reflects more timely second confirmations. Short gaps can leave the first episode open. The follow-up extends the same histories by four blocks and keeps the primary results intact.

The release includes selected code and derived evaluation records. Raw sensor recordings, full external implementations and the complete real-data training pipelines are outside its scope. Real-data timing checks use saved alarm times where available. Rolling MMD and NEWMA in Table 11 use aggregate counts. The bundled Inter fonts are covered by [their licence](fonts/OFL.txt).
