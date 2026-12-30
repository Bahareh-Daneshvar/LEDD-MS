# Code S1 | LEDD-MS controlled experiments and evaluation checks

This supplement includes the online monitor, the twelve development generators, the four-block Rolling comparator, the Principal Replication and Weak Pair generators, the six mixture contexts, both matched-view rolling policies and selected stored outputs. The monitor sees only past and current input observations. The evaluation code uses the event annotations.

## Fast checks with Python 3.12

From this directory run `python audit.py`. It needs only the standard library. Compare its output with `reference/audit.txt`. The script reads saved outputs and recomputes event metrics, timing sensitivity, ranking and support-set counts, and the decomposition of the gap-16 mixture result. It does not fit any models.

## Replaying the monitor

Use CPython 3.12 and a clean virtual environment. The versions in requirements.txt were tested on Linux x86-64. Leave Python assertions enabled. Results are checked against saved path hashes and outputs. Numerical libraries on other platforms can produce different floating-point results.

```sh
python -m pip install -r requirements.txt
python -m experiments.suite1
python -m experiments.replication
python -m experiments.mixtures
python -m experiments.mixtures --summary
```

The first three experiment commands replay one seed across the ten synthetic scenarios, one paired history and one mixture history, respectively. The final command aggregates the full mixture archive without rerunning the detectors. Use `--all` on the first three commands to regenerate their full panels. Rebuilding every mixture reference at every block is computationally intensive. Use `python -m experiments.mixtures --index 0` for one history in each of the six contexts. The two matched-view options are `chronological` (fit older four blocks) and `latest` (fit newer four blocks). Conventional four-block Rolling in Suite 1 is a different detector.

### Including the semi-real scenarios

Raw sensor data are excluded. To regenerate the full development suite, supply a directory containing the two original input files. The Air Quality source is the semicolon-separated UCI AirQualityUCI.csv with decimal commas. GasSensorArray.csv is the headerless working export of the Gas Sensor Array Drift collection with 128 numeric descriptors followed by the integer gas class in the last column, 13,910 rows in source order. The exact byte digests are in experiments/suite1.py. Alternative exports can have different row orders, rounding or line endings. The digest check protects against silent input changes. The saved evaluation tables remain usable without these files.

```sh
python -m experiments.suite1 --all --data /path/to/inputs
python -m experiments.air_check /path/to/inputs
```

The first command checks the 168 input hashes, both detectors' alarm times and LEDD-MS rankings and single-block and pooled flags at matched alarms. The second compares the Air Quality streams with the same sampled rows before injection. It verifies the two auxiliary coordinates directly for all 14 seeds. Feature and block indices start at zero.

## Interpreting the two sensitivity checks

1. Suite 1 scores the two scheduled onsets. In ten scenarios the injected perturbations end and the base generator resumes. For each return at block e, the timing check ignores unmatched confirmations in e through e+2 inclusive, truncated at stream end. It keeps every original onset, match and detection. These times can coincide with recovery or a delayed response. This post-hoc calculation gives no credit for detecting returns. The primary evaluation is unchanged.
2. Air Quality uses four local targets at each onset. Its second injection also perturbs two additional coordinates weakly across all rows. The archived labels cover the local target. The expanded analysis also counts the two additional features. The third analysis omits the whole Air Quality scenario. Gas Sensor Array uses all six second-event targets, including its two global coordinates, throughout. Ranking scores use the top k positions for the relevant target size. The flag lists use no supplied k. Integrated AP gives missed targets zero credit.

## Files and boundaries

- experiments/development.py implements the input generators and the exact draw order. The common run seed is 351000 + 37r for r from 0 through 13. The scenario-specific offsets appear in build_synthetic_scored_suite and development. Gas sampling adds seven to its generator seed.
- experiments/streams.py and experiments/mixture_streams.py specify the paired and mixture generators. Reference files cover the paired and mixture panels. For the mixtures, both gaps use the same histories. The stream ends after the third block of the second intervention.
- reference/development.csv contains the scheduled onsets, monitored length, input fingerprints and alarm times for five methods. reference/feature_sets.csv holds the archived targets, recent rankings and support outputs. reference/explainers.csv holds Shapley and LIME rankings on matched alarms. Blank fields indicate missed events. reference/air_extra.csv records the additional features and number of affected rows in each second-event block.
- The selected archive includes stored alarm times for ABCD-PCA, CorrMax and KS-W and rankings for the two post-hoc explainers. The corresponding external implementations, all external baseline replays, and reprocessing the stationary and chronological streams from raw sensor data are outside its scope.

## Feature diagnosis checks

Run `python diagnosis.py` with assertions enabled to reproduce the event-order breakdown and the comparison with DF-Locate. The expected output is in reference/diagnosis.txt. The script only reads the archived results.

* The event index refers to the first or second scheduled onset in each Suite 1 stream. Onsets are matched to the earliest unused LEDD-MS confirmation in the onset block or the next two blocks. Each feature ranking is truncated at the annotated target size for evaluation only. One and Pool are separately scored as emitted, with no target size. The post-hoc sensitivity subset omits Air Quality and events whose target contains every feature. The full development panel is unchanged. These counts are descriptive and do not represent an independent test.
* reference/references_at_alarms.csv records the source block for the current reference at each confirmation. Zero denotes the initial reference shared by both comparisons. Positive values denote a distinct renewed reference. The script checks the input fingerprints and times against reference/development.csv.
* reference/replication_subsets.csv contains the two pooled feature lists per method on the principal held-out panel. Each path has a matched confirmation time (or -1 for a miss), a reference start and the annotated recent and cumulative sets. The two methods share LEDD-MS confirmation times. A missed event counts as a failure for both. Strict containment additionally requires the eight reference blocks to lie between the two onsets. Column prefixes LED and DF denote LEDD-MS and DF-Locate. R2 and H2 denote the current and historical comparisons using the same pooled query. The full replication command checks these pooled LEDD-MS subsets against the monitor at the matched alarms. The three second interventions sharing one history are related observations. These files support recounting the archived outputs. The external explainer and DF-Locate implementations are outside this archive.

## Figures and block-level values

Use the public LEDDMS entry point in ledd_ms for the primary monitor. The lower-level modules expose other readouts used by controls. For Figure 2 and the scoring example in Table 4, run these commands from this directory with the pinned environment and assertions enabled.

    python -m experiments.figure2
    python -m experiments.report_trace
    python -m experiments.plots

The first command regenerates the three streams with seed 11300002, checks their input digests and 114 records, and writes build/replay.json, build/samples.npz and build/flags.csv. The second checks all monitored ranks and per-view scores against reference/blocks.csv and writes build/recent_scores.csv. It uses the maximum incident pair statistic and the max-edge ranking used by the public interface. Its weights describe the recent ranking. The global statistic contributes to detection and has no per-coordinate weight.

The last command draws build/Figure_2.pdf and build/Figure_3.pdf. Figure 2 uses the new replay. Figure 3 uses archived summaries from reference/recovery.csv and reference/cutoffs.csv. Every panel in Figure 3a uses the earlier-fit matched-view control. The first two columns include new follow-up runs. The stationary exposure is 150,000 monitored blocks per cutoff. Replotting these archived results does not rerun the stationary experiment. The bundled Inter fonts are distributed under fonts/OFL.txt.

## ABCD-PCA timing sensitivity

Run python abcd_windows.py to recount the archived alarm blocks, timings and exclusive responses used in Supplement S4. The JSONL records contain 168 development paths and 240 replication records, including the 60 hold controls. This script reads checked outputs and does not rerun an external implementation. The upstream code revision is identified in Supplement S3. See reference/abcd_windows.txt for the expected results.

## Scope

The archive includes selected experiment scripts and snapshots. Full raw datasets, the complete external comparator implementations, and full chronological and stationary replays are not included. The bundled examples do not require network access once dependencies have been installed. ChatGPT assisted in the preparation of the plotting and verification scripts.

## Additional sensitivity analyses and Figure 3a

Use the following commands to check the follow-up results using stored alarm times, feature orders and flags.

    python return_windows.py
    python target_check.py
    python extension.py --summary
    python verify_extension.py

To rerun the follow-up experiments, supply the same two inputs used by experiments.suite1. Use --workers 1 or a larger number of independent processes. The seeds and calibration settings do not depend on the process count. Set OPENBLAS_NUM_THREADS, MKL_NUM_THREADS and OMP_NUM_THREADS to 1 for single-threaded workers. The scripts write to build and leave reference unchanged.

    python extension.py --workers 1
    python closure.py /path/to/inputs --workers 1
    python kernels.py /path/to/inputs --workers 1
    python external_sensitivity.py /path/to/inputs --workers 1

The four outputs correspond to reference/extension.csv, closure.csv, kernels.csv and external.csv. Other stored rankings (other_rankings.csv) come from the development logs. Empty lists represent a miss. Time, feature and fold indices start at zero. Recount summaries in reference have the same names as the four checking scripts.

- return_windows.py compares scoring all 336 annotated onsets, excluding unmatched starts in the return windows, and counting those returns as 280 additional targets. The common matching window includes the return block and the following two blocks, truncated at the stream end. Repeated false starts and unmatched events are kept under the third rule. Each value is the average path F1. Additional paired confidence intervals resample all 12 scenarios together by method with 20,000 draws from seed 20261229. They are a new calculation. closure.py examines episode status immediately before each return and at each observed block up to the deadline. Closures are distinct from new starts.
- kernels.py independently reconstructs the two scalar baselines. Rolling MMD matches the reported development aggregates. NEWMA_m and NEWMA_4m use bootstrap trajectories of length m and 4m respectively. Each uses a fixed draw of 200 frequencies and phases for each path seed, a common starting state estimated from the fitting sample and an update over all calibration observations. Neither reproduces the archived NEWMA aggregate. These comparisons evaluate the sensitivity of the reconstructed runs only.
- target_check.py uses the same recorded rankings for both definitions of the Air Quality target. The three independently rerun rankers in external_sensitivity.py use the same four fit blocks as the monitor and the current confirmation block. The forest rerun with three folds obtains 202 exact sets for the original target. Main Table 7 reports 204 from the original experiment. These results have separate provenance.
- extension.py uses the archived Gaussian/AR inputs. The earlier-fit matched rolling control reuses the exact implementation from experiments.mixtures. Roll+Readout uses four-block Rolling for timing and component-conditioned KS and pairwise scores for both reports. It fits the latest four blocks for its recent report. The historical comparison always fits on blocks 0 to 3. The inputs are truncated after block 28, the common scoring deadline, so no full-stream workload is inferred from these runs. The full-stream digest is used for input verification. The 60 controls are shared across the two panels. verify_extension.py independently checks stored alarm matches, feature recovery and the four new Figure 3a cells.


## Targeted checks for Tables 9 to 11

Run the two commands below in this directory. They use only the stored ledgers and write derived files under build.

    python check_controlled.py
    python check_real.py

The corresponding outputs are reference/controlled_check.txt and reference/real_check.txt. The output formatting may depend on the pandas version. The scripts require assertions to be enabled.

Table 9. t9_paths contains the rankings and target sets used for the own-alarm counts. The Aligned, Rolling2 and RollingH names refer to LEDD-MS, Roll-2 and Hybrid. In the mixture records, relation denotes a local correlation change. t9_local and t9_same_rule hold the fixed-alarm outcomes. t9_readout contains the four-block Rolling comparisons at timely mixture alarms. The matched eight-block policy is coded chronological in t9_matched. The two component-conditioned comparisons on additional families are a follow-up at archived times. The stratified paired intervals keep all continuations of a history together. Provisional signals in t9_provisional are evaluated separately. The evidence files cover the extra size-free and post-renewal checks in Supplements S7 and S8.

Table 10. t10_results contains original starts, times, references and test identifiers for the nine rules. The script checks the development input fingerprints and recalculates F1 and second hits from the start times. For stationary streams it counts starts and streams with at least two starts. t10_cutoffs and cutoffs give the separate sensitivity grid. FisherOnly denotes SumOnly.

Table 11. t11_stream contains alarm availability times in zero-based rows. t11_trace gives block ranks, recorded renewal actions and episode states. t11_markers contains the recorded timing markers. The script reconstructs LEDD-MS episode states conditional on the recorded ranks and actions. It then repeats one-to-one matching and circular shifts for LEDD-MS, Fixed, Rolling and ABCD-PCA. MMD and NEWMA have aggregate counts only in this check. The program calculates their pooled scores from those counts. The chronological checks do not rerun feature extraction, reference fitting or scoring on raw signals. The post-hoc HAPT grouping uses the preceding LEDD-MS state for both methods. The example in t11_example is a distance decomposition at reference renewal, separate from feature-level ground truth.

To regenerate the additional-family readout and the full LEDD-MS replay on the two mixture gaps, run the following commands. No real sensor inputs are required.

    python extra_readout.py
    python gap_audit.py --workers 1

These commands write build/extra_readout.csv and build/gap_audit.csv. Corresponding snapshots are in reference. The first command validates each generated stream fingerprint and the historical ranking at each timely alarm. The second checks the 2,160 continuations, including the 720 controls across both gaps, against reference/mixtures.csv.gz. It validates fingerprints, starts, active counts and dual recovery. Changes to the number of workers do not alter the path seeds.

## Comparability and deadline checks (Supplement S4 and Table S12)

Run the following from the directory containing this file, using the same environment as above.

    python comparability.py
    python deadline.py --summary

Compare the printed output with reference/comparability.txt and reference/deadline.txt. The first command also writes build/clock_sensitivity.csv and build/clock_by_record.csv. The sensitivity files add marker types for DAMADICS, recorded alarm times for additional block sizes and aggregate Dynamic Gas timing counts. Times and block indices start at zero. An alarm time is the row at which it becomes available. The elapsed rule uses a half-open interval starting at the marker and ending 300 rows later on HAPT or 750 rows later on INSECTS. The primary and extended block rules end just after the third and seventh block ends, respectively. Only complete windows after initialisation are eligible. Fixed duration at a different block size can change eligibility. The paired HAPT interval resamples participants jointly across the two methods. These checks use saved event records, without refitting models on the raw recordings. The same script counts recent feature selections with a separate target set per path. These counts differ from exact recovery of both sets.

For the post-hoc mixture extension, run

    python deadline.py --workers 1
    python validate_cases.py

The first command writes build/deadline.csv.gz. More workers can be used for independent histories. Both policies see the same rows. Each of 360 histories has three continuations, giving 2,160 records across the two policies. The first intervention starts at block 16 and the second, when present, at 22. Blocks 25 to 28 continue the same intervention on further draws from the original generator. The program verifies the original input digest and the recorded decisions up to block 24. LEDD-MS is refitted. For the eight-block rolling policy with earlier fitting (chronological), the saved ranks up to block 24 reconstruct the episode state, then the four additional blocks are scored. The first start within the scoring window determines recovery. A value of -1 in t means there was no such start through block 28. The fields recent and cumulative are ordered rankings. Exact recovery uses the annotated set sizes. Exclusive counts require that the first-change-only continuation has no start in the same window. The validation program independently rebuilds all three continuations for one fixed history per context and runs both policies from initialisation, including the rolling prefix. It checks fingerprints, starts, active counts and rankings against reference/deadline.csv.gz. The primary table retains the original deadline.
