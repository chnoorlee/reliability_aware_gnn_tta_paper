# Reproducing the follow-up

The follow-up changes the source models and menu of updates. It is a response to earlier outcomes. The fixed-noise active selector and the comparisons of all possible nominations are secondary checks. The full procedures are in EXTENSION.md, POOLED.md, EXT_METRICS.md, SINGLE.md, STRATA.md, NOMINATIONS.md, ACTIVE.md, [HISTORY.md](HISTORY.md), PATTERNS.md and [LAG.md](LAG.md).

## Reporting without individual records

Unpack the extension review archive into a fresh working directory. Verify its manifest, then copy the indicated files into a clean directory before computing summaries. Use Linux and Python 3.12.3 with NumPy 2.4.6, SciPy 1.18.1, pandas 3.1.2 and Matplotlib 3.11.2. The full training route also uses PyTorch 2.8.0+cu128 in CPU mode. Inputs are never fetched by the scripts.

```bash
set -euo pipefail
sha256sum -c --quiet FILES.sha256
mkdir -p verify/extension/{active,history}
cp *.py temporal_patterns.csv verify/
mkdir -p verify/lagged
cp lagged/{inventory.json,draws.csv} verify/lagged/
cp -r extension/{scores,single} verify/extension/
cp -r extension/active/parts verify/extension/active/
cp -r extension/history/parts verify/extension/history/
(
  cd verify
  python extension_report.py
  python active.py --report
  python history.py --report
  python lag.py --report
  python patterns.py replay temporal_patterns.csv --out pattern_replay
)
for item in extension/report/*.csv extension/active/*.csv extension/history/*.csv lagged/{summary,years,matched}.csv pattern_replay/*.csv; do
  cmp "$item" "verify/$item"
done
```

This regenerates the main follow-up tables, leave-one-target-out diagnostics, active comparison, previous-winner comparison, budget figure and a separate simulation of the original temporal menus. Font availability and package versions can affect file bytes. Use the supplied menu and class tables to inspect additional diagnostics. New subgroup scoring requires predictions and labels. The checksums in logs record the original design, inputs and intermediate files used for that run. Some intermediate files are intentionally absent from the archive. FILES.sha256 covers the distributed files.

## Training and scoring from public inputs

Use a separate clean copy of the scripts. Use the Twitch and ACDNE instructions in the [study README](README.md), through preparation of the original input files. Obtain [ogbn-arxiv](https://ogb.stanford.edu/docs/nodeprop/) and put the six original compressed CSV files directly in raw/ as listed in ogb_raw.sha256. Do not unpack or recompress the CSVs. Run the following in order in a logged persistent shell. The preparation calls use the same source data as the initial study. Omit them only when reusing its verified prepared arrays. No historical prediction archive is needed for these new fits.

```bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
python check_inputs.py
sha256sum -c ogb_raw.sha256
python -m pytest -q test_audit.py test_single.py test_active.py
python train.py twitch prepare
python train.py citation prepare
python snapshots.py
python extension_check.py --stage snapshots
python pooled.py --part 0 --workers 1
python rolling.py --part 0 --workers 1
sha256sum extension/pred/*/*.npz > predictions.sha256
test "$(wc -l < predictions.sha256)" -eq 70
sha256sum -c --quiet predictions.sha256
for g in pooled_twitch pooled_citation rolling; do
  python extension_score.py "$g" --part 0 --workers 1
done
python extension_score.py rolling --refresh --part 0 --workers 1
for g in pooled_twitch pooled_citation rolling refreshed; do
  python single.py "$g"
done
python extension_report.py
python strata.py
python nominations.py
python active.py --part 0 --workers 1
python active.py --report
python history.py --part 0 --workers 1
python history.py --report
python extension_check.py --stage decisions --all-seeds
python lag.py
python lag.py --report
```

The reported run uses five workers per training script and three per scoring and active script. To parallelize an individual command, change --workers to the number of workers and launch a process per --part from zero up to that number minus one. Wait for all processes to finish successfully before moving to the next command. A change of worker count changes the CSV partitions. Use explicit menu keys when comparing runs. In the active simulation the noise values enter the seed as the strings 0.4, 0.3 and 0.45.

## Reading the outputs

* The 45 pooled matrices and 25 annual matrices produce 95 reference-specific menus. Annual comparisons use the same predictions twice. Each group is summarized separately. All caps are fixed looks on shared prefixes. Score files contain 5,635 method-by-menu-by-cap records including fixed actions.
* The 665 exact adoption calculations for the nominated single action have zero Monte Carlo error. In nominations, five hypothetical policies each receive their own budget. The preceding-year rule covers just 2017 through 2020. Use the matched historical summaries in strata for comparisons.
* The post hoc history analysis uses 2016 for initialization and yields 840 rows from 20 later menus. Its report requires all five years of rolling scores. The release version adds consistency checks to the original report. The follow-up archive keeps the original history script and design in as_run/ for comparison with logs/history_design.sha256.
* The lagged controls use new linear fits on ten deterministic year-by-lag menus. The archived lag files in as_run/ preserve the original design and scoring program. The release report additionally checks the size of the nomination and writes matched.csv. For historical-run digests, use as_run versions of lag.py, LAG.md, history.py and HISTORY.md.
* The active files contain 285 reference-by-menu-by-noise records for the 64-label cap. The report validates every action count against the corresponding fixed-action gain. In all follow-up summaries, accuracies are percentages, gains and their Monte Carlo standard errors are percentage points, and event rates are fractions. A leave-one-out row removes the destination or year from aggregation only.
* The separate original temporal replay uses joint outcome counts and a new random stream. See PATTERNS.md for the information retained and lost. It does not supply another independent dataset.
