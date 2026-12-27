# Testing graph neural network updates with a shared budget of node labels

This directory is independent of the historical artifact in the repository root. It contains the study protocol, CPU training code, finite-population tests, simulation, checks and figure generator. The public code does not include the draft manuscript, node labels, third-party archives, checkpoints or predictions.

## Scope

One menu freezes a source decision vector and its alternatives on one specified set of target nodes. Query a fixed number of node labels without replacement. The null for each alternative is that its total correct count on the full set is no greater than the source's. The Holm-adjusted decision controls the probability of choosing any non-improving alternative per fixed menu and prechosen budget. The theorem does not cover optional stopping, a stream of future nodes, or decisions restricted to unqueried nodes. Full labels are available to the offline evaluator. Only sampled labels enter the audit decision.

See [the study plan](PLAN.md), [reserved allocations](RESERVE.md), [engineering amendment](ENGINEERING.md) and [diagnostics](DIAGNOSTICS.md). These are internal records. Previously inspected collections are identified in the plan. Keep the fresh and historical studies separate. `fit.sh` is the superseded pilot. Use `study.sh` for the fresh fits.

## Follow-up experiments

For the pooled full-feature benchmarks, rolling ogbn-arxiv releases, single-update power, active comparison and histogram replay, see [RUN_EXTENSION.md](RUN_EXTENSION.md). These experiments can be reproduced independently of the original temporal logits.

For two-stage confirmation, matched finite-population tests, the approval decomposition and Elliptic time steps, see [RUN_REVIEW.md](RUN_REVIEW.md), [REFEREE.md](REFEREE.md), [ELLIPTIC.md](ELLIPTIC.md) and [JOINT.md](JOINT.md).

## Reproduction

Use an isolated directory copied from this folder on Linux with Bash, GNU coreutils and Python 3.12.3. The recorded CPU run used torch 2.8.0+cu128, NumPy 2.4.6, SciPy 1.18.1, pandas 3.1.2 and Matplotlib 3.11.2. Install pytest for the checks. The CUDA build of PyTorch runs on CPU here. Numerical equivalence across versions or hardware is not guaranteed.

1. Obtain the original [Twitch archive](https://snap.stanford.edu/data/twitch-social-networks.html). The SHA-256 of the version used is `65a6c4c23da23889517734a8c947e522b2f0c7db179559a3904aeb8793d004dc`. The preparation code supports this six-domain layout, including the DE feature filename.
2. Put the three original matrices in `inputs/incoming_citation/` using the case-sensitive names, pinned author URLs and SHA-256 values in [citation_sources.json](citation_sources.json). These are [the authors' ACDNE files](https://github.com/shenxiaocam/ACDNE/tree/b3cafed35a75c5c087d5b1ad5667a6bfaee19992/ACDNE_codes/input). A correct answer may be any one of the listed classes.
3. Execute the following from the fresh directory. Replace the archive path. Keep the log redirection because scoring checks the completion line. Each long-running command should run in a logged, persistent shell. Check its exit status before proceeding.

```bash
set -euo pipefail
python twitch_io.py prepare --archive /path/to/twitch.zip --out inputs/data
python check_inputs.py
python -m pytest -q test_audit.py
bash study.sh 10 >fit.log 2>&1
bash score.sh fresh 10 >fresh.log 2>&1
bash diagnose.sh twitch
bash diagnose.sh citation
python fresh_summary.py
```

This produces all 360 fresh menus and their replays in `tables/{twitch,citation}`. Each worker writes separate CSV files. `fresh_summary.csv` validates and summarizes both new collections without requiring the historical archive. The script checks inventories and input hashes before scoring. Source models use source-only validation, with one seed fixing both a split and model initialization. The five candidates are stats, affine, proto, smooth and full. None can read the destination labels during construction. Label preparation and evaluation are separate from model fitting.

For a fresh-only run that also reproduces the source-strength and incumbent checks, use `python fresh_summary.py --with-panels` in place of `python fresh_summary.py` in the sequence above. Then run `python sensitivity.py` and `python anchor.py`. This option creates a partial `report/` with an explicit marker. Use a separate workspace for the full report below.

## Archived study and full report

Importing the temporal study requires the corresponding original deterministic archive under the digest recorded in `temporal.py`. It is an earlier project's output. Downloading the [OGB graph](https://ogb.stanford.edu/docs/nodeprop/) alone cannot recreate the original logits. The archive is not included in this repository. Use the following commands only with access to that archive. The full report deliberately fails on an incomplete collection.

```bash
bash score.sh temporal 4 /path/to/neurocomputing_multiclass_2026-09-10.zip >temporal.log 2>&1
bash diagnose.sh temporal
for group in twitch citation temporal; do
  sha256sum -c --quiet "$group-replay/tables.sha256" "diagnostics/$group/design.sha256" "diagnostics/$group/out.sha256"
done
python summarize.py
python exhibits.py
python sensitivity.py
python paired.py
python anchor.py
sha256sum --quiet -c exhibits/manifest.sha256
```

The report contains a field dictionary and full menu-level outcomes. Each budget uses 512 independent orders per menu with shared prefixes across budgets. The diagnostics reconstruct the 64-query Union actions from compact sign codes and compare every action and all recorded choice rates. These checks share the statistical test implementation. The exhaustive small-count test independently enumerates feasible tails. A reproducer should compare numerical tables and menus before comparing file bytes. Inputs containing timestamps, platform-specific renderer output and logs may differ.

## Additional diagnostics and report reconstruction

Two post hoc scripts analyze the original menus and decisions. `sensitivity.py` compares the original model with the best constant answer on each fresh destination, using all destination outcomes only to form descriptive groups. Rates and accuracies are fractions. `paired.py` reconstructs the 64-query draws from the private diagnostic arrays, verifies the choices against the original frequencies, and compares the finite test with three alternatives. Its gain differences are primary minus comparator in percentage points.

A separate post hoc stress test changes the incumbent to Statistics on the fresh menus. See [the design](ANCHOR.md). `anchor.py` checks the new incumbent and oracle against the original measurements. It uses four worker processes. `anchor/summary.csv` reports accuracy in percent, gains and Monte Carlo errors in percentage points and event rates as fractions. Under `paired/` and `anchor/`, menu files allow direct aggregation without any individual node data.

The accompanying review package provides a reporting-only route without the temporal archive. In a new working directory use the scripts and the supplied `tables/` and `diagnostics/` CSV files with their checksums. Run `python summarize.py`, then `python exhibits.py`, followed by `python sensitivity.py --counts sensitivity/target_counts.csv --out reproduced` with the supplied counts. This reproduces the aggregate tables and figures. The per-menu paired counts are supplied separately. Replaying individual draws requires the private arrays or recreating them from predictions.

The [constant-action check](CONSTANT.md) uses `python constant.py` after the fresh-only or full panels have been generated. It compares choosing a single class from 64 random labels with auditing the original and expanded action sets on those same samples. The script writes menu-level and aggregate results in `constant/`. This is a post hoc comparison.

## Integrity and storage

Use an empty workspace per run. A stopped run can contain partial files. Preserve it for inspection. Avoid reusing partial files as replacements in the scoring matrix. Keep generated inputs, labels, prediction arrays and private diagnostic arrays outside public version control. Historical results in the repository root are a different experiment using a different policy.
