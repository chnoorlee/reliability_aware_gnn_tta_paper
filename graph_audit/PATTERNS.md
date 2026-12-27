# Replaying the archived temporal comparison

The public histogram supports a new simulation of **Union** and **All**
on the 20 fixed historical menus. These are the 2018 and 2019+ windows,
two encoders and five training seeds. The primary budget is 64. The replay
also reports 16, 32, 128 and 256 as separate fixed looks using shared
prefixes of 512 random orders per menu and sampling scheme.

## Reviewer route

Use Python, NumPy and SciPy as in the study README. Keep `patterns.py`,
`audit.py` and `summarize.py` together. Run the following with the supplied
histogram and a new output directory.

```bash
python patterns.py replay temporal_patterns.csv --out pattern_replay
```

If the original `tables/temporal/panels_*.csv` files are available, append
`--root /path/to/study` to check the exact full-menu quantities as well.
This option needs only the original panel tables for the replay.

The output contains 200 menu estimates in `menus.csv` and 10 equally
menu-weighted estimates in `summary.csv`. Select `budget=64` and methods
`union` and `uniform` (All). Gain, oracle and gain MCSE are in accuracy
percentage points. Coverage, nonpositive replacements (`false`), losses
strictly above one point in magnitude (`harm`) and improvements strictly
above one point (`improve`) are unconditional fractions. The `pick_*`
columns are aggregate action frequencies. Monte Carlo errors condition on
the same fixed menus. The independent simulation can differ from the
published estimates. Its reproducible stream uses the first eight bytes
of SHA-256 of `temporal-patterns-v1|<panel>` as a little-endian integer.

## What the histogram preserves

Each row contains the menu name, the joint outcome codes for T3A, Tent
and full entropy in that order, and a positive count. Absent cells have
count zero. The encoding follows `diagnostics.py`.

| Code | Candidate relative to the source |
|---|---|
| 0 | Same decision |
| 1 | Different decision, both incorrect |
| 2 | Only the candidate correct |
| 3 | Only the source correct |

In this single-label task a loss cannot co-occur with a win or a
changed tie. Each feasible triple can therefore be realized with just
three artificial classes. Assign the source class 0. The correct class
is 0 for triples with a loss and 1 otherwise. Candidate classes for
codes 0, 1, 2 and 3 are respectively 0, 2, 1 and 1. The all-agreement
cell leaves absolute source correctness unspecified. Synthetic vectors
exist only in memory and are checked against every expanded outcome.

The script expands cells in lexicographic order. Union draws uniformly
without replacement from tuples with a nonzero entry. All draws from
the entire population. Permuting rows preserves the law of sampled
tuples under either design, including overlap among candidates and
dependence across budget prefixes. These tuples determine the
disagreement counts, decisive hits, wins, Holm decisions, tie breaking
and selected full-menu gains used by `audit.replay`. The original row
order and individual draws are lost. Aggregate counts cannot recover
source accuracy, logits, entropy or vote diversity, graph neighborhoods,
cross-menu node correspondence, or the training process. This route
does not evaluate the separate rolling-year experiments.

## Archive custodian route

Run after the verified temporal scoring and diagnostic stages. The
study root contains `diagnostics/temporal/private_0.npz` through
`private_3.npz` and the original `tables/temporal/panels_*.csv` files.

```bash
python patterns.py export --root /path/to/study --out temporal_patterns.csv
python patterns.py replay temporal_patterns.csv --root /path/to/study --out checked_replay
```

Export checks the menu inventory, cohort sizes, candidate changes
(equivalently agreements), candidate gains, total changes and changed
ties, union size, full-only changes and oracle gain against the original
panel tables. The all-agreement count equals cohort size minus union size.
The optional replay check repeats these comparisons from the saved CSV.
Only the aggregate CSV and the replay summaries are intended for sharing.
Keep the private shards outside the release. Individual rows, node IDs,
class labels, predictions and logits are omitted. Counts are exact,
including rare patterns, with no formal privacy guarantee.
