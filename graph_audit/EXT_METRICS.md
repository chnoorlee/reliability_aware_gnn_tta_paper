# Pooled and annual release comparisons

The evaluation extends an existing experiment whose earlier outcomes were known. Each menu has one incumbent (action 0) followed by five fixed alternatives (actions 1 through 5). No training or choice of menu occurs in the scoring program. Use the input order from the corresponding training protocol.

## Input and execution

Run from a workspace with the graph audit scripts, NumPy, SciPy, and verified predictions and labels. Keep a separate output directory per run. For each complete group execute the following commands, substituting the group name. Four workers are shown. Any consistent worker count between one and the number of menus partitions the work identically by menu.

```bash
set -eu
group=pooled_twitch
for part in 0 1 2 3; do
  python extension_score.py "$group" --part "$part" --workers 4
done
```

Each input `extension/pred/GROUP/TARGET_SEED.npz` holds an integer `pred` matrix with six rows and one column per release node. The key `y` in the corresponding label file is a binary matrix with one row per node and one column per class. Column index starts at zero. Inputs must use identical node order. Upstream preparation and prediction inventories establish this correspondence. This scorer checks dimensions, class range, label schema and the inventory of target and seed pairs. All groups use seeds 11, 17, 23, 31, 47.

| GROUP | TARGET | Label path | Classes | Menus |
|---|---|---|---:|---:|
| pooled_twitch | DE, ENGB, ES, FR, PTBR, RU | `prepared/twitch/TARGET_y.npz` | 2 | 30 |
| pooled_citation | ACMv9, Citationv1, DBLPv7 | `prepared/citation/TARGET_y.npz` | 5 | 15 |
| rolling | 2016, 2017, 2018, 2019, 2020 | `extension/year_labels/TARGET_y.npz` | 40 | 25 |

Each worker writes a new `extension/scores/GROUP/PART.csv` in exclusive creation mode. Before aggregation, verify disjoint shards and exactly one row for every group, target, seed, method and relevant budget. There are 63 rows per pooled menu, 56 per annual menu and 4,235 initial rows overall. In a second pass on the annual menus run the same command for rolling with --refresh. This swaps rows 0 and 1 before scoring. It uses the same rolling seed and ordered samples and adds 1,400 rows under refreshed, giving 5,635 total. Rows 2 through 5 always denote the original actions.

## Sampling and decisions

Each menu uses the first eight bytes of the SHA-256 digest of the UTF-8 string `GROUP|TARGET_SEED|extension|1227` as a little-endian integer seed for NumPy's default generator. Sample 512 orders without replacement within each order from the sorted union of disagreement nodes. Then draw 512 such orders from the whole release. Each order stops at 1,024 or the frame size, whichever is smaller. The budgets 16, 32, 64, 128, 256, 512 and 1,024 use separate fixed prefixes. These prefixes are dependent. No sequential testing guarantee follows. Every method with the same sampling frame reuses the identical draw at a given index.

The finite test and Holm adjustment use `audit.pvalues` and `audit.holm` at 0.05 per menu and preselected budget. For Twitch each disagreement is decisive. In the other groups a disagreement may tie. A paper is correct if the predicted class belongs to its full valid set. When ranking passing candidates, estimate the total gain as the population disagreement size times the sample difference in correct counts divided by the number of sampled disagreements, with zero for no observations. Keep the incumbent if no candidate qualifies. Resolve ties by the original action order.

| Method | Sample | Decision |
|---|---|---|
| union | Disagreement union | Finite test with Holm |
| uniform | Whole release | Same finite test with Holm |
| binomial | Disagreement union | Fair-binomial upper sign tail with Holm, setting the tail to one for non-majorities |
| emp_union | Disagreement union | Largest sampled correct count among the six actions |
| emp_all | Whole release | Largest sampled correct count among the six actions |
| naive | Disagreement union | Largest strictly positive estimated total gain, no test |
| plurality | Whole release | Always predict the class with the most votes, counting each valid class once per sampled node and breaking ties by first class index |
| expanded | Whole release | In pooled collections only, append one action per class always predicting that class. Apply finite tests and Holm to all five plus the added candidates. Their union is the whole release. |
| source, fixed_1 through fixed_5 | None | Always select the indicated action |
| oracle | Full outcomes | Best of the six original actions in hindsight, ties favoring earlier actions |

The empirical methods favor the incumbent on a tie for best sample accuracy. Plurality is a decision to replace, even when the fitted incumbent happens to predict the same class throughout. Only the original six actions contribute to the reported oracle. Expanded and plurality can exceed it. The hindsight row has a zero budget and cost as a bookkeeping convention and is infeasible without the outcomes.

## Field dictionary

* `group, panel, target, seed, n, method, budget, cost` identify the collection, target-seed menu, destination, fit seed, release size, rule, nominal cap and actual number of distinct labels used per draw. All accuracy comparisons score the entire release, including sampled nodes.
* `source_acc, best_constant, accuracy` are percentages for the incumbent, best constant using all outcomes and selected decision, respectively. `oracle, gain, mcse` are the hindsight gain, mean realized gain and Monte Carlo standard error of the mean realized gain in percentage points relative to the incumbent. The hindsight value uses the original six actions only.
* `union_fraction` is the share of the release where some original alternative differs from the incumbent. `reuse` is the sum of the five disagreement set sizes divided by union size, zero on an empty union.
* `draws` is 512 for sampled procedures and one for fixed and hindsight actions. `replaced, nonpositive, harmed, improved` count decisions to replace, replacements with zero or negative gain, losses strictly larger than one percentage point and gains strictly larger than one percentage point. `cover, false, harm, improve` divide each of these counts by all draws, giving unconditional fractions. Integer comparisons exclude exact one-point changes from the large-change events.
* `pick_0` through `pick_5` count selections of each original action. `pick_constant` counts explicit constant actions only. The seven counts sum to `draws`.
* `union_diff, union_diff_mcse` are the mean difference in percentage points of Union minus the current rule and its Monte Carlo standard error. For rules on a different frame the samples are distinct, paired by draw index. Both fields are empty at budget zero.

For a sampled menu, divide the sample standard deviation of draw-level gains or paired differences by the square root of 512. When taking a simple mean over menus, take the square root of the sum of squared menu standard errors and divide by the number of menus. These errors describe simulation noise conditional on the supplied predictions. Repeated seeds and overlapping histories do not establish the variability across future deployments.
