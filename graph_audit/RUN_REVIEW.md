# Shared or focused review

These additions follow the pooled and annual experiments. The two design records, REFEREE.md and ELLIPTIC.md, are internal plans. No public preregistration is claimed. The primary Pilot split is 16 + 48. The widths 8 and 32 at cap 64 were added after inspecting the earlier four settings. Elliptic caps 8, 16 and 32 with a quarter for the pilot were added during fitting. These sensitivity analyses do not select the reported primary rule. JOINT.md specifies a separate, post hoc binary objective added after examining recall on Elliptic. The same draws and nominations are used.

## Verify supplement 3 without node data

Use a clean Linux directory containing the extracted review_confirmation.zip archive. Versions used were Python 3.12.3, NumPy 2.4.6, SciPy 1.18.1, pandas 3.1.2, Matplotlib 3.11.2, pytest and, for fitting only, PyTorch 2.8.0+cu128 on CPU. Byte comparisons assume the recorded environment and file formats.

```bash
set -euo pipefail
sha256sum -c --quiet FILES.sha256
mkdir verify
cp *.py verify/
cp -r review verify/
mv verify/review/report verify/supplied
(cd verify
 python -m pytest -q test_confirmation.py test_decompose.py test_joint.py
 python - <<'PY'
import pandas as pd
from joint import aggregate
x = pd.read_csv("review/joint/menus.csv")
assert len(x) == 300 and not x.duplicated(["group","target","seed","method"]).any()
pd.testing.assert_frame_equal(aggregate(x), pd.read_csv("review/joint/summary.csv"),
                              check_dtype=False, rtol=1e-10, atol=1e-10)
PY
 python review_report.py
 python review_figure.py)
for f in review/report/*.csv; do cmp "$f" "verify/$f"; done
```

This regenerates six summaries and Figure 4 from per-menu records. It verifies menu and cost inventories, choice mixtures, single-candidate probabilities, graph contrasts, histograms and selected checks across scripts. It does not regenerate individual draws. The logged 28-test suite also included tests from the earlier study. The three test files above cover the new methods, including the six separate joint-rule tests. The joint table is checked by aggregating 300 menu-policy rows. The envelope tests enumerate 33,915 unknown-tie and 6,783 binary cases.

## Rebuild the underlying decisions

In another, clean study directory, follow RUN_EXTENSION.md through the pooled and rolling fits, scoring, Single and previous-winner history runs. Use the Python files and three design records from the third supplement in the same directory. Leave the supplied review directory out of this fresh run. Follow ELLIPTIC.md for the three public inputs. The zip URLs on the PyG mirror end in elliptic_txs_features.csv.zip, elliptic_txs_classes.csv.zip and elliptic_txs_edgelist.csv.zip. Check the uncompressed file digests against review/elliptic/manifest.json in the supplement. Use a persistent, logged shell.

```bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
python elliptic_fit.py
python decompose.py
groups="pooled_twitch pooled_citation rolling refreshed history elliptic carried"
python referee.py $groups
python review_caps.py $groups
python joint.py
python review_report.py --original
python review_figure.py
```

The last report check uses extension/scores and extension/history/parts from the second study. It compares choice counts and gains for Union, binomial and empirical selection on the 115 earlier menus. Hardware and software differences can change fitted predictions. No predictions, transaction IDs or source graphs are included.

## Reading the records

* In the command order above there are 30, 15, 25, 25, 20, 75 and 75 menus. These reuse predictions under different incumbents. The historical policies in rolling and refreshed cover 2017–2020 only. Match those 20 menus before comparing methods. Elliptic has a historical choice from step 34 onward for all 75 test menus in each configuration.
* Each scores file gives one menu and policy per row. The menu key is group, target and seed. The incumbent comes first, followed by the other five in original order. prob0 through prob5 refer to this reordered menu. The fixed names, single.row, incumbent and prior always refer to original indices. Historical ties use original order. In carried, a positive oracle means the preceding winner has been strictly overtaken.
* Accuracy and recall are percentages. Gain, oracle and Monte Carlo errors are percentage points. pair_se uses the difference from Union except in review/joint where pair_se and changes refer to Pilot. See JOINT.md for the joint outcome fields. cover, np, harm and compromise are probabilities of switching, switching without a positive gain, losing strictly more than one point, and gaining accuracy while losing illicit recall. Changes count decisions differing from Union. Residual counts exclude reviewed nodes from scoring. A nonpositive residual switch includes a tie even after a census. Missing fields indicate inapplicable or uncomputed diagnostics.
* Each histogram pattern has five digits after x. The symbols 0, 1, 2 and 3 denote unchanged, loss, tied disagreement and win. The single files integrate over all draws. The counts files compare matched actions. The graphs file compares each graph model against the corresponding local model. The caps files contain split and budget sensitivity. The decomp files follow the original nominated candidate. Their probability fields are fractions. The report directory groups menus with equal weights. Simulation errors condition on all predictions and labels.
