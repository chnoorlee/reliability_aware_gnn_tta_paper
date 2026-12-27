# Joint accuracy and illicit recall on Elliptic

This exploratory comparison was added after observing recall losses in the
accuracy-only results. No retraining, menu changes or budget tuning. Run
`python -m pytest -q test_joint.py` and `python joint.py` after referee.py
has scored elliptic and carried. Each configuration uses all 75 menus, the
same 512 paired draws per menu and the original 16 + 48 Pilot.

For binary predictions define D as the candidate's predicted positive count
minus the incumbent's on the whole release. The gain G in correct count is
twice the change in true positives minus D. When positives exist, improving
accuracy while preserving or improving recall is exactly G >= L, where
L = max(1, -D). This threshold uses only frozen predictions. With pilot sum
a, d remaining disagreements and W wins among them, the null implies
W <= floor((d - a + L - 1)/2). Use this upper bound in the binary
hypergeometric test at .05, conditional on the same pilot. A bound below the
observed wins makes the null impossible. A bound at least d gives no evidence.
This is one composite test on one fixed release, with no guarantee across
releases. The post hoc comparison is descriptive.

Under review/joint, menus.csv records matched decision summaries and
summary.csv gives equal-menu averages. Accuracy and recall are percentages,
gain and its Monte Carlo errors are in percentage points, and pair_se compares
gain with the accuracy-only Pilot. Rates are fractions. Invalid is the rate
of switches gaining no accuracy or reducing recall. Compromise requires an
accuracy gain and a recall loss. Avoided counts how many recall losses the
joint rule prevented relative to Pilot. Count columns are summed across
menus. Simulation errors condition on the fixed data and fits.
