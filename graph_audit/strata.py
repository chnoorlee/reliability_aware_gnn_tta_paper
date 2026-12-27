"""Post-decision diagnostics in STRATA.md. Run python strata.py after extension_report.py.

Accuracy, mean recall and macro F1 are percentages, with gains in points.
recall_harm is the probability of a loss strictly above one point of mean
recall. recall_harm_acc_positive is the joint probability of this event and
strictly positive accuracy gain. Class averages use classes present in truth.
Explicit constant rules omit F1 and require full support for mean recall.

Group summaries weight targets equally after averaging fit seeds. Historical
summaries restrict every method to 2017-20. Empty neighbor bins remain visible
in the target table and contribute no weight to the corresponding mean. The
0_to_4 bin overlaps the first two bins. No decision is refitted within a bin.
"""
from fractions import Fraction
import hashlib

import numpy as np
import pandas as pd

import audit
from extension_report import FIXED, GROUPS, KEY, PICKS, REPORT, check, equal, validate
from extension_score import BASE, BUDGETS, ROOT, load_inputs


OUT = ROOT / "strata"
ANNUAL = ("rolling", "refreshed")
POLICY = ["method", "budget"]
SCORES = ["source_acc", "accuracy", "gain", "acc_positive", "source_recall", "mean_recall",
          "recall_gain", "recall_harm", "recall_harm_acc_positive", "source_f1", "macro_f1",
          "f1_gain"]
BIN_SCORES = ["source_acc", "accuracy", "gain"]


def action_metrics(pred, truth, classes):
    matrices = np.stack([np.bincount(classes * truth + row, minlength=classes**2)
                         for row in pred]).reshape(BASE, classes, classes)
    support = matrices[0].sum(1)
    present = support > 0
    tp = matrices.diagonal(axis1=1, axis2=2)
    # Use rational arithmetic for the strict one-point event, including ties.
    recall = [sum(Fraction(int(a), int(b)) for a, b in zip(row[present], support[present]))
              / int(present.sum()) for row in tp]
    recall.append(Fraction(1, classes))
    harm = np.array([100 * (r - recall[0]) < -1 for r in recall])
    denom = matrices.sum(1) + support
    f1 = (200. * tp[:, present] / denom[:, present]).mean(1)
    return support, tp.sum(1), 100 * np.array(recall, dtype=float), harm, f1


def neighbor_bins(target, n, classes):
    with np.load(ROOT / "snapshots" / f"release_{target}.npz") as data:
        vote = data["vote"]
    check(vote.shape == (n, classes) and np.isfinite(vote).all() and (vote >= 0).all()
          and (vote == np.floor(vote)).all(), f"Invalid prior votes for {target}")
    h = vote.sum(1, dtype=np.int64)
    return {"0": h == 0, "1_to_4": (h > 0) & (h < 5), "5_plus": h >= 5, "0_to_4": h < 5}


def plurality_counts(target, seed, pred, truth, classes):
    """Recover the annual plurality class split for subgroup accuracy only."""
    salt = f"rolling|{target}_{seed}|extension|1227".encode()
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(salt).digest()[:8], "little"))
    union = np.flatnonzero((pred[1:] != pred[0]).any(0))
    audit.orders(rng, union, audit.REPS, max(BUDGETS))
    ids = audit.orders(rng, np.arange(len(truth)), audit.REPS, max(BUDGETS))
    offsets = classes * np.arange(audit.REPS)[:, None]
    result = {}
    for cap in BUDGETS:
        labels = truth[ids[:, :cap]] + offsets
        votes = np.bincount(labels.ravel(), minlength=audit.REPS*classes).reshape(-1, classes)
        result[cap] = np.bincount(votes.argmax(1), minlength=classes)
    return result


def policies(rows, single, totals, support, plurality, previous):
    """Yield menu probabilities and a separate probability for explicit constants."""
    n = support.sum()
    correct = totals > totals[0]
    for row in rows.itertuples(index=False):
        method = row.method
        counts = np.array([getattr(row, key) for key in PICKS[:BASE]])
        if method in FIXED:
            j = int(totals.argmax()) if method == "oracle" else FIXED.index(method)
            check(counts[j] == 1, f"Wrong fixed decision for {row.panel} {method}")
        equal(row.source_acc, 100 * totals[0] / n, row.panel)
        weights = counts / row.draws
        constant = row.pick_constant / row.draws
        positive = (row.replaced - row.nonpositive) / row.draws
        extra = positive - weights @ correct
        check(-1e-12 <= extra <= constant + 1e-12, "Constant event counts")
        if method == "plurality":
            equal(constant, 1., "Expected an explicit constant")
            if plurality is not None:
                selected = plurality[row.budget]
                equal(selected.sum(), row.draws, "Plurality draws")
                equal(selected @ support * 100. / (n * row.draws), row.accuracy, "Plurality")
                equal(selected @ (support > totals[0]), row.replaced - row.nonpositive,
                      "Plurality accuracy improvements")
        elif not constant:
            equal(100 * (weights @ totals) / n, row.accuracy, "Recomputed accuracy")
        yield method, row.budget, weights, constant, positive, row.gain
    check(set(single.budget) == set(BUDGETS) and len(single) == len(BUDGETS), "Single budgets")
    for row in single.itertuples(index=False):
        check(row.action == (1 if row.group == "rolling" else 3) and 0 <= row.cover <= 1,
              "Single nomination")
        weights = np.zeros(BASE)
        weights[0], weights[row.action] = 1 - row.cover, row.cover
        equal(100 * (weights @ totals - totals[0]) / n, row.gain, "Single accuracy")
        yield "single", row.budget, weights, 0., weights @ correct, row.gain
    if previous is not None:
        j = int(previous.argmax())
        weights = np.eye(BASE)[j]
        yield "historical", 0, weights, 0., float(correct[j]), 100*(totals[j] - totals[0])/n


def balanced(method, weights, constant, positive, support, totals, recall, harm, f1):
    explicit = method in ("plurality", "expanded")
    f = np.nan if explicit else weights @ f1
    if explicit and (support == 0).any():
        r = loss = joint = np.nan
    else:
        r = weights @ recall[:BASE] + constant * recall[-1]
        loss = weights @ harm[:BASE] + constant * harm[-1]
        better = totals > totals[0]
        # A constant's recall is class independent on a full-support release.
        positive_constants = positive - weights @ better
        joint = weights @ (harm[:BASE] & better) + positive_constants * harm[-1]
        check(-1e-12 <= joint <= min(positive, loss) + 1e-12, "Joint event")
    return dict(acc_positive=positive, source_recall=recall[0], mean_recall=r,
                recall_gain=r-recall[0], recall_harm=loss, recall_harm_acc_positive=joint,
                source_f1=f1[0], macro_f1=f, f1_gain=f-f1[0])


def collect():
    raw = validate().groupby(KEY)
    scores, strata, supports, history = [], [], [], []
    for group in ("pooled_twitch", *ANNUAL):
        base = "rolling" if group in ANNUAL else group
        single = pd.read_csv(ROOT / "single" / f"{group}.csv", dtype={"target": str}).groupby(KEY)
        preceding = {}
        for target in GROUPS[group]:
            for seed in audit.SEEDS:
                path = ROOT / "pred" / base / f"{target}_{seed}.npz"
                pred, y = load_inputs(base, target, path)
                if group == "refreshed":
                    pred = pred[[1, 0, 2, 3, 4, 5]]
                truth, (n, classes) = y.argmax(1), y.shape
                metrics = action_metrics(pred, truth, classes)
                support, totals = metrics[:2]
                meta = dict(group=group, target=target, seed=seed)
                if seed == audit.SEEDS[0]:
                    supports.extend(dict(group=group, target=target, label=i, count=v)
                                    for i, v in enumerate(support))
                    bins = neighbor_bins(target, n, classes) if group in ANNUAL else {}
                previous, plurality = None, None
                if group in ANNUAL:
                    plurality = plurality_counts(target, seed, pred, truth, classes)
                    if int(target) > 2016:
                        previous = preceding[int(target)-1, seed]
                        history.append(dict(**meta, previous_year=int(target)-1,
                                            action=previous.argmax(), previous_correct=previous.max()))
                    preceding[int(target), seed] = totals
                actions = {}
                for name, mask in bins.items():
                    hits = (pred[:, mask] == truth[mask]).sum(1)
                    frequencies = np.bincount(truth[mask], minlength=classes)
                    actions[name] = (int(mask.sum()), hits, frequencies)
                key = group, target, seed
                rows = raw.get_group(key)
                check(rows.n.eq(n), "Menu size")
                choices = policies(rows, single.get_group(key), totals, support, plurality, previous)
                for method, budget, weights, const, positive, gain in choices:
                    record = dict(**meta, method=method, budget=budget)
                    acc = 100 * totals[0] / n
                    scores.append(dict(**record, n=n, classes=classes, present=np.count_nonzero(support),
                                       source_acc=acc, accuracy=acc+gain, gain=gain,
                                       **balanced(method, weights, const, positive, *metrics)))
                    if not actions:
                        continue
                    differences = {}
                    for name, (size, hits, counts) in actions.items():
                        chosen = (plurality[budget] @ counts / audit.REPS if method == "plurality"
                                  else weights @ hits)
                        differences[name] = chosen - hits[0]
                        scale = 100 / size if size else np.nan
                        strata.append(dict(**record, neighbors=name, n=size, fraction=size/n,
                                           source_acc=scale*hits[0], accuracy=scale*chosen,
                                           gain=scale*differences[name]))
                    equal(differences["0"] + differences["1_to_4"], differences["0_to_4"], key)
                    equal(100*(differences["0_to_4"] + differences["5_plus"])/n, gain, key)
    return tuple(pd.DataFrame(x) for x in (scores, strata, supports, history))


def aggregate(frame, by_bin=False):
    keys = ["group", *POLICY] + (["neighbors"] if by_bin else [])
    cols = BIN_SCORES if by_bin else SCORES
    info = ["n", "fraction"] if by_bin else ["n", "classes", "present"]
    by_target = frame.groupby(keys + ["target"])
    check((by_target.size() == len(audit.SEEDS)) & (by_target.seed.nunique() == len(audit.SEEDS)),
          "Incomplete target")
    target = by_target[info + cols].mean().reset_index()
    grouped = target.groupby(keys)
    means = grouped[cols].mean()
    means["targets"] = grouped.size()
    means["nodes"] = grouped.n.sum()
    if by_bin:
        means["fraction"] = grouped.fraction.mean()
        means["nonempty_targets"] = grouped.gain.count()
    else:
        # Do not silently drop unsupported cohorts from a constant policy.
        means[cols] = means[cols].where(grouped[cols].count().eq(means.targets, axis=0))
        means["min_present"] = grouped.present.min()
    return target, means.reset_index()


def verify_report(frame, filename, key):
    saved = pd.read_csv(REPORT / filename, dtype={"target": str})
    saved = saved[saved.group != "pooled_citation"]
    merged = frame.merge(saved, on=key + POLICY, how="outer", validate="1:1", indicator=True)
    check(merged._merge.eq("both"), f"Policy inventory in {filename}")
    equal(merged.gain_x, merged.gain_y, f"Accuracy gains in {filename}")
    equal(merged.accuracy_x, merged.accuracy_y, f"Accuracy in {filename}")
    equal(merged.menus, len(audit.SEEDS)*(merged.targets if "targets" in frame else 1),
          f"Target weights in {filename}")


def main():
    scores, strata, support, history = collect()
    target, summary = aggregate(scores[scores.method != "historical"])
    years = ["2017", "2018", "2019", "2020"]
    annual = scores.group.isin(ANNUAL) & scores.target.isin(years)
    hist_target, hist_summary = aggregate(scores[annual])
    check(len(history) == 40 and hist_summary.targets.eq(4).all(), "History comparison")
    bin_target, bin_summary = aggregate(strata[strata.method != "historical"], True)
    hist_bins, hist_bin_summary = aggregate(strata[strata.target.isin(years)], True)
    verify_report(summary, "summary.csv", ["group"])
    verify_report(target, "by_target.csv", ["group", "target"])
    OUT.mkdir()
    outputs = dict(summary=summary, by_target=target, by_menu=scores, class_support=support,
                   historical_summary=hist_summary, historical_by_target=hist_target,
                   historical_actions=history, neighbors_summary=bin_summary,
                   neighbors_by_target=bin_target, historical_neighbors_by_target=hist_bins,
                   historical_neighbors_summary=hist_bin_summary)
    for name, frame in outputs.items():
        frame.to_csv(OUT / f"{name}.csv", index=False, float_format="%.12g")
    missing = support[support["count"] == 0]
    print("Absent truth classes:", missing.to_dict("records"))
    print("Verified accuracy and target weights at all caps, including 64.")
    print(summary[(summary.budget == 64) & summary.method.isin(["union", "uniform"])].to_string(index=False))


if __name__ == "__main__":
    main()
