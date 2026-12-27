"""Exploratory binary release rule. See JOINT.md."""

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

import audit
import confirmation
from referee import ROOT, menus, rng_for, summarize


def tail(d, h, k, a, change):
    """Upper tail given pilot margin and change in predicted positive count."""
    values = np.broadcast_arrays(d, h, k, a, change)
    if not all(v.dtype.kind in "iu" for v in values):
        raise TypeError("Integer counts required")
    d, h, k, a, change = (v.astype(np.int64, copy=False) for v in values)
    if not ((d >= h) & (h >= k) & (k >= 0) & (a >= 0)).all():
        raise ValueError("Invalid counts")
    limit = (d - a + np.maximum(1, -change) - 1)//2
    p = np.ones(d.shape)
    p[limit < k] = 0
    use = (limit >= k) & (limit < d) & (h > 0)
    if use.any():
        p[use] = hypergeom.sf(k[use]-1, d[use], limit[use], h[use])
    if not np.isfinite(p).all():
        raise ArithmeticError("Nonfinite joint tail")
    return p


class RecordedDraws:
    """Retain exactly the second-stage draws made by confirmation.pilot."""

    def __init__(self, rng):
        self.rng = rng
        self.items = []

    def choice(self, pool, h, replace):
        sample = self.rng.choice(pool, h, replace=replace)
        self.items.append((len(pool), sample))
        return sample


def paired(pred, delta, first, rng):
    diff = pred[1:] != pred[:1]
    record = RecordedDraws(rng)
    (pilot, _), cost = confirmation.pilot(diff, delta, first, True, record)
    margins = np.where(diff.any(1), delta[:, first].sum(2).T, -1)
    active = np.flatnonzero(margins.max(1) >= 0)
    candidates = margins[active].argmax(1)
    lead = margins[active, candidates]
    rows = []
    for j, (d, sample) in zip(candidates, record.items, strict=True):
        rows.append((d, len(sample), np.sum(delta[j, sample] > 0)))
    joint = np.zeros_like(pilot)
    if rows:
        d, h, k = np.array(rows).T
        np.testing.assert_array_equal(cost[active], first.shape[1]+h)
        change = pred.sum(1, dtype=np.int64)
        p = tail(d, h, k, lead, change[candidates+1]-change[0])
        joint[active] = np.where(p <= audit.LEVEL, candidates+1, 0)
        base = tail(d, h, k, lead, 0)
        np.testing.assert_array_equal(pilot[active], np.where(base <= audit.LEVEL, candidates+1, 0))
    if np.any((joint != 0) & (joint != pilot)):
        raise ArithmeticError("Joint test admitted a new switch")
    return pilot, joint, cost


def evaluate(group):
    scores = pd.read_csv(ROOT/"scores"/f"{group}.csv", dtype={"target": str})
    previous = scores[scores.method == "pilot"].set_index(["target", "seed"])
    expected = {(str(t), s) for t in range(35, 50) for s in audit.SEEDS}
    if not previous.index.is_unique or set(previous.index) != expected:
        raise ValueError("Invalid Pilot inventory")
    for family, target, seed, pred, y, order, _ in menus(group):
        expected.remove((target, seed))
        ids = np.flatnonzero((pred[1:] != pred[:1]).any(0))
        rng = rng_for(f"{family}|{target}_{seed}|extension|1227")
        first = audit.orders(rng, ids, audit.REPS, 1024)[:, :16]
        correct = y[np.arange(len(y)), pred]
        pilot, joint, cost = paired(pred, correct[1:]-correct[:1], first,
                                    rng_for(f"pilot|{group}|{target}|{seed}"))
        # Full labels below are only for scoring and cross-checks.
        total = correct.sum(1)
        gain = 100*(total-total[0])/len(y)
        pos = y[:, 1].sum()
        if pos <= 0:
            raise ValueError("Undefined positive recall")
        recall = 100*correct[:, y[:, 1] == 1].mean(1)
        meta = dict(group=group, target=target, seed=seed, incumbent=order[0],
                    base=100*total[0]/len(y))
        for name, picks in (("pilot", pilot), ("joint", joint)):
            prob = np.bincount(picks, minlength=6)/len(picks)
            result = summarize(meta, name, gain, cost, prob, recall, pilot, picks)
            if name == "pilot":
                old = previous.loc[(target, seed)]
                for key in ("incumbent", "base", "gain", "accuracy", "cost", "recall", "np",
                            "cover", "harm", "compromise", "mcse", *(f"prob{i}" for i in range(6))):
                    np.testing.assert_allclose(result[key], old[key], rtol=1e-9, atol=2e-10)
            loss = recall[picks] < recall[0]
            invalid = (picks != 0) & ((gain[picks] <= 0) | loss)
            result.update(invalid=invalid.mean(), recall_losses=loss.sum(),
                          avoided=np.sum((recall[pilot] < recall[0]) & ~loss), draws=len(picks))
            np.testing.assert_allclose(result["invalid"], result["np"]+result["compromise"])
            del result["residual_np"], result["residual_loss"]
            yield result
    if expected:
        raise ValueError("Missing menus")


def aggregate(data):
    groups = data.groupby(["group", "method"])
    means = ["base", "gain", "accuracy", "cost", "recall", "cover", "np", "harm", "compromise",
             "invalid"]
    counts = ["changes", "recall_losses", "avoided", "draws"]
    out = groups[means].mean().join(groups[counts].sum())
    out["menus"] = groups.size()
    for k in ("mcse", "pair_se"):
        out[k] = groups[k].agg(lambda x: np.linalg.norm(x)/len(x))
    return out.reset_index()


if __name__ == "__main__":
    records = pd.DataFrame([r for g in ("elliptic", "carried") for r in evaluate(g)])
    summary = aggregate(records)
    directory = ROOT/"joint"
    directory.mkdir(exist_ok=True)
    for title, table in (("menus", records), ("summary", summary)):
        table.to_csv(directory/f"{title}.csv", index=False, float_format="%.14g")
    print(summary.to_string(index=False))
