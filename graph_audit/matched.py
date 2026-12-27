"""Post hoc control for nomination while holding Pilot's sampling design fixed."""

import numpy as np
import pandas as pd

import audit
import confirmation
from extension_score import mcse
from referee import GROUPS, N, ROOT, menus, rng_for, summarize


def paired(diff, delta, first, binary, pilot_rng, control_rng):
    """One row per eligible nominee and one column per shared first draw.

    Uniform nomination is integrated by averaging rows *within* each draw.
    Only one row would be executed in deployment.
    """
    eligible = np.flatnonzero(diff.any(1))
    if not len(eligible):
        raise ValueError("Uniform nomination requires a nonempty menu")
    (pilot, _), price = confirmation.pilot(diff, delta, first, binary, pilot_rng)
    leads = delta[eligible][:, first].sum(2)
    winner = eligible[leads.argmax(0)]
    stopped = leads.max(0) < 0
    remaining = diff.sum(1)[winner] - diff[winner[:, None], first].sum(1)
    census = ~stopped & (remaining <= 48)
    partial = ~stopped & (remaining > 48)
    np.testing.assert_array_equal(price, first.shape[1] + np.where(stopped, 0, np.minimum(48, remaining)))

    # Reuse the actual confirmation whenever nominations agree. Replay the
    # other nominees without changing the union used to draw the first labels.
    picks = np.tile(pilot, (len(eligible), 1))
    costs = np.tile(price, (len(eligible), 1))
    for i, j in enumerate(eligible):
        other = winner != j
        if other.any():
            (chosen, _), labels = confirmation.pilot(
                diff[j:j+1], delta[j:j+1], first[other], binary, control_rng)
            picks[i, other] = chosen * (j+1)
            costs[i, other] = labels
    strata = dict(stopped=stopped, census=census, partial=partial)
    return picks, costs, pilot, price, strata


def evaluate(group):
    previous = pd.read_csv(ROOT/"scores"/f"{group}.csv", dtype={"target": str})
    previous = previous[previous.method == "pilot"].set_index(["target", "seed"])
    expected = set(previous.index)
    if not previous.index.is_unique or len(expected) != N[GROUPS.index(group)]:
        raise ValueError("Invalid Pilot inventory")
    for family, target, seed, pred, y, order, _ in menus(group):
        expected.remove((target, seed))
        diff = pred[1:] != pred[:1]
        ids = np.flatnonzero(diff.any(0))
        rng = rng_for(f"{family}|{target}_{seed}|extension|1227")
        first = audit.orders(rng, ids, audit.REPS, 1024)[:, :16]
        correct = y[np.arange(len(y)), pred]
        picks, costs, pilot, price, strata = paired(
            diff, correct[1:]-correct[:1], first, y.shape[1] == 2,
            rng_for(f"pilot|{group}|{target}|{seed}"),
            rng_for(f"matched|{group}|{target}|{seed}"))

        # Full labels are used only for evaluation and consistency checks.
        total = correct.sum(1)
        gain = 100*(total-total[0])/len(y)
        recall = None
        if family == "elliptic":
            if not y[:, 1].any():
                raise ValueError("Undefined positive recall")
            recall = 100*correct[:, y[:, 1] == 1].mean(1)
        meta = dict(group=group, target=target, seed=seed,
                    incumbent=order[0], base=100*total[0]/len(y))
        original = summarize(meta, "pilot", gain, price,
                             np.bincount(pilot, minlength=6)/len(pilot), recall)
        old = previous.loc[(target, seed)]
        for key, value in original.items():
            if key not in ("group", "target", "seed", "method") and value is not None:
                np.testing.assert_allclose(value, old[key], rtol=1e-9, atol=2e-10)

        prob = np.bincount(picks.ravel(), minlength=6)/picks.size
        result = summarize(meta, "matched", gain, costs, prob, recall)
        control = gain[picks].mean(0)
        result.update(eligible=len(picks), draws=len(pilot), mcse=mcse(control),
                      pilot_gain=original["gain"], pilot_cost=original["cost"],
                      pair_se=mcse(gain[pilot]-control))
        for name, subset in strata.items():
            choices = pilot[subset]
            result[name] = len(choices)
            result[name+"_switch"] = np.count_nonzero(choices)
            result[name+"_np"] = np.sum((choices != 0) & (gain[choices] <= 0))
            result[name+"_gain_sum"] = gain[choices].sum()
            result[name+"_cost_sum"] = price[subset].sum()
            if recall is not None:
                result[name+"_losses"] = np.sum(recall[choices] < recall[0])
        if result["census_np"] or result["stopped_switch"]:
            raise ArithmeticError("Unexpected Pilot decision")
        yield result
    if expected:
        raise ValueError("Missing Pilot menus")


if __name__ == "__main__":
    records = pd.DataFrame([r for g in GROUPS if g != "history" for r in evaluate(g)])
    out = ROOT/"matched"
    out.mkdir(exist_ok=True)
    records.to_csv(out/"menus.csv", index=False, float_format="%.14g")
    groups = records.groupby("group")
    means = groups[["gain", "cost", "np", "pilot_gain", "pilot_cost"]].mean()
    means["pair_se"] = groups.pair_se.agg(lambda x: np.linalg.norm(x)/len(x))
    print(means.to_string())
    print(groups[["stopped", "census", "partial", "census_switch", "partial_switch",
                  "census_gain_sum", "partial_gain_sum"]].sum().to_string())
