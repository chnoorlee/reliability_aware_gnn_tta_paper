"""Validate audit.py CSV shards and publish report/ from the study directory."""

import csv
import gzip
import hashlib
import io
import json
import math
import tempfile
from collections import defaultdict
from itertools import product
from pathlib import Path


# Counts from the Twitch and arxiv input manifests and citation_sources.json.
SIZES = {
    "twitch": {"DE": 9498, "ENGB": 7126, "ES": 4648, "FR": 6549, "PTBR": 1912, "RU": 4385},
    "citation": {"ACMv9": 9360, "Citationv1": 8935, "DBLPv7": 5484},
    "temporal": {"2018": 29799, "2019plus": 48603},
}
SEEDS = (11, 17, 23, 31, 47)
FRESH = ("source", "stats", "affine", "proto", "smooth", "full")
ARCHIVED = ("source", "t3a", "tent", "full")
TESTS = ("union", "naive", "raw", "bonf", "uniform", "split", "reserve", "half_equal", "small")
BUDGETS = (16, 32, 64, 128, 256)
REPS = 512
DETAILS = ("cost", "hits", "minimum", "decisive")
RATES = ("cover", "false", "harm", "improve")
INDEX = ("origin", "target", "model", "seed")
COUNTS = ("n", "union", "ties", "changes", "full_only")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def equal(x, y):
    return math.isclose(x, y, rel_tol=1e-12, abs_tol=1e-10)


def number(raw):
    value = float(raw)
    check(math.isfinite(value), f"Nonfinite value {raw!r}")
    return value


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def read_shard(path, fields, inventory):
    payload = path.read_bytes()
    inventory[path.as_posix()] = digest(payload)
    reader = csv.DictReader(io.StringIO(payload.decode("utf-8-sig")), strict=True)
    header = reader.fieldnames or []
    check(len(header) == len(fields) and set(header) == fields, f"Wrong header in {path}")
    for row in reader:
        check(None not in row and None not in row.values(), f"Ragged row in {path}:{reader.line_num}")
        yield row


def parse_panel(row, group, names):
    key = row["panel"]
    check(row["group"] == group and key == "_".join(row[f] for f in INDEX)
          and row["entropy"] in names, f"{key}: wrong panel metadata")
    p = dict(row)
    for f in (*COUNTS, *("d_" + x for x in names)):
        p[f] = int(row[f])
    for f in ("reuse", "source_acc", "best", *("g_" + x for x in names)):
        p[f] = number(row[f])
    n, union, ties, changes, full_only = (p[f] for f in COUNTS)
    check(n == SIZES[group][p["target"]] and 0 <= p["source_acc"] <= 100,
          f"{key}: wrong size or source accuracy")
    source = round(p["source_acc"] * n / 100)
    check(equal(p["source_acc"], 100 * source / n), f"{key}: noninteger source count")
    p["delta"] = {}
    for x in names:
        gain, d = p["g_" + x], p["d_" + x]
        delta = round(gain * n / 100)
        check(equal(gain, 100 * delta / n) and 0 <= source + delta <= n
              and abs(delta) <= d <= union, f"{key}: invalid {x} count or gain")
        p["delta"][x] = delta
    ds = [p["d_" + x] for x in names[1:]]
    residual = changes - ties - sum(abs(v) for v in p["delta"].values())
    check(p["d_source"] == 0 and p["g_source"] == 0
          and equal(p["best"], 100 * max(p["delta"].values()) / n)
          and 0 <= union <= min(n, changes) and changes == sum(ds)
          and 0 <= full_only <= ds[-1] and max(ds[:-1]) <= union - full_only <= sum(ds[:-1])
          and equal(p["reuse"], changes / max(union, 1))
          and 0 <= ties <= changes and residual >= 0 and residual % 2 == 0
          and (group != "twitch" or ties == 0), f"{key}: inconsistent disagreement statistics")
    return p


def parse_result(row, p, names):
    method, budget = row["method"], int(row["budget"])
    tag = f"{p['panel']}/{method}/{budget}"
    reps = REPS if budget else 1
    r = {f: number(row[f]) for f in ("gain", "mcvar", *RATES, *("pick_" + x for x in names))}
    picks = {x: r["pick_" + x] for x in names}
    for f in (*RATES, *("pick_" + x for x in names)):
        check(0 <= r[f] <= 1 and (r[f] * reps).is_integer(), f"{tag}: invalid frequency {f}")
    n, delta = p["n"], p["delta"]
    gain = math.fsum(prob * p["g_" + x] for x, prob in picks.items())
    var = math.fsum(prob * (p["g_" + x] - gain) ** 2 for x, prob in picks.items())
    check(sum(picks.values()) == 1 and equal(r["gain"], gain)
          and r["mcvar"] >= 0 and equal(r["mcvar"], var / (reps - 1) if budget else 0)
          and r["cover"] == 1 - picks["source"]
          and r["false"] == sum(picks[x] for x in names[1:] if delta[x] <= 0)
          and r["harm"] == sum(picks[x] for x in names if 100 * delta[x] < -n)
          and r["improve"] == sum(picks[x] for x in names if 100 * delta[x] > n),
          f"{tag}: inconsistent outcomes, picks or Monte Carlo variance")
    if not budget:
        chosen = {"entropy": p["entropy"], "oracle": max(names, key=delta.get)}.get(method, method)
        check(picks[chosen] == 1 and all(row[f] == "" for f in DETAILS), f"{tag}: fixed rule")
        if method != "oracle":
            r["cost"] = 0
        return r
    menu = names[:-1] if method == "small" else names
    union = p["union"] - (p["full_only"] if method == "small" else 0)
    ds = [p["d_" + x] for x in menu[1:] if p["d_" + x]]
    r.update({f: number(row[f]) for f in DETAILS})
    cost, hits, minimum, decisive = (r[f] for f in DETAILS)
    check(all((r[f] * reps).is_integer() for f in DETAILS)
          and 0 <= cost <= min(budget, n if method == "uniform" else union)
          and 0 <= decisive <= hits <= min(sum(ds), cost * len(ds))
          and 0 <= minimum <= min(cost, min(ds, default=0))
          and len(ds) * minimum <= hits and (method == "uniform" or cost <= hits)
          and (p["group"] != "twitch" or hits == decisive)
          and all(not picks[x] or (x in menu and p["d_" + x] > 0) for x in names[1:]),
          f"{tag}: inconsistent sampling totals or ineligible selection")
    if method in ("union", "naive", "raw", "bonf", "small", "uniform"):
        check(cost == min(budget, n if method == "uniform" else union), f"{tag}: wrong cost")
    return r


def load(group, raw, inventory):
    names = ARCHIVED if group == "temporal" else FRESH
    origins = ("pre2018",) if group == "temporal" else SIZES[group]
    expected = {f"{o}_{t}_{b}_{s}" for o, t, b, s in product(
        origins, SIZES[group], ("gcn", "sage"), SEEDS) if o != t}
    slots = [(m, 0) for m in (*names, "entropy", "oracle")] + list(product(TESTS, BUDGETS))
    pf = {"group", "panel", *INDEX, *COUNTS, "reuse", "source_acc", "best", "entropy",
          *("d_" + x for x in names), *("g_" + x for x in names)}
    rf = {"panel", "method", "budget", "gain", "mcvar", *RATES, *DETAILS,
          *("pick_" + x for x in names)}
    folder = Path("tables") / group
    shards = sorted(folder.glob("panels_*.csv"))
    check(shards and set(folder.glob("*.csv")) ==
          {folder / f"{kind}_{i}.csv" for i in range(len(shards)) for kind in ("panels", "results")},
          f"{group}: missing or unexpected CSV shard")
    panels, outcomes = {}, defaultdict(dict)
    for file in shards:
        current = set()
        for row in read_shard(file, pf, inventory):
            key = row["panel"]
            check(key in expected and key not in panels, f"{file}: unexpected or duplicate {key}")
            panels[key] = parse_panel(row, group, names)
            current.add(key)
            raw["panels"].append(row)
        for row in read_shard(file.with_name(file.name.replace("panels_", "results_")), rf, inventory):
            key, slot = row["panel"], (row["method"], int(row["budget"]))
            check(key in current and slot in slots and slot not in outcomes[key],
                  f"{file}: unexpected or duplicate {key} {slot}")
            outcomes[key][slot] = parse_result(row, panels[key], names)
            raw["results"].append(dict(group=group, **row))
    check(set(panels) == expected, f"{group}: missing panels {sorted(expected - panels.keys())}")
    for key in panels:
        rows = outcomes[key]
        check(set(rows) == set(slots), f"{key}: missing {sorted(set(slots) - rows.keys())}")
        for b in BUDGETS:
            base = rows["union", b]
            check(all(rows[m, b][f] == base[f] for m in ("naive", "bonf", "raw") for f in DETAILS)
                  and rows["naive", b]["cover"] >= rows["raw", b]["cover"] >= base["cover"]
                  == rows["bonf", b]["cover"], f"{key}/{b}: incompatible shared-sample methods")
    return names, slots, panels, outcomes


def subsets(panels):
    keys = sorted(panels)
    yield "summary", {}, keys
    for k in keys:
        yield "by_panel", dict(panel=k, **{f: panels[k][f] for f in INDEX}), [k]
    for fields in [(f,) for f in INDEX] + [("origin", "target")]:
        parts = defaultdict(list)
        for k in keys:
            parts[tuple(panels[k][f] for f in fields)].append(k)
        for label, ids in parts.items():
            yield "by_" + (fields[0] if len(fields) == 1 else "direction"), dict(zip(fields, label)), ids
    for omitted in sorted({p[f] for p in panels.values() for f in ("origin", "target")}):
        ids = [k for k in keys if omitted not in (panels[k]["origin"], panels[k]["target"])]
        if ids:
            yield "leave_one_out", {"omitted": omitted}, ids


def mean(values):
    return math.fsum(values) / len(values)


def mechanisms(names, ps):
    fields = [*COUNTS, "best", "reuse", *("d_" + x for x in names), *("g_" + x for x in names)]
    row = {f: mean([p[f] for p in ps]) for f in fields}
    row.update(
        source_accuracy=mean([p["source_acc"] / 100 for p in ps]),
        union_fraction=mean([p["union"] / p["n"] for p in ps]),
        full_only_fraction=mean([p["full_only"] / p["union"] for p in ps if p["union"]])
        if row["union"] else None,
        tie_fraction=mean([p["ties"] / p["changes"] for p in ps if p["changes"]])
        if row["changes"] else None,
        small_union=mean([p["union"] - p["full_only"] for p in ps]),
        small_reuse=mean([(p["changes"] - p["d_full"]) / max(1, p["union"] - p["full_only"])
                          for p in ps]),
        nonempty=mean([sum(p["d_" + x] > 0 for x in names) for p in ps]),
        positive_opportunity=mean([p["best"] > 0 for p in ps]),
        material_opportunity=mean([100 * max(p["delta"].values()) > p["n"] for p in ps]),
    )
    return row


def average(method, budget, names, ps, rows):
    size = len(rows)
    fields = (*DETAILS, "gain", *RATES, *("pick_" + x for x in names))
    row = {f: mean([r[f] for r in rows]) if f in rows[0] else None for f in fields}
    row["mcse"] = math.sqrt(math.fsum(r["mcvar"] for r in rows)) / size
    for f in RATES:
        row[f + "_mcse"] = (math.sqrt(math.fsum(r[f] * (1 - r[f]) for r in rows) / (REPS - 1))
                            / size if budget else 0)
    menu = names[:-1] if method == "small" else names
    row["oracle"] = mean([p["best"] for p in ps])
    row["oracle_gap"] = row["oracle"] - row["gain"]
    row["menu_oracle"] = mean([max(p["g_" + x] for x in menu) for p in ps])
    row["menu_gap"] = row["menu_oracle"] - row["gain"]
    row["hits_per_label"] = row["hits"] / row["cost"] if row["cost"] else None
    row["decisive_fraction"] = row["decisive"] / row["hits"] if row["hits"] else None
    return row


def save(path, rows):
    fields = list(dict.fromkeys(f for row in rows for f in row))
    with path.open("xb") as stream:
        target = (gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0)
                  if path.suffix == ".gz" else stream)
        with io.TextIOWrapper(target, encoding="utf-8", newline="") as text:
            writer = csv.DictWriter(text, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


README = """# Fixed-menu audit tables

Run `python summarize.py` beside `tables/` with Python 3.12. The program validates
all three complete matrices before creating a new `report/`. Raw CSV strings
are retained in panels.csv.gz and results.csv.gz. Join on group and panel.
Additional columns for candidates absent from a collection are empty.
The manifest records input and output hashes and row counts. No predictions
are regenerated and no node-level data are included.

## Units and subsets

Each panel fixes origin, destination, backbone and source seed. Every reported
mean weights panels equally within its group and subset. summary.csv covers
each group separately. by_panel.csv.gz, by_origin.csv, by_target.csv,
by_direction.csv (ordered origin and target), by_model.csv and by_seed.csv
give the same statistics within subsets. leave_one_out.csv removes every
panel containing the omitted identity in either role. Dropping the common
pre2018 source would remove every panel, so temporal rows omit one target
window at a time. These are descriptive sensitivities over observed graphs.

## Methods and outcomes

- Budget 0 denotes a fixed action, minimum mean entropy or hindsight oracle.
  Fresh candidates use target statistics (stats), affine updates (affine),
  prototypes (proto), smoothing (smooth) and full entropy (full). Archived
  candidates are t3a, tent and full. The source is available in every menu.
- Each positive budget is a separate fixed look with 512 randomized orders.
  union and uniform sample from the disagreement union and all nodes,
  respectively. split divides the budget among candidates. reserve and
  half_equal first share up to half the budget, then allocate remaining slots
  by expected hits or equal shares. small uses union sampling after removing
  full. These methods use Holm. naive, raw and bonf reuse union queries with
  positive estimated gain, unadjusted tests or single-step Bonferroni.
- gain, oracle and oracle_gap are accuracy changes from the source, best
  attainable change including source, and oracle minus gain in percentage
  points. menu_oracle and menu_gap restrict this benchmark for small.
  The oracle requires outcomes and has no deployment cost estimate.
- Rates are unconditional fractions in [0, 1]. cover counts any replacement,
  false counts replacement with true gain at most zero, harm counts gain
  strictly below -1 percentage point, and improve counts gain strictly above
  +1 point. pick_* includes source fallback. Boundaries use integer counts.
- cost is mean unique labels billed. hits sums candidate disagreement counts
  actually used in tests, minimum is the mean per-draw minimum over nonempty
  disagreement sets (zero if none), and decisive counts hits with exactly
  one correct choice. Private queries are only used by their requesting test.
  hits_per_label and decisive_fraction are ratios of subset means. A blank
  denotes an inapplicable quantity or zero denominator.
- mcvar in raw results is sample variance of per-draw gain divided by 512.
  mcse is sqrt(sum of panel mcvar) divided by panel count in percentage points.
  Rate_mcse columns use panel p(1-p)/511 under the same aggregation, in
  fraction units. Fixed actions have no sampling error. These describe
  Monte Carlo error conditional on fixed prediction tables, assuming independent
  streams across panels. Methods and budgets can share orders. Paired
  contrast errors cannot be recovered from marginal variances alone.

## Disagreement structure

mechanisms.csv has one row per scope and subset. Its statistics are means of
panel values. n is target nodes, source_accuracy a fraction (raw source_acc
retains the original percent scale), best and g_* gains in percentage points,
and d_* candidate disagreement sizes. union counts distinct changed nodes,
changes sums d_*, reuse is changes divided by union (zero for an empty union),
and nonempty counts candidates with positive d_*. ties counts candidate-node
disagreements with no change in correctness, including both predictions being
valid under set-valued citation labels. full_only counts nodes changed only
by full. small_union and small_reuse remove full. union_fraction, tie_fraction
and full_only_fraction average union/n, ties/changes and full_only/union across
panels with positive denominators. positive_opportunity and material_opportunity
are fractions of panels with best gain above zero and above one point.
"""


def main():
    dest = Path("report")
    check(not dest.exists() and not dest.is_symlink(), "Refusing to replace report/")
    check({p.name for p in Path("tables").iterdir() if p.is_dir()} == set(SIZES),
          "Unexpected or missing study groups")
    raw = {"panels": [], "results": []}
    inventory, outputs = {}, defaultdict(list)
    for group in SIZES:
        names, slots, panels, outcomes = load(group, raw, inventory)
        for scope, index, keys in subsets(panels):
            ps = [panels[k] for k in keys]
            info = dict(group=group, **index, panels=len(keys))
            outputs["mechanisms"].append(dict(scope=scope, **info, **mechanisms(names, ps)))
            for method, budget in slots:
                rows = [outcomes[k][method, budget] for k in keys]
                outputs[scope].append(dict(**info, method=method, budget=budget,
                                           **average(method, budget, names, ps, rows)))
        print(f"{group}: verified {len(panels)} panels and {len(slots)} methods/budgets per panel")
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        stage = Path(tmp) / "report"
        stage.mkdir()
        counts = {}
        for name, rows in {**raw, **outputs}.items():
            filename = name + (".csv.gz" if name in raw or name == "by_panel" else ".csv")
            save(stage / filename, rows)
            counts[filename] = len(rows)
        (stage / "README.md").write_text(README, encoding="utf-8")
        manifest = dict(inputs=inventory, rows=counts, reps=REPS, budgets=BUDGETS,
                        script_sha256=digest(Path(__file__).read_bytes()),
                        outputs={f.name: digest(f.read_bytes()) for f in stage.iterdir()})
        (stage / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n",
                                             encoding="utf-8")
        stage.rename(dest)
    print(f"Published {len(raw['panels'])} panels and {len(raw['results'])} raw results to {dest}/")


if __name__ == "__main__":
    main()
