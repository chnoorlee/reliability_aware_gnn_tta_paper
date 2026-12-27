"""Validate and report the two fresh collections without the archived study."""
import argparse
from collections import defaultdict
from pathlib import Path

from summarize import INDEX, average, load, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-panels", action="store_true",
                        help="Create report/ for the two fresh post hoc analyses only")
    args = parser.parse_args()
    dest = Path("report")
    if args.with_panels and (dest.exists() or dest.is_symlink()):
        raise FileExistsError("Run the partial report in an isolated workspace")
    raw = defaultdict(list)
    rows = []
    individual = []
    for group in ("twitch", "citation"):
        names, slots, menus, outcomes = load(group, raw, {})
        keys = sorted(menus)
        panels = [menus[key] for key in keys]
        for method, budget in slots:
            values = [outcomes[key][method, budget] for key in keys]
            rows.append(dict(group=group, panels=len(keys), method=method, budget=budget,
                             **average(method, budget, names, panels, values)))
            if args.with_panels and budget == 64 and method in ("uniform", "union"):
                for menu, outcome in zip(panels, values, strict=True):
                    info = {k: menu[k] for k in ("group", "panel", *INDEX)}
                    individual.append(dict(**info, panels=1, method=method, budget=budget,
                                           **average(method, budget, names, [menu], [outcome])))
    save(Path("fresh_summary.csv"), rows)
    if args.with_panels:
        dest.mkdir()
        save(dest / "panels.csv.gz", raw["panels"])
        save(dest / "by_panel.csv.gz", individual)
        (dest / "FRESH_ONLY.txt").write_text(
            "Two fresh collections. Only the 64-label Union and All nodes outcomes.\n",
            encoding="utf-8")


if __name__ == "__main__":
    main()
