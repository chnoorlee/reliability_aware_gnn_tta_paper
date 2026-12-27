"""Validate and report the two fresh collections without the archived study."""
from collections import defaultdict
from pathlib import Path

from summarize import average, load, save


def main():
    rows = []
    for group in ("twitch", "citation"):
        names, slots, menus, outcomes = load(group, defaultdict(list), {})
        keys = sorted(menus)
        panels = [menus[key] for key in keys]
        for method, budget in slots:
            values = [outcomes[key][method, budget] for key in keys]
            rows.append(dict(group=group, panels=len(keys), method=method, budget=budget,
                             **average(method, budget, names, panels, values)))
    save(Path("fresh_summary.csv"), rows)


if __name__ == "__main__":
    main()
