"""Write quantitative exhibits from validated study CSV files. No model fitting."""
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

NAMES = {'twitch': 'Twitch', 'citation': 'ACDNE', 'temporal': 'ogbn-arxiv'}
LABELS = {'uniform': 'All nodes', 'split': 'Split', 'half_equal': 'Half equal',
          'reserve': 'Reserve', 'union': 'Union', 'small': 'Drop full', 'naive': 'Positive estimate',
          'bonf': 'Bonferroni', 'raw': 'Unadjusted', 'binomial': 'Binomial',
          'erm_all': 'Best on all-node sample', 'erm_vote': 'Best on high-entropy votes',
          'erm_union': 'Best on union sample', 'entropy': 'Lowest entropy',
          'stats': 'Statistics', 'affine': 'Affine', 'proto': 'Prototype', 'smooth': 'Smoothing',
          'full': 'Full', 'tent': 'Tent', 't3a': 'T3A', 'oracle': 'Hindsight'}
SOURCE = Path('report')
OUT = Path('exhibits')
COLORS = ['#00597E', '#C04F14', '#00816B', '#77629D', '#475964']
mpl.rcParams.update({'svg.hashsalt': 'audit1227', 'font.size': 8.5, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.labelcolor': '#243649', 'text.color': '#172C3E',
                     'axes.edgecolor': '#8996A2', 'axes.linewidth': .6, 'pdf.fonttype': 42,
                     'font.family': 'DejaVu Sans', 'legend.frameon': False, 'svg.fonttype': 'none'})


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def diagnostics(panels):
    frames = []
    for g in NAMES:
        root = Path('diagnostics') / g
        paths = set()
        for line in (root/'out.sha256').read_text().splitlines():
            digest, name = line.split('  ', 1)
            path = Path(name)
            require(path.parent == root and path not in paths and sha(path) == digest, name)
            paths.add(path)
        require(paths == set(root.glob('*.csv')), 'Unexpected CSV shard')
    for prefix in ['diagnostics', 'degree']:
        data = pd.concat([pd.read_csv(path) for path in sorted(Path('diagnostics').glob(f'*/{prefix}_*.csv'))])
        keys = ['group', 'panel', 'method']
        require(not data.duplicated(keys).any(), 'Duplicate diagnostic')
        expected = set()
        for p in panels.itertuples():
            if prefix == 'degree' and p.group == 'temporal':
                continue
            methods = (['stats', 'affine', 'proto', 'smooth', 'full', 'union'] if prefix == 'degree'
                       else ['binomial', 'erm_all', 'erm_vote', 'erm_union', 'union'])
            expected.update((p.group, p.panel, method) for method in methods)
        require(set(data[keys].itertuples(index=False, name=None)) == expected, 'Incomplete diagnostic')
        data.sort_values(keys).to_csv(OUT/f'{prefix}_menus.csv.gz', index=False,
                                      compression={'method': 'gzip', 'mtime': 0})
        if prefix == 'diagnostics':
            require((data.budget == 64).all() and (data.cost <= 64).all(), 'Budget')
            metrics = ['gain','false','cover','harm','improve','cost']
            require(np.isfinite(data[metrics + ['mcvar']]).all().all() and (data.mcvar>=0).all(),
                    'Invalid diagnostic')
            group = data.groupby(['group', 'method'])
            avg = group[metrics].mean()
            avg['mcse'] = np.sqrt(group.mcvar.sum()) / group.size()
            frames.append(avg)
        else:
            data = data.loc[data.changes > 0].copy()
            data['share'] = data.high/data.n
            data['in_changes'] = data.high_changes/data.changes.replace(0, np.nan)
            data.groupby(['group', 'method'])[['share','in_changes']].mean().to_csv(OUT/'degree.csv')
    frames[0].to_csv(OUT/'diagnostics.csv')
    return frames[0]


def export(fig, name):
    fig.savefig(OUT/f'{name}.pdf', bbox_inches='tight', pad_inches=.035, metadata={'CreationDate': None})
    fig.savefig(OUT/f'{name}.svg', bbox_inches='tight', pad_inches=.035, metadata={'Date': None})
    plt.close(fig)


def budget_plot(data):
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 4.35))
    for i, (g, title) in enumerate(NAMES.items()):
        rows = data[data.group == g]
        for y, col in enumerate(['gain', 'cover']):
            ax = axes[y, i]
            if y == 0:
                ax.set_title(f'({chr(97+i)})  {title}', fontsize=10, loc='left', pad=7, weight='bold')
            for j, method in enumerate(['union', 'reserve', 'half_equal', 'split', 'uniform']):
                r = rows[rows.method == method].sort_values('budget')
                ax.plot(range(5), r[col] * (100 if y else 1), color=COLORS[j],
                        label=LABELS[method], marker='os^Dx'[j], markersize=3.7,
                        lw=1.6 if not j else 1.1, linestyle=['-', '--', '-.', ':', '--'][j], zorder=8-j)
            ax.set_xticks(range(5), ['16', '32', '64', '128', '256'])
            ax.tick_params(axis='both', labelsize=8, length=2)
            ax.set_axisbelow(True)
            ax.grid(axis='y', lw=.55, color='#D7DFE4')
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.set_ylim(bottom=min(ax.get_ylim()[0], 0))
            if not i:
                ax.set_ylabel(['Mean gain (pp)', 'Replacements (%)'][y])
            if y:
                ax.set_xlabel('Query budget')
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=5, bbox_to_anchor=(.5, -.005),
               handlelength=2.1, columnspacing=1.4, fontsize=8.5)
    fig.subplots_adjust(left=.083, right=.988, top=.92, bottom=.195, wspace=.32, hspace=.30)
    export(fig, 'budgets')


def transfers(data):
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.55), gridspec_kw={'width_ratios': [6, 3.7]})
    short = {'ACMv9': 'ACM', 'Citationv1': 'Cite', 'DBLPv7': 'DBLP'}
    palette = mpl.colors.LinearSegmentedColormap.from_list('balance', ['#8D3612', '#FAB57B', '#F4F8F9', '#94CCC8', '#12385D'])
    for i, g in enumerate(['twitch', 'citation']):
        ax = axes[i]
        subset = data[(data.group == g) & (data.method == 'union') & (data.budget == 64)]
        a = subset.pivot(index='origin', columns='target', values='gain')
        observed = a.to_numpy()
        lim = np.nanmax(np.abs(observed))
        ax.imshow(observed, cmap=palette, vmin=-max(lim, .01), vmax=max(lim, .01))
        for (r, c), x in np.ndenumerate(observed):
            if np.isfinite(x):
                ax.text(c, r, f'{x:.2f}', ha='center', va='center', fontsize=8.5,
                        color='white' if abs(x) > .74*lim else '#102B40')
            else:
                ax.text(c, r, '–', ha='center', va='center', color='#99A1A9')
        ticks = [short.get(v, v) for v in a.columns]
        ax.set_xticks(range(len(a)), ticks, fontsize=8)
        ax.set_yticks(range(len(a)), [short.get(v, v) for v in a.index], fontsize=8)
        ax.set_title(f'({chr(97+i)})  {NAMES[g]}', fontsize=10, weight='bold', loc='left', pad=8)
        ax.set_xlabel('Destination', labelpad=6)
        ax.set_ylabel('Origin', labelpad=6)
        for border in ax.spines.values():
            border.set_visible(False)
        ax.tick_params(length=0, pad=4)
        ax.set_xticks(np.arange(len(a)+1)-.5, minor=True)
        ax.set_yticks(np.arange(len(a)+1)-.5, minor=True)
        ax.tick_params(which='minor', length=0)
        ax.grid(visible=True, which='minor', color='white', linewidth=1.8)
    fig.subplots_adjust(wspace=.33)
    export(fig, 'transfers')


def fmt(x, digits=2):
    if 0 < abs(x) < .5*10**(-digits):
        return r'$<0.01$' if x > 0 else r'$-0.01{<}x{<}0$'
    return f'{x:.{digits}f}'


def emit(rows, stem):
    (OUT/f'{stem}.tex').write_text('\n'.join(rows)+'\n', encoding='utf-8')


def make_tables(data, diag, mech):
    design, rules, fixed, comp = [], [], [], []
    for i, (g, name) in enumerate(NAMES.items()):
        row = data[(data.group == g) & (data.budget == 64)].set_index('method')
        alt = diag.loc[g]
        base = data[(data.group == g) & (data.budget == 0)].set_index('method')
        ref = row.loc['union']
        for key in ['cost', 'gain','cover','false','harm','mcse']:
            require(abs(alt.loc['union', key]-ref[key]) < 1e-10, 'Primary mismatch')
        if i:
            for block in (design, fixed, rules, comp):
                block.append(r'\midrule')
        design.append(r'\multicolumn{8}{@{}l}{\emph{'+name+r'}} \\')
        for k in ['uniform', 'split', 'half_equal', 'reserve', 'union']:
            r = row.loc[k]
            design.append(f'{LABELS[k]} & {r.cost:.1f} & {r.minimum:.1f} & {100*r.cover:.1f} & '
                          f'{fmt(100*r["false"])} & {fmt(100*r.harm)} & {r.gain:.3f} & {r.mcse:.3f} '+r'\\')
        fixed.append(r'\multicolumn{5}{@{}l}{\emph{'+name+r'}} \\')
        for k, r in base.iterrows():
            if k == 'source':
                continue
            fixed.append(f'{LABELS[k]} & {r.gain:.3f} & {100*r["false"]:.1f} & '
                         f'{100*r.harm:.1f} & {100*r.improve:.1f} '+r'\\')
        for block, actions in [(rules, ['naive', 'raw', 'bonf', 'union', 'small']),
                               (comp, ['erm_all', 'erm_vote', 'erm_union', 'binomial', 'union'])]:
            block.append(r'\multicolumn{6}{@{}l}{\emph{'+name+r'}} \\')
            for k in actions:
                r = (row if block is rules else alt).loc[k]
                block.append(f'{LABELS[k]} & {100*r.cover:.1f} & {fmt(100*r["false"])} & '
                             f'{fmt(100*r.harm)} & {r.gain:.3f} & {r.mcse:.3f} '+r'\\')
    for rows, stem in [(design,'allocations'), (rules,'decisions'), (fixed,'fixed'), (comp,'empirical')]:
        emit(rows, stem)
    rows = []
    for g, title in NAMES.items():
        r = mech[(mech.scope == 'summary') & (mech.group == g)].iloc[0]
        rows.append(f'{title} & {100*r.source_accuracy:.2f} & {100*r.union_fraction:.1f} & '
                    f'{r.reuse:.2f} & {100*r.tie_fraction:.1f} & {100*r.positive_opportunity:.1f} & '
                    f'{r.best:.3f} '+r'\\')
    emit(rows, 'menus')


def main():
    for filename, expected in json.loads((SOURCE/'manifest.json').read_text())['outputs'].items():
        require(sha(SOURCE/filename) == expected, filename)
    OUT.mkdir()
    data = pd.read_csv(SOURCE/'summary.csv')
    diag = diagnostics(pd.read_csv(SOURCE/'panels.csv.gz'))
    make_tables(data, diag, pd.read_csv(SOURCE/'mechanisms.csv'))
    budget_plot(data)
    transfers(pd.read_csv(SOURCE/'by_direction.csv'))
    files = [*sorted(OUT.iterdir()), Path('exhibits.py'), Path('diagnostics.py'), SOURCE/'manifest.json',
             *(Path('diagnostics')/g/'out.sha256' for g in NAMES)]
    (OUT/'manifest.sha256').write_text(''.join(f'{sha(f)}  {f.as_posix()}\n' for f in files))


if __name__ == '__main__':
    main()
