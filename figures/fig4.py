"""Single-cell response and population forecasts."""

import numpy as np
from matplotlib.ticker import PercentFormatter

from ._marks import (benchmark, colorbar, facets, heatmap, interval_points,
                     programme_tiles, ticks)
from .style import BLUE, GREY, METHOD


def panel_b(data, ax):
    """Show forward-looking ΔPCC and MMD² means for two datasets."""
    limits = [part.loc[part.mark.eq('Bar'), ['value', 'ci_high']].max().max() * 1.06
              for _, part in data.groupby('metric', sort=False)]
    benchmark(ax, data, limits, show_unavailable=True)


def panel_c(data, ax):
    """Show response ΔPCC and MMD² means and individual strata for two datasets."""
    benchmark(ax, data, (.53883, .38717, .50760, 1.65648), show_unavailable=True)


def panel_d(data, ax):
    """Reconstruct measured/control/predicted densities from scientific PC coordinates."""
    from ._density import draw
    return draw(data, ax)


def panel_e(data, ax):
    """Show within-lineage MMD² intervals and off-scale predictor markers."""
    methods = data.method.unique().tolist()
    axes = facets(ax, 1, 2, left=.09, dx=.13, bottom=.27)
    for a, (line, part) in zip(axes, data.groupby('line', sort=False)):
        for i, (time, rows) in enumerate(part.groupby('time', sort=False)):
            color = (BLUE, METHOD['Kairos'])[i]
            dots = rows[rows.mark.eq('Point')]
            offset = (i - .5) * .24
            x = np.array([methods.index(m) + offset for m in dots.method])
            interval_points(a, x, dots, color, label=time)
            off = rows[rows.mark.eq('Arrow')]
            a.scatter([methods.index(m) + offset for m in off.method], np.repeat(.25, len(off)),
                      marker='^', color=color, s=23, zorder=4)
        a.scatter([], [], marker='^', color=GREY, s=23, label='>0.25')
        a.set(title=line, ylabel='MMD²', ylim=(0, .28))
        ticks(a, methods, rotate=45)
        a.legend(frameon=False, loc='lower right')


def panel_f(data, ax):
    """Show BET-inhibitor programme responses and half-change times with supplied flags."""
    rows = ['OTX-015', 'GSK1324726A', 'I-BET151', 'Bromosporine', 'CPI-203', 'I-BET-762',
            'RVX-208', 'JQ1 · 1', 'JQ1 · 2', 'MS436', 'PFI-1']
    programmes = data.programme.unique().tolist()
    axes = facets(ax, 1, 2, left=.17, right=.92, dx=.15, bottom=.22)
    for a, (series, part) in zip(axes, data.groupby('series', sort=False)):
        signed = series.startswith('Δ')
        limit = part.value.abs().max() if signed else 48
        image = programme_tiles(a, part, 'drug_entry', rows, programmes, signed=signed,
                                limits=(-limit if signed else 6, limit))
        if not signed:
            a.tick_params(axis='y', labelleft=False)
        a.set_title(series)
        bar = colorbar(a, image, 'Δ' if signed else 't½ (h)')
        bar.set_ticks([-.15, 0, .15] if signed else [6, 24, 48])


def panel_g(data, ax):
    """Show 48 h direction Precision@10 and equal-programme mean bootstrap intervals."""
    ax.set_axis_off()
    tiles = ax.inset_axes([.16, .43, .75, .53])
    means = ax.inset_axes([.16, .09, .75, .17], sharex=tiles)
    rows = data[data.mark.eq('Tile')]
    methods = ['Kairos', 'LinearTime', 'ChemCPA', 'MLP', 'ExPO', 'STATE', 'CMonge', 'Train Mean', 'PRnet']
    summary = data[data.mark.eq('Mean')].set_index('method').loc[methods].reset_index()
    programmes = rows.programme.unique().tolist()
    matrix = rows.pivot(index='programme', columns='method', values='value')
    image = heatmap(tiles, matrix.reindex(index=programmes, columns=methods), vmin=0, vmax=1)
    tiles.set_yticks(range(len(programmes)), programmes)
    ticks(tiles, methods, rotate=35)
    colorbar(tiles, image, 'Sign agreement').ax.yaxis.set_major_formatter(PercentFormatter(1))
    for i, (_, row) in enumerate(summary.iterrows()):
        interval_points(means, [i], row.to_frame().T, METHOD[row.method])
    means.axhline(.5, color=GREY, linestyle='--', lw=.8)
    means.set(xlim=(-.5, len(methods) - .5), ylim=(0, 1), ylabel='Mean')
    means.yaxis.set_major_formatter(PercentFormatter(1))
    means.tick_params(axis='x', labelbottom=False)


def panel_h(data, ax):
    """Show paired trajectory benchmark scores and the supplied means."""
    for a, (group, part) in zip(facets(ax, 1, 3, bottom=.26), data.groupby('group', sort=False)):
        methods = part.method.unique().tolist()
        rows = part[part.mark.eq('Point')].pivot(index='line_index', columns='method', values='value')
        a.plot(range(len(methods)), rows[methods].to_numpy().T, color=GREY, alpha=.30, lw=.65)
        means = part[part.mark.eq('Mean')]
        a.scatter([methods.index(m) for m in means.method], means.value,
                  color=[METHOD[m] for m in means.method], marker='o', s=34, zorder=4)
        ticks(a, [m.removeprefix('● ') for m in methods], rotate=28)
        a.set(title=group, ylabel='MMD²', yscale='log')


def panel_i(data, ax):
    """Show dense-time MMD² means and three-system ranges by topology."""
    axes = facets(ax, 1, 3, bottom=.19)
    upper = data.upper.max()
    for a, (topology, part) in zip(axes, data.groupby('topology', sort=False)):
        a.axvline(72, color=GREY, lw=.8, linestyle='--', label='Last training time')
        for method, rows in part.assign(time=part.time.astype(float)).groupby('method', sort=False):
            rows = rows.sort_values('time')
            a.fill_between(rows.time, rows.lower, rows.upper, color=METHOD[method], alpha=.2)
            a.plot(rows.time, rows.value, color=METHOD[method], lw=1.5,
                   linestyle='--' if method == 'MLP' else '-', label=method)
        a.set(title=topology, ylabel='Response MMD²', xlabel='Time (h)', yscale='log')
    axes[-1].legend(frameon=False)


from ._prepare import scientific
panel_b = scientific("fig4", "b")(panel_b)
panel_c = scientific("fig4", "c")(panel_c)
panel_e = scientific("fig4", "e")(panel_e)
panel_f = scientific("fig4", "f")(panel_f)
panel_g = scientific("fig4", "g")(panel_g)
panel_h = scientific("fig4", "h")(panel_h)
panel_i = scientific("fig4", "i")(panel_i)
