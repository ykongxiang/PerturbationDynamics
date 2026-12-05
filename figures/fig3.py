"""L1000 forecasts and transfer benchmarks."""

import numpy as np

from ._marks import benchmark, colorbar, facets, heatmap, outline, programme_tiles, ticks
from .style import GREY, INK, LIGHT, METHOD, RED, SCORE_MARKS, SMALL_SIZE, WHITE


def panel_b(data, ax):
    """Show four forward-looking prediction metrics and calculated lead labels."""
    limits = [part.loc[part.mark.eq('Bar'), ['value', 'ci_high']].max().max() * 1.06
              for _, part in data.groupby('metric', sort=False)]
    benchmark(ax, data, limits)


def panel_c(data, ax):
    """Show response metrics by method, strata and off-scale labels."""
    benchmark(ax, data, (.43032, 4.46843, .82195, 5.87573))


def panel_d(data, ax):
    """Show programme scores and measured-versus-predicted responses at held-out 48 h."""
    axes = facets(ax, 1, 3, left=.065, right=.99, dx=.13, bottom=.29)
    scores = data[data.programme.notna()]
    a = axes[0]
    methods = scores.method.unique().tolist()
    programmes = scores.programme.unique().tolist()
    for (programme, method), part in scores.groupby(['programme', 'method'], sort=False):
        x = programmes.index(programme) + .19 * (methods.index(method) - 1.5)
        marker, color = SCORE_MARKS[method]
        a.scatter(np.repeat(x, len(part)), part.value, marker=marker, color=color, s=12, alpha=.5,
                  edgecolors=WHITE, linewidths=.4, label=method if programme == programmes[0] else None)
        a.scatter([x], [part.value.mean()], marker=marker, color=color, s=50,
                  edgecolors=WHITE, linewidths=.5)
    a.axhline(0, color=LIGHT, linewidth=.8)
    ticks(a, programmes)
    a.set(ylabel='Programme score', title='A549 topoisomerase inhibitors')
    handles, labels = a.get_legend_handles_labels()
    ax.legend(handles, labels, frameon=False, loc='lower left', ncols=4)
    pairs = data[data.parent.notna()]
    low = np.floor(pairs[['measured', 'predicted']].to_numpy().min())
    high = np.ceil(pairs[['measured', 'predicted']].to_numpy().max())
    for a, (parent, part) in zip(axes[1:], pairs.groupby('parent', sort=False)):
        a.plot([low, high], [low, high], linestyle=':', lw=.8, color=GREY)
        a.scatter(part.measured, part.predicted, s=5, alpha=.36, color=RED, linewidths=0)
        a.text(.05, .95, part.annotation.dropna().iloc[0], transform=a.transAxes, va='top')
        a.set(title=parent, xlabel='Measured expression', ylabel='Predicted expression',
              xlim=(low, high), ylim=(low, high), aspect='equal')


def panel_e(data, ax):
    """Show AUROCs ordered by Kairos, with calculated best-slot outlines and counts."""
    ax.set_axis_off()
    grid = ax.inset_axes([.33, .44, .58, .54])
    mean = ax.inset_axes([.33, .27, .58, .12])
    best = ax.inset_axes([.33, .13, .58, .09])
    tile = data[data.mark.eq('Tile')]
    rows = tile[tile.method.eq('Kairos')].sort_values('value', ascending=False, kind='stable').slot.tolist()
    methods = tile.method.unique().tolist()
    matrix = tile.pivot(index='slot', columns='method', values='value').reindex(index=rows, columns=methods)
    image = heatmap(grid, matrix, vmin=0, vmax=1)
    grid.set_yticks(range(len(rows)), rows)
    grid.set_xticks([])
    for row in data[data.mark.eq('Outline')].itertuples():
        outline(grid, methods.index(row.method), rows.index(row.slot))
    colorbar(grid, image, 'AUROC')
    summary = data[data.slot.isna()].pivot(index='method', columns='mark', values='value').reindex(methods)
    colors = [METHOD[m] for m in methods]
    x = np.arange(len(methods))
    mean.bar(x, summary['Mean'], color=colors)
    mean.set(ylabel='Mean AUROC', ylim=(0, 1), xlim=(-.5, len(methods) - .5), xticks=[])
    best.bar(x, summary['Best including ties'], color=LIGHT, label='Including ties')
    best.bar(x, summary['Sole best'], color=colors, label='Sole best')
    best.set(ylabel='Best slots', xlim=mean.get_xlim())
    ticks(best, methods, rotate=45)
    best.legend(loc='upper left', bbox_to_anchor=(1, 1), frameon=False)


def panel_f(data, ax):
    """Show topoisomerase/HDAC programme amplitudes and half-change times."""
    axes = facets(ax, 2, 2, left=.20, right=.91, bottom=.14, top=.95, dx=.14, dy=.19)
    for a, ((cell, series), part) in zip(axes, data.groupby(['cell', 'series'], sort=False)):
        cell_rows = data[data.cell.eq(cell)]
        rows = cell_rows.parent.unique().tolist()
        programmes = cell_rows.programme.unique().tolist()
        signed = series.startswith('Δ')
        image = programme_tiles(a, part, 'parent', rows, programmes, signed=signed,
                                limits=(-.7, .7) if signed else (6, 48), rotation=90)
        if a in axes[:2]:
            bar = colorbar(a, image, 'Δ' if signed else 't½ (h)')
            bar.set_ticks([-.7, 0, .7] if signed else [6, 24, 48])
        if not signed:
            a.tick_params(axis='y', labelleft=False)
        for group, members in cell_rows.groupby('group', sort=False):
            indices = [rows.index(parent) for parent in members.parent.unique()]
            if min(indices):
                a.axhline(min(indices) - .5, color=INK, lw=.7)
            if signed:
                center = (min(indices) + max(indices)) / 2
                a.annotate(group, (0, center), xycoords=a.get_yaxis_transform(),
                           xytext=(-79, 0), textcoords='offset points', rotation=90,
                           ha='center', va='center', fontsize=SMALL_SIZE, annotation_clip=False)
        a.set_title(f'{cell} · {series}')


def _score(data, ax, ylabel, reference):
    bars = data[data.mark.eq('Bar')]
    methods = bars.method.tolist()
    x = np.arange(len(methods))
    ax.bar(x, bars.value, color=[METHOD.get(m, GREY) for m in methods],
           yerr=bars.sd, capsize=2, error_kw={'linewidth': .8})
    points = data[data.mark.eq('Point')]
    ax.scatter([methods.index(m) for m in points.method], points.value, s=13,
               edgecolors=INK, facecolors=WHITE, linewidths=.55, alpha=.75, zorder=3)
    ax.axhline(reference, color=GREY, linestyle='--', lw=1)
    ticks(ax, methods, rotate=38)
    ax.set_ylabel(ylabel)


def panel_g(data, ax):
    """Show mean AUROC and separate scores for nine programme modules."""
    _score(data, ax, 'Nine-module AUROC', .5)


def panel_h(data, ax):
    """Show sci-Plex3 transfer scores for 21 parents."""
    _score(data, ax, 'sci-Plex3 transfer score', 0)


def panel_i(data, ax):
    """Show next-step direction accuracy and scores for four strata."""
    _score(data, ax, 'Next-step direction accuracy', .5)


from ._prepare import scientific
panel_b = scientific("fig3", "b")(panel_b)
panel_c = scientific("fig3", "c")(panel_c)
panel_d = scientific("fig3", "d")(panel_d)
panel_e = scientific("fig3", "e")(panel_e)
panel_f = scientific("fig3", "f")(panel_f)
panel_g = scientific("fig3", "g")(panel_g)
panel_h = scientific("fig3", "h")(panel_h)
panel_i = scientific("fig3", "i")(panel_i)
