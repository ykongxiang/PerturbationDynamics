"""Regulatory recovery and flow attribution."""

import numpy as np
from matplotlib.lines import Line2D

from ._marks import colorbar, facets, interval_points, ticks
from .style import (BLUE, GREEN, GREY, INK, LIGHT, MUTED_GREY, PURPLE, RED,
                    SEQUENTIAL, SLATE, SMALL_SIZE, WHITE)


TOPOLOGY = {'Lin.': BLUE, 'Conv.': GREEN, 'Cyc.': PURPLE, 'All': INK}


def panel_a(data, ax):
    """Show simulated regulation recovery, sign accuracy and chance references."""
    axes = facets(ax, 1, 3, left=.08, bottom=.22, dx=.12)
    metrics = ('Precision / random', 'AUPRC / random', 'Balanced sign accuracy')
    for a, metric in zip(axes, metrics):
        part = data[data.metric.eq(metric)]
        a.axhline(.5 if metric == 'Balanced sign accuracy' else 1, color=GREY, linestyle=':', lw=.9)
        a.set_ylabel(metric)
        if metric == 'Precision / random':
            for label, rows in part.groupby('topology', sort=False):
                rows = rows.sort_values('k')
                color = TOPOLOGY[label]
                a.plot(rows.k, rows.value, color=color, label=label, lw=1.8 if label == 'All' else .8)
                if rows.ci_low.notna().all():
                    a.fill_between(rows.k, rows.ci_low, rows.ci_high, color=color, alpha=.17)
            a.set(xscale='log', xlabel='Top k edges')
        else:
            for i, (_, row) in enumerate(part.iterrows()):
                interval_points(a, [i], row.to_frame().T, TOPOLOGY[row.topology])
            ticks(a, part.topology)
            a.set(xlim=(-.5, len(part) - .5), ylim=(0, 1 if metric == 'Balanced sign accuracy' else None))
    axes[0].legend(frameon=False)


def panel_b(data, ax):
    """Show mean static-network ranks with blank inapplicable cells."""
    axes = facets(ax, 1, 2, left=.18, right=.90, bottom=.21, dx=.11)
    methods = data.method.unique().tolist()
    for a, (label, part) in zip(axes, data.groupby('benchmark', sort=False)):
        metrics = part.metric.unique().tolist()
        matrix = part.pivot(index='method', columns='metric', values='value')
        values = matrix.reindex(index=methods, columns=metrics)
        cmap = SEQUENTIAL.reversed().with_extremes(bad=WHITE)
        image = a.imshow(values, cmap=cmap, interpolation='none', aspect='auto', vmin=1, vmax=9)
        for row in part.itertuples():
            a.text(metrics.index(row.metric), methods.index(row.method), f'{row.value:.1f}',
                   color=WHITE if row.value < 4 else INK, ha='center', va='center', fontsize=8)
        ticks(a, metrics, rotate=40)
        a.set_yticks(range(len(methods)), methods if a is axes[0] else [''] * len(methods))
        a.tick_params(length=0)
        a.set_title(label)
    colorbar(axes[-1], image, 'Mean rank (lower is better)')


def _flow_edges(ax, edges):
    sources = edges.source.unique().tolist()
    targets = edges.target.unique().tolist()
    nodes = [{name: y for name, y in zip(side, np.linspace(.87, .12, len(side)))}
             for side in (sources, targets)]
    scale = edges.value.abs().max()
    for row in edges.itertuples():
        ax.annotate('', xy=(.77, nodes[1][row.target]), xytext=(.26, nodes[0][row.source]),
                    arrowprops={'arrowstyle': '->', 'color': RED if row.value > 0 else BLUE,
                                'linewidth': .55 + 1.65 * abs(row.value) / scale,
                                'linestyle': '-' if row.support == 1 else '--'})
    for x, align, side in zip([.24, .79], ['right', 'left'], nodes):
        for name, y in side.items():
            ax.text(x, y, name, ha=align, va='center', fontsize=8)
    ax.set_axis_off()


def panel_c(data, ax):
    """Show signed source contributions and the supplied directed flow subgraphs."""
    axes = facets(ax, 2, 2, left=.13, bottom=.20, dx=.12, dy=.27)
    for i, (label, part) in enumerate(data.groupby('case', sort=False)):
        a = axes[2 * i]
        bars = part[part.mark.eq('Bar')]
        y = np.arange(len(bars))
        a.barh(y, bars.value, color=[RED if x > 0 else BLUE for x in bars.value])
        a.set_yticks(y, bars.source)
        a.invert_yaxis()
        a.axvline(0, color=GREY, lw=.7)
        a.set(title=label, xlabel='Incoming G2/M flow' if i == 0 else 'Outgoing flow')
        graph = axes[2 * i + 1]
        _flow_edges(graph, part[part.mark.eq('Edge')])
        graph.set_title('G2/M subgraph' if i == 0 else 'p53 subgraph')
    styles = [Line2D([], [], color=RED, label='Positive'), Line2D([], [], color=BLUE, label='Negative'),
              Line2D([], [], color=INK, linestyle='--', label='Unannotated edge')]
    ax.legend(handles=styles, loc='lower center', ncols=3, frameon=False)
    ax.text(.5, .09, '* Source with a CollecTRI-supported outgoing edge', ha='center', transform=ax.transAxes)


def panel_d(data, ax):
    """Show velocity changes after control- and drug-flow deletions, with calculated ratios."""
    axes = facets(ax, 1, 2, left=.10, bottom=.25, dx=.17)
    for a, (dataset, part) in zip(axes, data.groupby('dataset', sort=False)):
        columns = part.axis.unique().tolist()
        for i, (method, rows) in enumerate(part.groupby('method', sort=False)):
            color = SLATE if 'control-flow' in method else RED
            x = np.array([columns.index(c) for c in rows.axis]) + (i - .5) * .32
            a.bar(x, rows.value, color=color, width=.30, label=method.removeprefix('■ '), alpha=.56)
            interval_points(a, x, rows, color)
            for pos, (_, row) in zip(x, rows.iterrows()):
                if isinstance(row.annotation, str):
                    a.annotate(row.annotation, (pos, row.ci_high), xytext=(0, 4),
                               textcoords='offset points', ha='center', color=color)
        ticks(a, [f'{c.capitalize()} velocity' for c in columns])
        a.set(title=dataset, ylabel='Velocity change', ylim=(0, part.ci_high.max() * 1.2))
    handles, labels = axes[0].get_legend_handles_labels()
    ax.legend(handles, labels, loc='lower center', ncols=2, frameon=False)


def _k_ticks(ax, data):
    k = sorted(data.k.dropna().unique())
    ax.set_xscale('log')
    ax.set_xticks(k, [f'{value:g}' for value in k])
    ax.minorticks_off()
    ax.set_xlabel('Top k edges')


def panel_e(data, ax):
    """Show programme-velocity changes across deletion rankings and edge counts."""
    axes = facets(ax, 1, 3, left=.10, bottom=.26, dx=.12)
    colors = {'Flow': RED, 'Gradient × input': BLUE, 'Static |W|': SLATE, 'Random': MUTED_GREY}
    for a, (dataset, part) in zip(axes, data.groupby('dataset', sort=False)):
        for method, rows in part.groupby('method', sort=False):
            rows = rows.sort_values('k')
            color = colors[method]
            a.fill_between(rows.k, rows.ci_low, rows.ci_high, color=color, alpha=.16)
            a.plot(rows.k, rows.value, 'o--' if method == 'Gradient × input' else 'o-',
                   color=color, markersize=3, lw=1.1, label=method)
        _k_ticks(a, part)
        a.set(title=dataset, ylabel='Programme-velocity change', ylim=(0, None))
    handles, labels = axes[0].get_legend_handles_labels()
    ax.legend(handles, labels, loc='lower center', ncols=4, frameon=False)


def panel_f(data, ax):
    """Show enrichment along true paths from knocked-out factors and calculated annotations."""
    part = data[data.value.notna()]
    for i, (reference, rows) in enumerate(part.groupby('reference', sort=False)):
        rows = rows.sort_values('k')
        interval_points(ax, rows.k.to_numpy(), rows, (MUTED_GREY, SLATE)[i], connect=True, label=reference)
    for i, note in enumerate(data.annotation.dropna()):
        ax.text(.025, .96 - .07 * i, note, va='top', transform=ax.transAxes, fontsize=SMALL_SIZE)
    _k_ticks(ax, part)
    ax.axhline(1, color=LIGHT, lw=.8, linestyle=':')
    ax.set(ylabel='Path enrichment (odds ratio)', ylim=(0, part.ci_high.max() * 1.28))
    ax.legend(frameon=False, loc='lower right')


def panel_g(data, ax):
    """Show STRING physical-interaction enrichment versus degree/expression-matched nulls."""
    for i, (method, rows) in enumerate(data.groupby('method', sort=False)):
        rows = rows.sort_values('k')
        interval_points(ax, rows.k.to_numpy(), rows, (RED, SLATE)[i], connect=True, label=method)
    _k_ticks(ax, data)
    ax.axhline(1, color=GREY, lw=.8, linestyle=':')
    ax.set(ylabel='Physical-interaction enrichment (fold)', ylim=(0, None))
    ax.legend(frameon=False)


from ._prepare import scientific
panel_a = scientific("fig5", "a")(panel_a)
panel_b = scientific("fig5", "b")(panel_b)
panel_c = scientific("fig5", "c")(panel_c)
panel_d = scientific("fig5", "d")(panel_d)
panel_e = scientific("fig5", "e")(panel_e)
panel_f = scientific("fig5", "f")(panel_f)
panel_g = scientific("fig5", "g")(panel_g)
