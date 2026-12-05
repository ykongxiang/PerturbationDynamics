"""Shared layouts and marks for the panel renderers."""

import numpy as np
from matplotlib import colormaps
from matplotlib.patches import Rectangle

from .style import DIVERGING, GREY, INK, LIGHT, METHOD, RED, SEQUENTIAL, WHITE


def facets(ax, rows, cols, *, left=.08, bottom=.19, right=.98, top=.91, dx=.12, dy=.22):
    """Lay out internal axes in row-major order inside the panel axes."""
    ax.set_axis_off()
    w = (right - left - dx * (cols - 1)) / cols
    h = (top - bottom - dy * (rows - 1)) / rows
    return [ax.inset_axes([left + j * (w + dx), top - h - i * (h + dy), w, h])
            for i in range(rows) for j in range(cols)]


def colorbar(ax, artist, label):
    bar = ax.figure.colorbar(artist, cax=ax.inset_axes([1.03, .08, .035, .84]))
    bar.set_label(label)
    return bar


def ticks(ax, labels, *, rotate=0):
    ax.set_xticks(range(len(labels)), labels, rotation=rotate,
                  ha='right' if rotate else 'center')


def heatmap(ax, values, cmap=SEQUENTIAL, **norm):
    cmap = colormaps.get_cmap(cmap).with_extremes(bad=LIGHT)
    image = ax.imshow(values, cmap=cmap, interpolation='none', aspect='auto', **norm)
    ax.tick_params(length=0)
    return image


def outline(ax, x, y, *, dashed=False):
    ax.add_patch(Rectangle((x - .48, y - .48), .96, .96, fill=False,
                           edgecolor=INK, linewidth=1, linestyle='--' if dashed else '-'))


def programme_tiles(ax, data, row_key, rows, columns, *, signed, limits, rotation=45):
    """Draw programme tiles with the supplied ring and frame flags."""
    data = data.copy()
    if 'mask' in data:
        data.loc[data['mask'].notna(), 'value'] = np.nan
    matrix = data.pivot(index=row_key, columns='programme', values='value')
    matrix = matrix.reindex(index=rows, columns=columns)
    image = heatmap(ax, matrix, DIVERGING if signed else SEQUENTIAL,
                    vmin=limits[0], vmax=limits[1])
    for row in data.to_dict('records'):
        x, y = columns.index(row['programme']), rows.index(row[row_key])
        if row['ring'] == 1:
            ax.scatter(x, y, marker='o', s=21, facecolors='none', edgecolors=INK, linewidths=.7)
        if row['frame'] in (1, 2):
            outline(ax, x, y, dashed=row['frame'] == 2)
    ticks(ax, columns, rotate=rotation)
    ax.set_yticks(range(len(rows)), rows)
    return image


def _clipped_bar(ax, y, maximum, row):
    ax.barh(y, maximum, color=METHOD[row.method], height=.66)
    transform = ax.get_yaxis_transform()
    ax.plot([.80, .83], [y + .34, y - .34], color=WHITE, lw=1.6, transform=transform, zorder=4)
    ax.annotate(row.annotation, (.98, y), xycoords=transform,
                ha='right', va='center', weight='bold', zorder=5)


def benchmark(ax, data, limits, *, orders=None, show_unavailable=False):
    """Draw horizontal benchmark bars, strata, leads and explicit axis breaks."""
    axes = facets(ax, 2, 2, left=.14, right=.995, bottom=.06, top=.94, dx=.19, dy=.18)
    for a, (metric, subset), maximum in zip(axes, data.groupby('metric', sort=False), limits):
        methods = subset.method.unique().tolist()
        if orders and metric in orders:
            methods = orders[metric]
        if show_unavailable and 'MMD²' in metric and 'Train Mean' not in methods:
            methods = [*methods, 'Train Mean']
        y = {method: i for i, method in enumerate(methods)}
        bars = subset[subset.mark.eq('Bar') & subset.value.notna()]
        points = subset[subset.mark.eq('Point') & subset.value.notna()]
        a.barh(bars.method.map(y), bars.value, color=bars.method.map(METHOD), height=.66)
        if {'ci_low', 'ci_high'} <= set(bars.columns):
            # Each method's own 95% bootstrap interval; bars cut at the axis limit carry none.
            span = bars.dropna(subset=['ci_low', 'ci_high'])
            a.hlines(span.method.map(y), span.ci_low, span.ci_high, color=INK, linewidth=.7, zorder=4)
            for column in ('ci_low', 'ci_high'):
                a.plot(span[column], span.method.map(y), linestyle='none', marker='|',
                       markersize=3, color=INK, markeredgewidth=.7, zorder=4)
        if not points.empty:
            offset = .10 * (points.position - 2.5).fillna(0) if 'position' in points else 0
            a.scatter(points.value, points.method.map(y) + offset, s=8, facecolors=WHITE,
                      edgecolors=INK, linewidths=.45, zorder=3)
        if 'over_limit' in subset:
            for row in subset[subset.over_limit.eq(1)].itertuples():
                _clipped_bar(a, y[row.method], maximum, row)
        if show_unavailable and 'Train Mean' in y and 'Train Mean' not in bars.method.values:
            a.text(.03, y['Train Mean'], 'Unavailable', transform=a.get_yaxis_transform(),
                   color=GREY, va='center')
        for row in subset[subset.mark.eq('Label')].itertuples():
            a.set_title(row.annotation, color=RED, loc='right')
        a.set(ylim=(len(methods) - .5, -.5), xlim=(0, maximum))
        a.set_yticks(range(len(methods)), methods)
        a.tick_params(axis='y', length=0)
        a.set_title(metric, loc='left')


def interval_points(ax, x, data, color, *, marker='o', connect=False, label=None):
    """Plot points and the supplied interval endpoints (including one-sided CIs)."""
    ax.plot(x, data.value, marker=marker, color=color, linestyle='-' if connect else 'none',
            label=label, zorder=3)
    value = data.value.to_numpy(dtype=float)
    bounds = [data[col].to_numpy(dtype=float) for col in ('ci_low', 'ci_high')]
    low, high = [np.where(np.isnan(bound), value, bound) for bound in bounds]
    ax.vlines(x, low, high, color=color, linewidth=1.1)
    for bound in bounds:
        valid = ~np.isnan(bound)
        if valid.any():
            ax.scatter(np.asarray(x)[valid], bound[valid], marker='_', s=18,
                       color=color, linewidths=.8)
