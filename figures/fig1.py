"""Control drift and response change."""

import numpy as np

from ._marks import colorbar, facets, heatmap, ticks
from .style import (ARROW_GREY, BLUE, DIVERGING, GREEN, GREY, INK, INSET_GREY,
                    LIGHT, LINEAGE, RED, RESPONSE, SMALL_SIZE)


def _arrows(ax, data, *, inset=False):
    gray = INSET_GREY if inset else ARROW_GREY
    for mark, color, width in [('Project arrow', gray, .7), ('Mean arrow', INK, 1.45)]:
        arrows = data[data.mark.eq(mark)]
        ax.quiver(np.zeros(len(arrows)), np.zeros(len(arrows)), arrows.x, arrows.y,
                  angles='xy', scale_units='xy', scale=1, color=color,
                  width=(.012 if inset else .004) * width, label=mark, zorder=3)


def panel_b(data, ax):
    """Show drug responses in PC space and early-to-late control displacements."""
    for a, (group, part) in zip(facets(ax, 1, 3, bottom=.22), data.groupby('group', sort=False)):
        early = part[part.mark.eq('Early response')].set_index('pair')
        late = part[part.mark.eq('Late response')].set_index('pair').reindex(early.index)
        early_color, late_color = RESPONSE[group]
        a.plot([early.x, late.x], [early.y, late.y], color=ARROW_GREY, lw=.6)
        a.scatter(early.x, early.y, s=16, color=early_color, label='6 h')
        a.scatter(late.x, late.y, s=16, color=late_color, label='24 h')
        _arrows(a, part)
        a.update_datalim(part[['x', 'y']].to_numpy())
        a.autoscale_view()
        a.set(xlabel='PC1', ylabel='PC2', title=group, aspect='equal')
        windows = {'MCF7': (10, (-2.5, 2.27), (-2.73, 1.25), [.55, .12, .43, .40]),
                   'A549': (5, (-6.07, 3.21), (-4.18, 3.72), [.53, .57, .45, .40])}
        if group in windows:
            factor, xlim, ylim, position = windows[group]
            inset = a.inset_axes(position)
            _arrows(inset, part, inset=True)
            inset.set(xlim=xlim, ylim=ylim, xticks=[], yticks=[], aspect='equal')
            for spine in inset.spines.values():
                spine.set(visible=True, color=INSET_GREY)
            inset.set_title(f'Control ×{factor}', fontsize=SMALL_SIZE, pad=2)
        if group == 'VCaP':
            a.legend(loc='upper center', bbox_to_anchor=(.55, -.32), ncols=2, frameon=False)


def _horizontal_summary(ax, data, xlabel):
    for group, part in data.groupby('group', sort=False):
        color = LINEAGE[group]
        points = part[part.mark.eq('Point')]
        means = part[part.mark.eq('Mean')]
        limits = part[part.mark.eq('Limit')]
        ax.scatter(points.x, points.y, color=color, s=13, alpha=.55)
        ax.scatter(means.x, means.y, color=color, s=36, marker='D', zorder=4)
        ax.vlines(limits.x, limits.y - .27, limits.y + .27, color=GREY, linewidth=1.3)
    labels = data[data.mark.eq('Limit')]
    ax.set_yticks(labels.y, labels.group)
    ax.set(xlabel=xlabel, ylim=(-.4, 4.3))
    ax.plot([], [], marker='|', color=GREY, linestyle='none', label='95th-percentile null limit')
    ax.legend(frameon=False, loc='upper right')
    ax.axvline(0, color=LIGHT, linewidth=.8, zorder=0)


def panel_c(data, ax):
    """Show project observations, means and 95th-percentile null limits for H and Γ."""
    for a, (metric, part) in zip(facets(ax, 1, 2, left=.12, dx=.19),
                                 data.groupby('metric', sort=False)):
        _horizontal_summary(a, part, metric)


def panel_d(data, ax):
    """Show control programme effect directions and relative magnitudes."""
    groups = data.group.unique().tolist()
    for (direction, group), part in data.groupby(['direction', 'group'], sort=False):
        ax.scatter(part.x, np.repeat(groups.index(group), len(part)), s=15 * part['size'],
                   marker='^' if direction == 'up' else 'v', color=RESPONSE['A549'][1] if direction == 'up' else GREEN)
    labels = data[['x', 'programme', 'band']].drop_duplicates().sort_values('x')
    ax.set_xticks(labels.x, labels.programme, rotation=60, ha='right')
    ax.set_yticks(range(len(groups)), groups)
    ax.set(xlim=(-.65, labels.x.max() + .65), ylim=(2.5, -.5))
    for band, part in labels.groupby('band', sort=False):
        ax.axvline(part.x.min() - .5, color=LIGHT, linewidth=.6)
        ax.text((part.x.min() + part.x.max()) / 2, 1.01, band,
                transform=ax.get_xaxis_transform(), ha='center', fontsize=8)


def panel_e(data, ax):
    """Show same-compound correlation gains and the supplied permutation limits."""
    _horizontal_summary(ax, data, 'Cross-project correlation gain')


def panel_f(data, ax):
    """Show split-half change energies for project-shared and drug-specific effects."""
    for (group, metric), part in data.groupby(['group', 'metric'], sort=False):
        points = part[part.mark.eq('Point')]
        color = LINEAGE[group]
        ax.scatter(points.x, points.y, s=14, facecolors=color if metric == 'Shared' else 'none',
                   edgecolors=color, alpha=.65, linewidths=.6)
        means = part[part.mark.eq('Mean')]
        ax.hlines(means.y, 0, means.x, color=color, linewidth=1.8,
                  linestyles='-' if metric == 'Shared' else '--')
    labels = data[data.mark.eq('Mean') & data.metric.eq('Specific')]
    ax.set_yticks(labels.y - .12, labels.group)
    ax.set(xlabel='Change energy', ylim=(-.4, 4.3))
    ax.axvline(0, color=LIGHT, linewidth=.8)
    for metric, fill in [('Project-shared', INK), ('Drug-specific', 'none')]:
        ax.scatter([], [], facecolors=fill, edgecolors=INK, label=metric)
    ax.legend(frameon=False)


def panel_g(data, ax):
    """Show split-well same- and other-drug correlations and supplied medians."""
    for a, (interval, part) in zip(facets(ax, 1, 3, bottom=.26), data.groupby('interval', sort=False)):
        for x, (view, rows) in enumerate(part.groupby('view', sort=False)):
            for offset, col, label in [(-.16, 'same_median', 'Same drug'),
                                       (.16, 'other_median', 'Other drug')]:
                color = LINEAGE[view]
                a.scatter(np.repeat(x + offset, rows.mark.eq('Point').sum()),
                          rows.loc[rows.mark.eq('Point'), col], s=10, color=color,
                          marker='o' if offset < 0 else 's', alpha=.38,
                          label=label if x == 0 else None)
                a.hlines(rows.loc[rows.mark.eq('Median'), col], x + offset - .12,
                         x + offset + .12, color=color, linewidth=1.8)
        ticks(a, part.view.unique(), rotate=30)
        a.set(title=interval if interval.endswith('h') else interval + ' h', ylim=(-.08, 1))
        a.axhline(0, color=LIGHT, linewidth=.7)
    ax.child_axes[0].set_ylabel('Response-change correlation')
    ax.child_axes[-1].legend(frameon=False, loc='center right')


def panel_h(data, ax):
    """Show per-gene noise, drift and drug-response energies across split wells."""
    for i, (interval, part) in enumerate(data.groupby('interval', sort=False)):
        for j, (col, label, color) in enumerate([
            ('technical_null', 'Technical null', GREY), ('dmso_drift', 'DMSO drift', BLUE),
            ('drug_response_change', 'Drug response change', RED),
        ]):
            x = i + (j - 1) * .21
            points = part.loc[part.mark.eq('Point'), col]
            ax.scatter(np.repeat(x, len(points)), points, color=color, alpha=.35, s=13)
            ax.scatter([x], part.loc[part.mark.eq('Median'), col], marker='D', color=color,
                       s=31, label=label if i == 0 else None)
    ticks(ax, data.interval.unique())
    ax.set_ylabel('Energy per gene')
    ax.legend(frameon=False)


def panel_i(data, ax):
    """Show the displayed cosine matrix for 6–32 h changes, grouped by target class."""
    matrix = data.pivot(index='y', columns='x', values='cosine').sort_index().sort_index(axis=1)
    image = heatmap(ax, matrix, DIVERGING, vmin=-.6, vmax=.6)
    group = data[['y', 'group']].drop_duplicates().sort_values('y')
    centers, labels = [], []
    for label, part in group.groupby('group', sort=False):
        centers.append((part.y.min() + part.y.max()) / 2)
        labels.append(label)
        if part.y.min() > 0:
            ax.axhline(part.y.min() - .5, color=INK, lw=.55)
            ax.axvline(part.y.min() - .5, color=INK, lw=.55)
    ax.set_xticks(centers, labels, rotation=55, ha='right')
    ax.set_yticks(centers, labels)
    ax.set_aspect('equal')
    colorbar(ax, image, 'Cosine similarity')


def panel_j(data, ax):
    """Show 6 h and 48 h DMSO programme means, standard deviations and changes."""
    labels = data.programme.unique().tolist()
    axes = facets(ax, 1, 2, left=.17, dx=.17)
    for a, (view, part) in zip(axes, data.groupby('view', sort=False)):
        for row in part.itertuples():
            y = labels.index(row.programme)
            a.plot([row.mean_6h, row.mean_48h], [y, y], color=LIGHT, lw=1)
            for hour, marker, color in [('6h', 'o', GREY), ('48h', 'D', LINEAGE[view])]:
                a.errorbar(getattr(row, f'mean_{hour}'), y, xerr=getattr(row, f'sd_{hour}'),
                           color=color, marker=marker, capsize=2, lw=1, label=hour if y == 0 else None)
            a.text(1.02, y, f'{row.annotation:+.2f}', transform=a.get_yaxis_transform(),
                   fontsize=8, va='center')
        a.axvline(0, color=LIGHT, linewidth=.7)
        a.set_yticks(range(len(labels)), labels)
        a.set(title=view, ylim=(len(labels) - .5, -.5), xlabel='Programme score')
        a.legend(frameon=False, loc='lower right', bbox_to_anchor=(1, -.32), ncols=2)


from ._prepare import scientific
panel_b = scientific("fig1", "b")(panel_b)
panel_c = scientific("fig1", "c")(panel_c)
panel_d = scientific("fig1", "d")(panel_d)
panel_e = scientific("fig1", "e")(panel_e)
panel_f = scientific("fig1", "f")(panel_f)
panel_g = scientific("fig1", "g")(panel_g)
panel_h = scientific("fig1", "h")(panel_h)
panel_i = scientific("fig1", "i")(panel_i)
panel_j = scientific("fig1", "j")(panel_j)
