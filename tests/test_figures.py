import importlib
import io

import matplotlib
import numpy as np
import pytest

matplotlib.use('Agg')
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from figures.data import INDEX, REQUIRED, load_panel, load_table, panel_index
from figures.plot import main, plot_panel


PANELS = [(figure, panel) for figure, panels in REQUIRED.items() for panel in panels]


def _has_marks(ax):
    return (any((ax.lines, ax.collections, ax.patches, ax.images))
            or any(_has_marks(child) for child in ax.child_axes))


@pytest.mark.parametrize('figure,panel', PANELS, ids=[f + p for f, p in PANELS])
def test_panel_draws_artists(figure, panel):
    data = load_panel(figure, panel)
    assert not data.isna().all().any()
    render = getattr(importlib.import_module(f'figures.{figure}'), f'panel_{panel}')
    fig = Figure(figsize=(12, 7))
    canvas = FigureCanvasAgg(fig)
    ax = fig.subplots()
    render(data, ax)
    assert _has_marks(ax)
    canvas.print_png(io.BytesIO())


def test_loader_rejects_missing_scientific_column(tmp_path):
    index = tmp_path / INDEX
    index.parent.mkdir(parents=True)
    entry = panel_index().query("figure == 'Fig1' and panel == 'e'").copy()
    entry['rows'] = 1
    entry.to_csv(index, index=False)
    source = tmp_path / entry.source_data.iloc[0]
    source.parent.mkdir()
    source.write_text('cell_line,statistic\nMCF7,estimate\n', encoding='utf-8')
    with pytest.raises(ValueError, match="fig1e: missing column 'value'"):
        load_table('fig1', 'e', root=tmp_path, required=['value'])


def test_loader_rejects_entirely_blank_column(tmp_path):
    index = tmp_path / INDEX
    index.parent.mkdir(parents=True)
    entry = panel_index().query("figure == 'Fig1' and panel == 'e'").copy()
    entry['rows'] = 1
    entry.to_csv(index, index=False)
    source = tmp_path / entry.source_data.iloc[0]
    source.parent.mkdir()
    source.write_text('cell_line,value\nMCF7,\n', encoding='utf-8')
    with pytest.raises(ValueError, match='entirely empty column'):
        load_table('fig1', 'e', root=tmp_path)


def test_cli_single_panel(tmp_path):
    output = tmp_path / 'panel.png'
    main(['fig3', 'c', '--out', str(output)])
    assert output.stat().st_size > 0


@pytest.mark.parametrize('figure', ['fig3', 'fig4'])
def test_schematic_source_data_has_no_plotting_renderer(figure):
    assert not load_panel(figure, 'a').empty
    with pytest.raises(ValueError, match=f'{figure}a: no plotting renderer'):
        plot_panel(figure, 'a')


def test_population_density_shares_control_and_varies_by_method():
    from figures.fig4 import panel_d

    ax = Figure().subplots()
    panel_d(load_panel('fig4', 'd'), ax)
    assert len(ax.child_axes) == 8
    for lineage in (ax.child_axes[:4], ax.child_axes[4:]):
        controls = [panel.images[0] for panel in lineage]
        assert all(np.array_equal(layer.get_array(), controls[0].get_array()) for layer in controls)
        densities = [layer.get_array()[..., 3] for layer in [panel.images[1] for panel in lineage]]
        assert len({density.tobytes() for density in densities}) == 4


def test_error_bars_have_clipped_prnet_values():
    from figures.fig3 import panel_c
    from figures.style import METHOD, WHITE

    ax = Figure().subplots()
    panel_c(load_panel('fig3', 'c'), ax)
    for index, label in [(1, '56.6'), (3, '60.2')]:
        metric = ax.child_axes[index]
        row = [tick.get_text() for tick in metric.get_yticklabels()].index('PRnet')
        bar, = [p for p in metric.patches if p.get_y() + p.get_height() / 2 == pytest.approx(row)]
        assert bar.get_width() == pytest.approx(metric.get_xlim()[1])
        assert matplotlib.colors.to_hex(bar.get_facecolor()) == METHOD['PRnet']
        assert any(line.get_color() == WHITE for line in metric.lines)
        value, = [text for text in metric.texts if text.get_text() == label]
        assert 0 < value.xy[0] < 1 and value.xy[1] == row


def test_half_time_scales_and_margin_labels():
    from matplotlib import pyplot as plt
    from matplotlib.transforms import Bbox

    fig = plot_panel('fig3', 'f')
    try:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        amplitude, timing, second_amplitude, _ = fig.axes[0].child_axes
        assert timing.images[0].get_clim() == (6, 48)
        assert list(timing.child_axes[0].get_yticks()) == [6, 24, 48]
        for ax in (amplitude, second_amplitude):
            labels = Bbox.union([label.get_window_extent(renderer) for label in ax.get_yticklabels()])
            assert {text.get_text() for text in ax.texts} == {'Topo', 'HDAC'}
            assert all(text.get_rotation() == 90 and text.get_window_extent(renderer).x1 < labels.x0
                       for text in ax.texts)
    finally:
        plt.close(fig)


def test_screening_heatmap_labels_align_with_mean_strip():
    from figures.fig4 import panel_g

    ax = Figure().subplots()
    panel_g(load_panel('fig4', 'g'), ax)
    tiles, means = ax.child_axes
    assert len(tiles.get_xticklabels()) == len(means.lines) - 1 == 9
    assert tiles.get_shared_x_axes().joined(tiles, means)


def test_control_insets_have_visible_mean_displacements():
    from figures.fig1 import panel_b

    data = load_table('fig1', 'b', 'controls')
    ax = Figure().subplots()
    panel_b(load_panel('fig1', 'b'), ax)
    for group, panel in zip(('MCF7', 'A549'), ax.child_axes):
        inset, = panel.child_axes
        _, mean = inset.collections
        x, y = data[data.cell_line.eq(group) & data.statistic.eq('equal_project_mean')][['pc1', 'pc2']].iloc[0]
        assert (mean.U[0], mean.V[0]) == pytest.approx((x, y))
        assert inset.get_xlim()[0] < x < inset.get_xlim()[1]
        assert inset.get_ylim()[0] < y < inset.get_ylim()[1]
