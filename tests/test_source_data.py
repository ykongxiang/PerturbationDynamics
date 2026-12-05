"""Scientific integrity checks for every public Source Data table."""
import numpy as np

from figures.data import ROOT, load_table, panel_index


def test_inventory_covers_all_tables_without_rendering_fields():
    index = panel_index()
    assert len(index) == 39
    assert len(index[['figure', 'panel']].drop_duplicates()) == 34
    supplied = {str(path.relative_to(ROOT)) for path in
                (ROOT / 'results/source_data').glob('fig*/*.csv')}
    assert set(index.source_data) == supplied
    forbidden = {'mark', 'annotation', 'position', 'ring', 'frame', 'mask',
                 'x', 'y', 'xmin', 'xmax', 'ymin', 'ymax', 'path', 'image'}
    for entry in index.itertuples():
        data = load_table(entry.figure, entry.panel, entry.table)
        assert not forbidden.intersection(data.columns)
        assert not data.columns.str.startswith('Unnamed:').any()
        assert not data.isna().all(axis=1).any()
    assert not list((ROOT / 'results/source_data').rglob('*.png'))


def test_cosines_retain_values_beyond_display_limits():
    data = load_table('fig1', 'i')
    matrix = data.pivot(index='row_entry', columns='column_entry', values='cosine_similarity')
    assert matrix.shape == (88, 88)
    np.testing.assert_allclose(matrix, matrix.T, atol=1e-12)
    np.testing.assert_allclose(np.diag(matrix), 1, atol=1e-12)
    assert data.cosine_similarity.max() > .6


def test_off_scale_estimates_and_intervals_are_scientific_values():
    scores = load_table('fig3', 'c', 'scores')
    prnet = scores[scores.method.eq('PRnet') & scores.statistic.eq('macro_mean')]
    assert (prnet.loc[prnet.metric.str.contains('MSE'), 'value'] > 50).all()
    lineage = load_table('fig4', 'e')
    assert lineage.mmd2.max() > .25
    assert lineage.ci_high.max() > .25
    assert (lineage.ci_low <= lineage.mmd2).all()
    assert (lineage.mmd2 <= lineage.ci_high).all()


def test_expression_pairs_have_gene_identifiers():
    data = load_table('fig3', 'd', 'expression')
    pairs = list(data.groupby(['parent_id', 'fold']))
    assert len(pairs) == 2
    for _, pair in pairs:
        assert len(pair) == pair.gene_id.nunique() == 978
        assert pair[['measured', 'predicted']].notna().all().all()


def test_density_coordinates_include_measured_controls_and_generated_cells():
    data = load_table('fig4', 'd')
    assert len(data) == 23135
    assert set(data.cell_line) == {'A549', 'THP-1'}
    assert not data.duplicated(['cell_line', 'method', 'cell_index']).any()
    counts = data.groupby('method').size()
    assert counts['measured control'] == 18734
    assert counts['measured drug'] == 2865
    assert all(counts[method] == 512 for method in ('Kairos', 'ChemCPA', 'PRnet'))


def test_dense_time_ranges_have_three_actual_systems():
    data = load_table('fig4', 'i')
    groups = data.groupby(['topology', 'method', 'time_h'])
    assert len(groups) == 66
    assert groups.size().eq(3).all()
    assert groups.system_id.nunique().eq(3).all()


def test_ineligible_half_times_remain_missing():
    data = load_table('fig4', 'f')
    assert data.half_change_time_h.isna().any()
    supplied = data.half_change_time_h.dropna()
    assert supplied.between(6, 48).all()
    assert not supplied.eq(0).any()


def test_benchmark_bars_carry_their_own_intervals():
    for figure, panels in (('fig3', 'bc'), ('fig4', 'bc')):
        for panel in panels:
            scores = load_table(figure, panel, 'scores')
            macro = scores[scores.statistic.eq('macro_mean')]
            assert macro.ci_low.notna().all() and macro.ci_high.notna().all()
            assert (macro.ci_low <= macro.value).all() and (macro.value <= macro.ci_high).all()
            assert scores[scores.statistic.ne('macro_mean')][['ci_low', 'ci_high']].isna().all().all()
