import gzip
import io
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from kairos.data import load_data
from preprocessing import epi88, l1000, sciplex


def geneinfo(path):
    path.write_text('gene_id\tgene_symbol\tensembl_id\tfeature_space\n'
                    '20\tB\tENSG20\tlandmark\n2\tA\tENSG2\tlandmark\n'
                    '3\tAbsent\tENSG3\tlandmark\n5\tOther\tENSG5\tinferred\n')
    return path


def gctx(path, ids, expression):
    h5py = pytest.importorskip('h5py')
    with h5py.File(path, 'w') as f:
        f['0/META/COL/id'] = np.asarray(ids[::-1], dtype='S')
        f['0/META/ROW/id'] = [b'20', b'5', b'2', b'3']
        f['0/DATA/0/matrix'] = np.float32(expression[::-1])
    return path


def test_l1000_exact_vehicle_matching(tmp_path, monkeypatch):
    def chemistry(_path, ids):
        np.testing.assert_array_equal(ids, ['compound', 'unresolved'])
        return np.array(['parent', '']), np.ones((2, 3), np.float32), np.array([True, False])

    monkeypatch.setattr(l1000, 'chemistry', chemistry)
    records, ids, xs, uc, cs = [], [], [], [], []

    def well(t, plate, det, well_id, value, *, drug=True, qc=1, dose='10', unit='uM', pert_id='compound'):
        name = f'{plate}-{det}-{well_id}'
        records.append(dict(sample_id=name, pert_id=pert_id if drug else 'vehicle',
                            cmap_name='Compound' if drug else 'DMSO', qc_pass=qc, pert_time=t,
                            pert_time_unit='h', pert_dose=dose, pert_dose_unit=unit,
                            cell_iname='A549', rna_plate=plate, rna_well=str(well_id),
                            det_plate=det, bead_batch='lot', project_code='study',
                            pert_type='trt_cp' if drug else 'ctl_vehicle'))
        (ids if drug else uc).append(name)
        (xs if drug else cs).append([value+1, 900, value, value-1])

    for t in (6, 24, 48):
        # Two plates contribute at different treated-well weights.
        for plate, center, n in [('p', 10, 2), ('q', 40, 1)]:
            for i in range(3):
                well(t, f'{plate}{t}', 'assay', i, center, drug=False)
            for i in range(3, 3+n):
                well(t, f'{plate}{t}', 'assay', i, center+t, dose='10000', unit='nM')
        well(t, f'p{t}', 'z_repeat', 3, 900)  # Repeated physical treated well.
        well(t, f'p{t}', 'assay', 8, 900, qc=0)
        well(t, f'p{t}', 'assay', 9, 900, dose='10.0000000000000001')
        well(t, f'p{t}', 'wrong_batch', 10, 900)  # Same RNA plate, no matching detection plate.
        for i in range(11, 14):
            well(t, f'p{t}', 'assay', i, 900, pert_id='unresolved')
        for i in range(3):
            well(t, f'unpaired{t}', 'assay', i, 900)
        for i in range(2):
            well(t, f'unpaired{t}', 'assay', i+3, 900, drug=False)
    inst = tmp_path/'inst.tsv'
    pd.DataFrame(records).to_csv(inst, sep='\t', index=False)
    descriptor = tmp_path/'features.csv'
    # An absent vector must not change the cohort.
    descriptor.write_text('parent_id,value\nother_parent,1\n')
    output = tmp_path/'output'
    l1000.prepare('A549', inst, geneinfo(tmp_path/'genes.tsv'), tmp_path/'compounds.tsv',
                  gctx(tmp_path/'treated.gctx', ids, xs), gctx(tmp_path/'control.gctx', uc, cs),
                  output, descriptor_file=descriptor)
    d = load_data(output/'A549.pt')
    assert d['format'] == 'preprocessed' and d['dataset'] == 'l1000'
    assert not {'visible', 'valid', 'b', 'q', 'pairs', 'interval_weight', 'features'}.intersection(d)
    assert d['genes'] == ['2', '3', '20']
    np.testing.assert_array_equal(d['matched_control_mean'], np.tile([20, 19, 21], (3, 1)))
    np.testing.assert_array_equal(d['treated_mean'][:, 0], [26, 44, 68])
    assert np.isnan(d['descriptors']).all()
    conditions = pd.read_csv(output/'A549_conditions.csv')
    assert conditions.time_h.tolist() == [6, 24, 48]
    assert conditions.n_treated.tolist() == [3, 3, 3]
    assert conditions.pert_id.tolist() == ['compound'] * 3


def test_sciplex_author_layout_and_log_before_mean(tmp_path):
    cells = tmp_path/'cells.txt.gz'
    genes = tmp_path/'genes.txt.gz'
    pdata = tmp_path/'pdata.txt.gz'
    counts = tmp_path/'counts.txt.gz'
    var = 'id gene_short_name\nENSG2.9 A\nENSG2.10 A\nENSG999 B\nENSM1 Mouse\n'
    trips = [[1,1,1], [1,1,2], [2,1,1], [3,1,6], [4,1,13], [1,2,2], [3,2,18],
             [1,3,1], [3,3,1], [1,4,3], [3,4,1], [1,5,20], [1,6,10], [1,7,10], [1,8,10]]
    with gzip.open(genes, 'wt') as f:
        f.write(var)
    with gzip.open(counts, 'wt') as f:
        np.savetxt(f, trips, fmt='%d', delimiter='\t')
    rows = []
    with gzip.open(cells, 'wt') as f:
        for i, (umi, drug, plate) in enumerate([(23,'Test drug','P'), (20,'Test drug','P'),
                (2,'Vehicle','P'), (4,'Vehicle','P'), (20,'Test drug','P'), (10,'Test drug','Q'),
                (10,'Test drug','Q'), (10,'Test drug','Q')], 1):
            cell = f'cell{i}'
            f.write(f'{cell}\tsource\n')
            rows.append(dict(cell=cell, sample='source', cell_type='K562' if i==7 else 'A549', time_point=12 if i==8 else 24,
                             dose=0 if drug=='Vehicle' else 1000 if i==6 else 10000,
                             vehicle=str(drug=='Vehicle').upper(),
                             culture_plate=plate, product_name=drug, replicate='r1', rt_well=1 if i==5 else 2,
                             top_oligo_P='a', top_oligo_W='b', hash_umis_P=5, hash_umis_W=5,
                             top_to_second_best_ratio_P=np.inf, top_to_second_best_ratio_W=5, **{'n.umi': umi}))
    # The publisher's R file has an unlabelled first field for row names.
    with gzip.open(pdata, 'wt') as f:
        f.write(pd.DataFrame(rows, index=[r['cell'] for r in rows]).to_csv(sep=' ').removeprefix(' '))
    out = tmp_path/'out'
    sciplex.prepare(counts, cells, genes, pdata, geneinfo(tmp_path/'ref.tsv'), out)
    with np.load(out/'sciplex.npz', allow_pickle=False) as data:
        np.testing.assert_array_equal(data['landmark_mapped'], [True, False, True])
        assert data['target'].shape == (1, 3)
        assert data['target'][0,0] == pytest.approx(np.log1p([4000, 1000]).mean())
        assert data['control'][0,0] == pytest.approx(np.log1p([5000, 7500]).mean())
        assert data['delta'][0,0] == pytest.approx(np.log1p([4000,1000]).mean()-np.log1p([5000,7500]).mean())
        assert np.isnan(data['target'][0,1])


def test_epi88_qc_projection_and_source_order(tmp_path):
    n = 506
    source = tmp_path/'source.zip'
    samples, barcodes, library, detected, entries = [], [], [], [], []
    for t in (6, 24, 32, 48):
        for name, num in [('--JQ1', 4), ('Bromodomain-Inhibitor--JQ1', 3), ('Control2', 3)]:
            for i in range(num):
                v = np.repeat(2, n)
                v[:3] = [i+2, t+2, t//2+i+3]
                if i == num-1 and t == 24:
                    v[-1] = 1000  # Mitochondrial fraction exceeds 20%.
                if i == 0 and t == 32:
                    v[10:] = 0  # Too few detected genes.
                if i == 1 and t == 48:
                    v[3:] = 1  # Below 1,000 UMIs despite enough genes.
                samples.append(f'{t}hr_{name}')
                barcodes.append(f'cell{len(samples)}')
                library.append(v.sum())
                detected.append(np.count_nonzero(v))
                entries.extend((len(samples), g+1, v[g]) for g in np.flatnonzero(v))
    with ZipFile(source, 'w') as z:
        def put(name, text):
            z.writestr(f'export/Non Automated/{name}.gz', gzip.compress(text.encode()))
        put('cell_metadata.csv', pd.DataFrame(dict(bc_wells=barcodes, sample=samples,
            tscp_count=library, gene_count=detected)).to_csv(index=False))
        put('all_genes.csv', pd.DataFrame(dict(gene_id=[f'gene{i}' for i in range(n)],
            gene_name=[f'G{i}' for i in range(n-1)] + ['MT-X'])).to_csv(index=False))
        text = io.StringIO()
        np.savetxt(text, entries, fmt='%d')
        put('DGE.mtx', f'%%MatrixMarket matrix coordinate integer general\n% test\n'
            f'{len(samples)} {n} {len(entries)}\n'+text.getvalue())
    out = tmp_path/'out'
    epi88.prepare(source, out)
    manifest = pd.read_csv(out/'epi88_blocks.csv')
    data = sparse.vstack([sparse.load_npz(out/'expression'/name) for name in manifest.file], format='csr')
    assert data.shape == (31, 506)
    assert manifest.n_cells.sum() == 31
    assert pd.read_csv(out/'epi88_series.csv').parent_id.tolist() == ['--JQ1', '--JQ1']
    cells = pd.read_csv(out/'epi88_cells.csv.gz')
    assert len(cells) == 31 and cells.time_h.unique().tolist() == [6, 24, 32, 48]
    assert cells.groupby(['pool','time_h']).size().loc[('--JQ1', 24)] == 3
    panel = tmp_path/'panel.txt'
    panel.write_text('gene1\ngene0\n')
    projected = tmp_path/'projected'
    epi88.prepare(source, projected, gene_panel=panel)
    result = sparse.vstack([sparse.load_npz(projected/'expression'/name) for name in manifest.file]).toarray()
    np.testing.assert_array_equal(result, data[:,[1,0]].toarray())
    np.testing.assert_allclose(result[0], np.log1p(np.array([8, 2])*10000/library[0]))


def test_epi88_chunk_boundary_and_matrix_validation():
    header = b'%%MatrixMarket matrix coordinate integer general\n4 3 5\n'
    data = b'1 1 2\n1 1 1\n1 2 3\n3 2 1\n3 3 5\n'
    blocks = list(epi88.row_blocks(io.BytesIO(header+data), (4, 3), chunksize=2))
    np.testing.assert_array_equal(np.concatenate([x.toarray() for _, x in blocks]),
                                  [[3, 3, 0], [0, 0, 0], [0, 1, 5], [0, 0, 0]])
    with pytest.raises(ValueError, match='unordered'):
        list(epi88.row_blocks(io.BytesIO(header+data+b'1 1 1\n'), (4, 3), chunksize=2))
