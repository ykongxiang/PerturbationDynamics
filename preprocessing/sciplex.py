"""Prepare sci-Plex3 landmark pseudobulks and matched vehicle responses."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

if __package__:
    from .common import landmarks
else:
    from common import landmarks

LINES = ('A549', 'MCF7')
TIME_H = 24
DOSE_NM = 10000
GROUP = ['cell_type', 'product_name', 'dose_nm', 'replicate']
CONTEXT = ['cell_type', 'time_h', 'replicate', 'culture_plate']


def cell_metadata(cell_file, pdata, lines):
    cells = pd.read_csv(cell_file, sep='\t', header=None, names=['cell', 'sample'], dtype=str)
    obs = pd.read_csv(pdata, sep=r'\s+', index_col=0)
    if (not cells.cell.is_unique or not np.array_equal(obs.index, cells.cell)
            or not np.array_equal(obs.cell, cells.cell) or not np.array_equal(obs['sample'], cells['sample'])):
        raise ValueError('pData and cell annotations must identify the same cells in matrix order')
    keep = obs.cell_type.isin(lines) & obs.time_point.eq(TIME_H) & obs.rt_well.ne(1)
    for side in ('P', 'W'):
        keep &= (obs[f'top_oligo_{side}'].notna() & obs[f'hash_umis_{side}'].ge(5)
                 & obs[f'top_to_second_best_ratio_{side}'].ge(5))
    obs = obs.loc[keep].copy().rename(columns={'time_point': 'time_h', 'dose': 'dose_nm'})
    if obs.empty or obs[CONTEXT + ['product_name', 'dose_nm', 'vehicle']].isna().any(axis=None):
        raise ValueError('Missing cell annotations after hash QC')
    text_vehicle = obs.product_name.str.strip().str.casefold().isin({'vehicle', 'dmso'})
    if not np.array_equal(text_vehicle, obs.vehicle):
        raise ValueError('Vehicle flag disagrees with treatment labels')
    selected = obs.vehicle | obs.dose_nm.eq(DOSE_NM)
    keep.loc[obs.index] = selected
    return obs.loc[selected].reset_index(drop=True), keep.to_numpy()


def map_genes(gene_file, reference):
    var = pd.read_csv(gene_file, sep=r'\s+', keep_default_na=False)
    lm = landmarks(reference)
    human = var.id.str.startswith('ENSG').to_numpy()
    ensembl = var.id.str.replace(r'\.\d+$', '', regex=True)
    mapping = np.full(len(var), -1, dtype=np.int32)
    mapped = []
    for j, row in enumerate(lm.itertuples()):
        hits = human & ensembl.eq(row.ensembl_id.split('.')[0]).to_numpy()
        method = 'ensembl_id'
        if not hits.any():
            hits = human & var.gene_short_name.eq(row.gene_symbol).to_numpy()
            method = 'gene_symbol' if hits.any() else 'unmapped'
        if (mapping[hits] >= 0).any():
            raise ValueError('A source gene maps to more than one landmark')
        mapping[hits] = j
        mapped.append((method, ';'.join(var.id[hits])))
    lm[['mapping_method', 'source_gene_ids']] = mapped
    return lm, human, mapping


def cell_expression(path, obs, keep, human, mapping, n_genes, chunksize=2_000_000):
    """Stream source triplets; assemble only the mapped panel, not full expression."""
    lookup = np.full(len(keep), -1, dtype=np.int32)
    lookup[keep] = np.arange(len(obs))
    all_umi = np.zeros(len(obs), dtype=np.int64)
    human_umi = np.zeros_like(all_umi)
    rr, cc, vv = [], [], []
    for part in pd.read_csv(path, sep='\t', header=None, dtype=np.int32, chunksize=chunksize):
        gene, cell, count = part.to_numpy().T
        if (gene.min() < 1 or gene.max() > len(mapping) or cell.min() < 1
                or cell.max() > len(keep) or count.min() <= 0):
            raise ValueError('Invalid sci-Plex triplet coordinates or counts')
        row = lookup[cell-1]
        take = row >= 0
        row, gene, count = row[take], gene[take]-1, count[take]
        np.add.at(all_umi, row, count)
        h = human[gene]
        np.add.at(human_umi, row[h], count[h])
        col = mapping[gene]
        use = col >= 0
        if use.any():
            rr.append(row[use]); cc.append(col[use]); vv.append(count[use])
    if (human_umi <= 0).any() or not np.array_equal(all_umi, obs['n.umi']):
        raise ValueError('Triplets do not reproduce pData library sizes')
    if not rr:
        raise ValueError('No landmark counts found')
    x = sparse.csr_matrix((np.concatenate(vv).astype(np.float64), (np.concatenate(rr), np.concatenate(cc))),
                          shape=(len(obs), n_genes))
    x.data *= np.repeat(10000/human_umi, np.diff(x.indptr))
    np.log1p(x.data, out=x.data)
    return x


def pseudobulk(obs, expression, keys):
    table = obs.groupby(keys, sort=True).size().rename('n_cells').reset_index()
    codes = pd.MultiIndex.from_frame(table[keys]).get_indexer(pd.MultiIndex.from_frame(obs[keys]))
    weights = sparse.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))),
                                shape=(len(table), len(codes)))
    return table, (weights @ expression).toarray() / table.n_cells.to_numpy()[:, None]


def prepare(counts, cell_file, gene_file, pdata, reference, output, *, lines=LINES):
    obs, keep = cell_metadata(cell_file, pdata, lines)
    lm, human, mapping = map_genes(gene_file, reference)
    expr = cell_expression(counts, obs, keep, human, mapping, len(lm))
    vehicle = obs.vehicle.to_numpy()
    controls, means = pseudobulk(obs.loc[vehicle], expr[vehicle], CONTEXT)
    drugs = obs.loc[~vehicle]
    if drugs.empty or drugs.groupby(GROUP).culture_plate.nunique().ne(1).any():
        raise ValueError('Each treated group must belong to one culture plate')
    groups, treated = pseudobulk(drugs, expr[~vehicle], GROUP + ['time_h', 'culture_plate'])
    ids = pd.MultiIndex.from_frame(controls[CONTEXT]).get_indexer(pd.MultiIndex.from_frame(groups[CONTEXT]))
    if (ids < 0).any():
        raise ValueError('A treated group has no vehicle in its exact technical context')
    groups['matched_control_row'] = ids
    control = means[ids].copy()
    groups['n_vehicle_cells'] = controls.n_cells.to_numpy()[ids]
    controls['control_row'] = np.arange(len(controls))
    covered = lm.mapping_method.ne('unmapped').to_numpy()
    for arr in (treated, control, means):
        arr[:, ~covered] = np.nan
    groups['pert_id'] = groups.product_name
    output.mkdir(parents=True, exist_ok=True)
    groups.to_csv(output / 'sciplex_groups.csv', index=False)
    controls.to_csv(output / 'sciplex_controls.csv', index=False)
    lm.to_csv(output / 'sciplex_genes.csv', index=False)
    np.savez_compressed(output / 'sciplex.npz', gene_id=lm.gene_id.to_numpy(dtype=str),
                        landmark_mapped=covered, target=treated.astype(np.float32),
                        control=control.astype(np.float32), delta=(treated-control).astype(np.float32),
                        control_mean=means.astype(np.float32))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('counts', 'cell-annotations', 'gene-annotations', 'pdata', 'geneinfo', 'output'):
        p.add_argument('--' + name, required=True, type=Path)
    p.add_argument('--cell-line', choices=LINES, action='append', help='Restrict to one or more cell lines')
    a = p.parse_args()
    prepare(a.counts, a.cell_annotations, a.gene_annotations, a.pdata, a.geneinfo, a.output,
            lines=a.cell_line or LINES)


if __name__ == '__main__':
    main()
