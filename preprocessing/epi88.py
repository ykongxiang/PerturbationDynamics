"""Export QC-passing Non Automated Epi88 cells as normalized sparse blocks."""
import argparse
import gzip
from contextlib import contextmanager
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy import sparse

if __package__:
    from .common import descriptor_table
else:
    from common import descriptor_table

TIMES = (6, 24, 32, 48)
ALIASES = {'Bromodomain-Inhibitor--JQ1': '--JQ1', 'Tubastatin-A-HCl': 'Tubastatin-A',
           'Valproic-acid-sodium-salt-Sodium-valproate': 'Valproic-acid'}


class Export:
    def __init__(self, source):
        self.source = source

    @contextmanager
    def open(self, name):
        """Open one gzipped member without extracting the rest of the archive."""
        if self.source.is_dir():
            if self.source.name != 'Non Automated':
                raise ValueError('Use the extracted Non Automated directory or the source ZIP')
            with gzip.open(self.source / name, 'rb') as f:
                yield f
        else:
            with ZipFile(self.source) as z:
                members = [n for n in z.namelist() if n.endswith(f'/Non Automated/{name}')
                           or n == f'Non Automated/{name}']
                if len(members) != 1:
                    raise ValueError(f'Expected one Non Automated member for {name}')
                with gzip.open(z.open(members[0]), 'rb') as f:
                    yield f


def row_blocks(f, shape, chunksize=2_000_000):
    """Stream complete cell rows of the publisher's cell-ordered Matrix Market file."""
    header = f.readline().lower().split()
    if header != b'%%matrixmarket matrix coordinate integer general'.split():
        raise ValueError('Expected general integer coordinate Matrix Market counts')
    dim = f.readline()
    while dim.startswith(b'%'):
        dim = f.readline()
    nr, nc, nnz = map(int, dim.split())
    if (nr, nc) != shape:
        raise ValueError('Matrix dimensions do not match the cell and gene tables')
    carry = np.empty((0, 3), np.int32)
    seen, start = 0, 0
    reader = pd.read_csv(f, sep=r'\s+', header=None, dtype=np.int32, chunksize=chunksize)
    for frame in reader:
        part = frame.to_numpy()
        if part.shape[1] != 3:
            raise ValueError('Expected cell, gene, count triplets')
        seen += len(part)
        part = np.concatenate([carry, part])
        rows, cols, counts = part.T
        if (np.any(np.diff(rows) < 0) or rows[0] < start+1 or rows[-1] > nr
                or cols.min() < 1 or cols.max() > nc or counts.min() <= 0):
            raise ValueError('Invalid or unordered Matrix Market coordinates')
        end = int(rows[-1]) - 1
        cut = np.searchsorted(rows, end+1)
        if end > start:
            yield start, sparse.csr_matrix((counts[:cut], (rows[:cut]-1-start, cols[:cut]-1)),
                                           shape=(end-start, nc))
        carry, start = part[cut:].copy(), end
    if seen != nnz or not len(carry):
        raise ValueError('Matrix Market entry count mismatch')
    rows, cols, counts = carry.T
    yield start, sparse.csr_matrix((counts, (rows-1-start, cols-1)), shape=(nr-start, nc))


def qc_mask(obs, mito_count):
    """Apply the cell-level cutoffs using full-library totals."""
    return ((obs.tscp_count >= 1000) & (obs.gene_count >= 500)
            & (5 * mito_count <= obs.tscp_count)).to_numpy()


def qc_and_log(x, obs, mitochondrial, columns):
    library = np.asarray(x.sum(1)).ravel()
    detected = np.diff(x.indptr)
    if not (np.array_equal(library, obs.tscp_count) and np.array_equal(detected, obs.gene_count)):
        raise ValueError('Count matrix does not reproduce the publisher cell totals')
    mito_count = np.asarray(x[:, mitochondrial].sum(1)).ravel()
    keep = qc_mask(obs, mito_count)
    log = x[keep]
    if columns is not None:
        log = log[:, columns]
    log = log.astype(np.float32)
    log.data *= np.repeat(np.float32(10000) / library[keep].astype(np.float32), np.diff(log.indptr))
    np.log1p(log.data, out=log.data)
    return keep, log


def prepare(source, output, *, gene_panel=None, descriptor_file=None):
    export = Export(source)
    with export.open('cell_metadata.csv.gz') as f:
        obs = pd.read_csv(f, usecols=['bc_wells', 'sample', 'tscp_count', 'gene_count'])
    with export.open('all_genes.csv.gz') as f:
        var = pd.read_csv(f, dtype={'gene_id': str}, keep_default_na=False)
    if not obs.bc_wells.is_unique or not var.gene_id.is_unique:
        raise ValueError('Expected unique barcode and gene axes')
    fields = obs['sample'].str.extract(r'^(\d+)hr_(.+)$')
    if fields.isna().any(axis=None):
        raise ValueError('Invalid Non Automated sample label')
    obs['time_h'], obs['pert_id'] = fields[0].astype(int), fields[1]
    if not obs.time_h.isin(TIMES).all():
        raise ValueError('Unexpected time in the Epi88 export')
    obs['is_control'] = obs.pert_id.str.fullmatch(r'Control\d+')
    obs['pool'] = obs.pert_id.where(~obs.is_control, 'CONTROL')
    mito = var.gene_name.str.startswith('MT-').to_numpy()
    if not mito.any():
        raise ValueError('No mitochondrial genes annotated')
    columns = None
    if gene_panel is not None:
        genes = gene_panel.read_text().splitlines()
        columns = pd.Index(var.gene_id).get_indexer(genes)
        if not genes or len(set(genes)) != len(genes) or (columns < 0).any():
            raise ValueError('Expected unique, known IDs in --gene-panel')
    # A fresh directory prevents stale blocks from an earlier invocation being read.
    output.mkdir(parents=True, exist_ok=True)
    blocks = output / 'expression'
    blocks.mkdir()
    keep = np.zeros(len(obs), bool)
    manifest = []
    offset = 0
    with export.open('DGE.mtx.gz') as f:
        for start, x in row_blocks(f, (len(obs), len(var))):
            stop = start + x.shape[0]
            keep[start:stop], log = qc_and_log(x, obs.iloc[start:stop], mito, columns)
            if log.shape[0]:
                name = f'block-{len(manifest):04d}.npz'
                sparse.save_npz(blocks / name, log, compressed=False)
                manifest.append((name, offset, log.shape[0]))
                offset += log.shape[0]
    qc = obs.loc[keep].reset_index(drop=True)
    ids = sorted(qc.loc[~qc.is_control, 'pert_id'].unique())
    if not ids or set(qc.loc[qc.is_control, 'time_h']) != set(qc.time_h):
        raise ValueError('Each time must have QC-passing controls and the cohort must contain treatments')
    parents = np.asarray([ALIASES.get(name, name) for name in ids])
    if descriptor_file is None:
        _, codes = np.unique(parents, return_inverse=True)
        raw = np.eye(codes.max()+1, dtype=np.float32)[codes]
    else:
        raw = descriptor_table(descriptor_file).reindex(parents).to_numpy()
    pd.DataFrame({'pert_id': ids, 'parent_id': parents}).to_csv(output / 'epi88_series.csv', index=False)
    np.save(output / 'epi88_descriptors.npy', raw, allow_pickle=False)
    (var if columns is None else var.iloc[columns]).to_csv(output / 'epi88_genes.csv', index=False)
    qc.drop(columns='pert_id').to_csv(output / 'epi88_cells.csv.gz', index=False,
                                     compression={'method': 'gzip', 'mtime': 0})
    pd.DataFrame(manifest, columns=['file', 'start_row', 'n_cells']).to_csv(output / 'epi88_blocks.csv', index=False)
    print(f'Epi88: {len(qc)} retained cells, {len(obs)-len(qc)} excluded by QC; '
          f'{len(ids)} drug entries, {len(set(parents))} parents')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', required=True, type=Path, help='Source ZIP or extracted Non Automated directory')
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--gene-panel', type=Path, help='Project onto these externally chosen gene IDs (one per line)')
    p.add_argument('--descriptors', type=Path, help='Optional CSV: parent_id and numeric descriptor columns')
    a = p.parse_args()
    prepare(a.source, a.output, gene_panel=a.gene_panel, descriptor_file=a.descriptors)


if __name__ == '__main__':
    main()
