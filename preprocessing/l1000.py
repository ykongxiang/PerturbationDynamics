"""Turn LINCS2020 Level 3 well profiles into matched condition means."""
import argparse
import hashlib
import json
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .common import descriptor_table, landmarks, save
else:
    from common import descriptor_table, landmarks, save

LINES = ('A549', 'MCF7')
TIMES = (6, 24, 48)
CONTEXT = ['cell_iname', 'time_h', 'rna_plate', 'det_plate', 'bead_batch', 'project_code']
SERIES = ['cell_iname', 'project_code', 'pert_id']
CONDITION = SERIES + ['time_h']
WELL = ['rna_plate', 'rna_well']
COLUMNS = ['cell_iname', 'rna_plate', 'rna_well', 'det_plate', 'bead_batch', 'project_code',
           'sample_id', 'pert_id', 'cmap_name', 'pert_type', 'qc_pass', 'pert_time',
           'pert_time_unit', 'pert_dose', 'pert_dose_unit']


@lru_cache(maxsize=4096)
def is_10_um(value, unit):
    # Compare the reported decimal concentration, without a tolerance.
    equivalents = {'m': '.00001', 'mm': '.01', 'um': '10', 'µm': '10', 'μm': '10',
                   'nm': '10000', 'pm': '10000000'}
    try:
        return Decimal(value) == Decimal(equivalents[unit.lower()])
    except (InvalidOperation, KeyError):
        return False


def metadata(path, line):
    selected = []
    for f in pd.read_csv(path, sep='\t', usecols=COLUMNS, dtype=str, keep_default_na=False,
                         chunksize=150_000):
        for col in COLUMNS:
            f[col] = f[col].str.strip()
        f = f.loc[f.cell_iname.eq(line) & f.qc_pass.eq('1')].copy()
        units = {'h': 1, 'hr': 1, 'hrs': 1, 'hour': 1, 'hours': 1, 'd': 24, 'day': 24, 'min': 1/60}
        f['time_h'] = pd.to_numeric(f.pert_time, errors='coerce') * f.pert_time_unit.str.lower().map(units)
        is_control = f.pert_type.eq('ctl_vehicle') & f.cmap_name.eq('DMSO')
        dose = np.fromiter((is_10_um(v, u) for v, u in zip(f.pert_dose, f.pert_dose_unit)), bool, len(f))
        is_treated = f.pert_type.eq('trt_cp') & dose
        ids = ['sample_id', 'rna_well', 'rna_plate', 'det_plate', 'bead_batch', 'project_code', 'pert_id']
        keep = f.time_h.isin(TIMES) & (is_control | is_treated)
        for col in ids:
            keep &= ~f[col].str.lower().isin({'', '-666', 'nan', 'none', 'na', 'null', 'n/a', 'unknown'})
        selected.append(f.loc[keep, CONTEXT + ['rna_well', 'sample_id', 'pert_type', 'pert_id']])
    f = pd.concat(selected, ignore_index=True).drop_duplicates()
    if not f.sample_id.is_unique:
        raise ValueError('Conflicting sample metadata')
    biology = ['cell_iname', 'time_h', 'project_code', 'pert_type', 'pert_id']
    if f.groupby(WELL)[biology].nunique().gt(1).any(axis=None):
        raise ValueError('Conflicting physical-well annotations')
    return f.sort_values('sample_id')


def match(f):
    controls = f.loc[f.pert_type.eq('ctl_vehicle')].drop_duplicates(CONTEXT + ['rna_well'])
    pools = controls.groupby(CONTEXT, sort=True).size().rename('n_controls').reset_index()
    pools = pools.loc[pools.n_controls.ge(3)].reset_index(drop=True)
    pools['pool_row'] = np.arange(len(pools))
    treated = (f.loc[f.pert_type.eq('trt_cp')].merge(pools, on=CONTEXT, validate='many_to_one')
               .sort_values('sample_id').drop_duplicates(WELL))
    cond = treated.groupby(CONDITION, sort=True).size().rename('n_treated').reset_index()
    cond = cond.loc[cond.n_treated.ge(3)].reset_index(drop=True)
    if cond.empty:
        raise ValueError('No condition has three passing, matched treated wells')
    return treated, controls, cond, pools


def index_rows(treated, controls, cond, pools):
    cond = cond.reset_index(drop=True).copy()
    cond['condition_row'] = np.arange(len(cond))
    treated = treated.merge(cond, on=CONDITION, validate='many_to_one')
    pools = pools.loc[pools.pool_row.isin(treated.pool_row)].copy()
    renumber = {old: new for new, old in enumerate(pools.pool_row)}
    treated['pool_row'] = treated.pool_row.map(renumber)
    pools['pool_row'] = pools.pool_row.map(renumber)
    controls = controls.merge(pools, on=CONTEXT, validate='many_to_one')
    return treated, controls, cond, pools


def means_from_gctx(path, genes, samples, codes, size, block_rows=256):
    """Aggregate requested rows in physical order; never materialize a GCTX."""
    import h5py

    with h5py.File(path, 'r') as f:
        rows = pd.Index(f['0/META/COL/id'].asstr()[:])
        cols = pd.Index(f['0/META/ROW/id'].asstr()[:])
        mat = f['0/DATA/0/matrix']
        if not rows.is_unique or not cols.is_unique or mat.shape != (len(rows), len(cols)):
            raise ValueError('Invalid GCTX axes: expected sample by gene')
        ri, ci = rows.get_indexer(samples), cols.get_indexer(genes)
        if (ri < 0).any() or (ci < 0).any():
            raise ValueError('Selected wells or landmark genes are missing from GCTX')
        order = np.argsort(ri)
        ri, codes = ri[order], np.asarray(codes)[order]
        total = np.zeros((size, len(genes)), np.float64)
        block = ri // block_rows
        edges = np.r_[0, np.flatnonzero(np.diff(block))+1, len(ri)]
        for a, b in zip(edges[:-1], edges[1:]):
            lo = int(ri[a])
            x = mat[lo:int(ri[b-1])+1][ri[a:b]-lo][:, ci]
            if not np.isfinite(x).all():
                raise ValueError('Nonfinite Level 3 expression')
            np.add.at(total, codes[a:b], x)
    return total / np.bincount(codes, minlength=size)[:, None]


def chemistry(path, ids):
    from rdkit import Chem, rdBase
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.MolStandardize import rdMolStandardize as std

    compounds = pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False)
    source_fields = [name for name in compounds if name.endswith('_smiles')]
    if len(source_fields) != 1:
        raise ValueError('Expected one publisher SMILES column')
    source_smiles, = source_fields
    table = (compounds.loc[compounds.pert_id.isin(ids), ['pert_id', source_smiles]]
             .drop_duplicates().set_index('pert_id', verify_integrity=True))
    parents, bits, status = [], [], []
    uncharge = std.Uncharger()
    morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    with rdBase.BlockLogs():
        for name, smiles in zip(ids, table[source_smiles].reindex(ids).fillna('')):
            mol = Chem.MolFromSmiles(smiles) if smiles not in ('', '-666') else None
            try:
                if mol is None or not mol.GetNumAtoms() or any(not a.GetAtomicNum() for a in mol.GetAtoms()):
                    raise ValueError('Missing or invalid structure')
                parent = uncharge.uncharge(std.FragmentParent(mol))
                Chem.RemoveStereochemistry(parent)
                parent = std.TautomerParent(parent, skipStandardize=True)
                smi = Chem.MolToSmiles(parent, isomericSmiles=False)
                if not smi:
                    raise ValueError('No parent structure')
                key = hashlib.sha256(json.dumps([smi], separators=(',', ':'),
                                                ensure_ascii=False).encode()).hexdigest()[:24]
                fp = morgan.GetFingerprintAsNumPy(mol)
            except (ValueError, RuntimeError):
                parents.append(f'unresolved:{name}')
                bits.append(np.zeros(2048, dtype=np.uint8))
                status.append(False)
            else:
                parents.append(key)
                bits.append(fp)
                status.append(True)
    return np.asarray(parents), np.asarray(bits, dtype=np.float32), np.asarray(status)


def select_conditions(line, instinfo, compoundinfo):
    treated, vehicle, cond, pools = match(metadata(instinfo, line))
    ids = np.sort(cond.pert_id.unique())
    parents, bits, resolved = chemistry(compoundinfo, ids)
    drugs = pd.DataFrame({'pert_id': ids[resolved], 'parent_id': parents[resolved]})
    selected = cond.loc[cond.pert_id.isin(drugs.pert_id)]
    print(f'{line}: {len(selected)} conditions, {drugs.parent_id.nunique()} parents; '
          f'{len(cond)-len(selected)} conditions without a valid parent structure', flush=True)
    if selected.empty:
        raise ValueError('No conditions with a valid parent structure')
    return (*index_rows(treated, vehicle, selected, pools), drugs, bits[resolved])


def prepare(line, instinfo, geneinfo, compoundinfo, treatment, control, output, *,
            descriptor_file=None):
    genes = landmarks(geneinfo).gene_id.tolist()
    treated, vehicle, cond, pools, identity, raw = select_conditions(line, instinfo, compoundinfo)
    if descriptor_file is not None:
        table = descriptor_table(descriptor_file)
        raw = table.reindex(identity.parent_id).to_numpy()
    ctl_mean = means_from_gctx(control, genes, vehicle.sample_id, vehicle.pool_row, len(pools))
    trt_mean = means_from_gctx(treatment, genes, treated.sample_id, treated.condition_row, len(cond))
    ctl_matched = np.zeros_like(trt_mean)
    np.add.at(ctl_matched, treated.condition_row.to_numpy(), ctl_mean[treated.pool_row])
    ctl_matched /= cond.n_treated.to_numpy()[:, None]
    series = cond[SERIES].drop_duplicates().merge(identity, on='pert_id', validate='many_to_one')
    series['series_id'] = [json.dumps(key, separators=(',', ':')) for key in
                           series[SERIES].itertuples(index=False, name=None)]
    series['series_row'] = np.arange(len(series))
    cond = cond.merge(series[SERIES + ['series_row']], on=SERIES, validate='many_to_one')
    cond['dose_um'] = 10.
    descriptor_rows = pd.Index(identity.pert_id).get_indexer(series.pert_id)
    data = dict(dataset='l1000', format='preprocessed', genes=genes,
                treated_mean=trt_mean.astype(np.float32), matched_control_mean=ctl_matched.astype(np.float32),
                control_pool_means=ctl_mean.astype(np.float32), descriptors=raw[descriptor_rows],
                descriptor_kind='supplied' if descriptor_file is not None else 'morgan2048')
    output.mkdir(parents=True, exist_ok=True)
    save(output / f'{line}.pt', data)
    series.to_csv(output / f'{line}_series.csv', index=False)
    cond.to_csv(output / f'{line}_conditions.csv', index=False)
    pools.to_csv(output / f'{line}_control_pools.csv', index=False)
    # Also record the control context assigned to each passing treated well.
    treated[['sample_id', 'condition_row', 'pool_row']].to_csv(output / f'{line}_treated_wells.csv', index=False)
    vehicle[['sample_id', 'pool_row']].to_csv(output / f'{line}_control_wells.csv', index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('instinfo', 'geneinfo', 'compoundinfo', 'treatment', 'control', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--cell-line', choices=LINES, help='Process one line instead of both')
    p.add_argument('--descriptors', type=Path, help='Optional CSV: parent_id and numeric descriptor columns')
    a = p.parse_args()
    for line in (a.cell_line,) if a.cell_line else LINES:
        prepare(line, a.instinfo, a.geneinfo, a.compoundinfo, a.treatment, a.control, a.output,
                descriptor_file=a.descriptors)


if __name__ == '__main__':
    main()
