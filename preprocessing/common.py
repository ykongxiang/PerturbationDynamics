"""Shared landmark and dynamics array conventions."""
from pathlib import Path

import numpy as np
import pandas as pd


def landmarks(path):
    genes = pd.read_csv(path, sep='\t', dtype={'gene_id': str}, keep_default_na=False)
    genes = genes.loc[genes.feature_space.eq('landmark')].copy()
    genes = genes.iloc[np.argsort(genes.gene_id.astype(np.int64), kind='stable')]
    if genes.empty or not genes.gene_id.is_unique:
        raise ValueError('Expected unique landmark gene IDs')
    return genes.reset_index(drop=True)


def descriptor_table(path):
    """Read parent-keyed vectors; missing/nonfinite vectors are unavailable."""
    table = pd.read_csv(path, dtype={'parent_id': str}).set_index('parent_id', verify_integrity=True)
    if table.index.hasnans or not table.shape[1]:
        raise ValueError('Expected parent_id and at least one numeric descriptor column')
    table = table.astype(np.float32)
    return table.loc[np.isfinite(table.to_numpy()).all(axis=1)]


def save(path, data):
    import torch

    def tensorize(value):
        if isinstance(value, np.ndarray):
            if value.dtype.kind in 'US':
                return tuple(value.tolist())
            return torch.from_numpy(value)
        if isinstance(value, dict):
            return {k: tensorize(v) for k, v in value.items()}
        if isinstance(value, list):
            return [tensorize(v) for v in value]
        return value

    path = Path(path)
    temporary = path.with_suffix('.pt.tmp')
    try:
        torch.save(tensorize(data), temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
