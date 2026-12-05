"""One portable expression/route archive for static network training."""
import numpy as np
from .grn import TFPpiRoute

def load_grn(path, dataset):
    with np.load(path, allow_pickle=False) as z:
        genes = tuple(str(g) for g in z['genes'])
        train, validation = z['train'].copy(), z['validation'].copy()
        if dataset == 'beeline':
            tfs = tuple(str(g) for g in z['tf_genes'])
            route = TFPpiRoute(genes, tfs, z['source_indices'].copy(), z['tf_indices'].copy(),
                               z['values'].copy(), float(z['ppi_scale']))
            prior = z['prior_values'].copy()
        else:
            index = np.arange(len(genes), dtype=np.int64)
            route = TFPpiRoute(genes, genes, index, index, np.ones(len(genes), np.float32), 0.)
            prior = None
    if len(set(genes)) != len(genes):
        raise ValueError('Duplicate genes')
    for values in (train, validation):
        if (values.ndim != 2 or not len(values) or values.shape[1] != len(genes)
                or not np.isfinite(values).all() or (values < 0).any()):
            raise ValueError('Expected nonnegative finite cells-by-genes expression')
    return train, validation, route, prior
