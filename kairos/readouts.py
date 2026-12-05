"""Kairos readouts: direct prediction, control-anchored prediction and the global TM reference.

Inputs are prepared anchors built from visible observations only; no held-out treated
expression is read. A measured control at the query time is used only by `control_anchored`.
"""
import numpy as np
import torch
from .dynamics import chemical_input, target_input
from .dynamics_training import numerical


def force(model, dataset, features, mask):
    if dataset in ('l1000', 'epi88'):
        return chemical_input(model, features)
    if dataset == 'dyngen':
        return target_input(model, features, mask)
    raise ValueError('Unknown dataset')


def propagate(model, dataset, anchor, baseline, origin):
    """Direct prediction and the model control, both propagated from the same anchor."""
    start, stop = float(anchor['s']), float(anchor['t'])
    if origin <= 0 or start > stop or start < 0:
        raise ValueError('Forward physical interval and positive clock origin required')
    dt = float(np.log1p(stop / origin) - np.log1p(start / origin))
    put = lambda x: torch.as_tensor(x, dtype=model.a.dtype, device=model.a.device)
    b = put(baseline)
    x, c = put(anchor['x']) - b, put(anchor['control']) - b
    p = force(model, dataset, put(anchor['feature'])[None], put(anchor['mask'])[None])
    model.eval()
    with torch.no_grad():
        for attempt in range(4):
            try:
                numerical(model, x, dt, p)
                numerical(model, c, dt, None)
                break
            except FloatingPointError:
                if attempt == 3:
                    raise
                model.substeps *= 2
        direct = model(x, dt, p) + b
        control = (model(c, dt, None) + b).mean(-2)
    return direct.cpu().numpy(), control.cpu().numpy()


def control_anchored(direct, model_control, measured_control):
    """Measured matched-time control plus the predicted response (direct minus model control)."""
    return np.asarray(direct) - np.asarray(model_control) + np.asarray(measured_control)


def train_mean_l1000(values):
    """Global TM reference: one mean vector over all visible treated training samples."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 2 or len(arr) == 0 or not np.isfinite(arr).all():
        raise ValueError('Expected finite 2D visible training treated expression matrix')
    return arr.mean(axis=0)


def train_mean_singlecell(populations):
    """Global single-cell TM reference: equal-population mean over all visible treated training populations."""
    if not populations:
        raise ValueError('Expected non-empty visible training populations')
    return np.stack([np.asarray(x, dtype=np.float64).mean(axis=0) for x in populations]).mean(axis=0)
