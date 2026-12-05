"""Midpoint interaction flow and fixed-state edge deletion (Supplementary Note 6.2)."""
import numpy as np
import torch
from .dynamics import CHANNELS

LOCAL = 1 + 2 * CHANNELS


def features(model, state, perturbation=None):
    """Source channels per gene: expression, encoding, identity, perturbation."""
    return model.node_features(state, perturbation)


def _messages(model, treated, control, perturbation):
    matrix = model.interaction()
    ft, fc = features(model, treated, perturbation), features(model, control)
    local = torch.cat((torch.zeros_like(ft[..., :LOCAL]), perturbation), -1)
    return ft, fc, matrix @ ft + local, matrix @ fc, local


def decomposition(model, treated, control, perturbation):
    """Return per-edge drug flow, direct and self terms, and the exact residual."""
    off = model.W * model.offdiag
    ft, fc, mt, mc, local = _messages(model, treated, control, perturbation)
    with torch.enable_grad():
        midpoint = ((mt + mc) / 2).detach().requires_grad_(True)
        slope = torch.autograd.grad(model.decode(midpoint).sum(), midpoint)[0].detach()
    difference = ft - fc
    edges = off * (slope[:, :1 + CHANNELS] @ difference[:, :1 + CHANNELS].T + slope[:, LOCAL:] @ difference[:, LOCAL:].T)
    direct = (slope * local).sum(-1)
    self_term = (slope * model.a[:, None] * difference).sum(-1)
    exact = model.decode(mt) - model.decode(mc)
    return {'edges': edges, 'direct': direct, 'self': self_term,
            'residual': exact - edges.sum(-1) - direct - self_term, 'velocity': exact}


def control_flow(model, control):
    reference = torch.zeros_like(control)
    perturbation = control.new_zeros((*control.shape, CHANNELS))
    return decomposition(model, control, reference, perturbation)


def top_edges(values, k):
    scores = abs(np.asarray(values)).copy()
    np.fill_diagonal(scores, -np.inf)
    flat = np.argsort(-scores.ravel(), kind='stable')[:k]
    if not np.isfinite(scores.ravel()[flat]).all():
        raise ValueError('Too few non-self edges')
    return np.column_stack(np.unravel_index(flat, scores.shape))


def edge_deletion(model, treated, control, perturbation, edges, programmes):
    """Return programme-velocity change; states are not re-integrated."""
    ft, fc, mt, mc, _ = _messages(model, treated, control, perturbation)
    rr, cc = np.asarray(edges, int).T
    if np.any(rr == cc):
        raise ValueError('Self edges cannot be deleted')
    tm, cm = mt.clone(), mc.clone()
    weights = model.W[rr, cc]
    tm.index_add_(0, torch.as_tensor(rr, device=tm.device), -weights[:, None] * ft[cc])
    cm.index_add_(0, torch.as_tensor(rr, device=cm.device), -weights[:, None] * fc[cc])
    baseline = programmes @ (model.decode(mt) - model.decode(mc))
    changed = programmes @ (model.decode(tm) - model.decode(cm))
    return (changed - baseline).abs().sum() / baseline.abs().sum()
