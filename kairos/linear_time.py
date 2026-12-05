"""LinearTime: closed-form ridge regression of the response on perturbation features and time.

The response is the treated profile minus the matched control. LinearTime has no
state and no ODE; it is fitted once on the visible fitting pool.

Features per dataset (builders below):
  bulk (L1000):      [matched control profile, drug features, clock(t)]
  single cell/genetic perturbation (Epi88, dyngen): [m, g, m * g], with m the
                     perturbation descriptor supplied by the caller and
                     g = t in experimental hours (L1000/Epi88) or recorded simulation time (dyngen).

Ridge penalty: alpha from {1e-3, ..., 1e3} by five-fold cross-validation grouped
by parent (drug parent or knocked-out gene) on the fitting pool, minimising the
perturbation-macro response MSE. Features are standardised inside every training
fold, the intercept is unpenalised, and the selected model is refitted on the
whole pool. A control is added to the predicted response by the caller.
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import eigh
from sklearn.model_selection import GroupKFold

ALPHAS = np.logspace(-3, 3, 7)


def clock(hours):
    """Untransformed experimental time."""
    return np.asarray(hours, np.float64)


def bulk_features(control, drug, hours):
    """Bulk design: [matched control profile, drug features, clock(t)]."""
    return np.column_stack([control, drug, clock(hours)])


def interaction_features(descriptor, hours):
    """Single-cell design [m, g, m * g]; m is one descriptor per row, hours a scalar or one per row."""
    m = np.atleast_2d(np.asarray(descriptor, np.float64))
    g = np.broadcast_to(clock(hours).reshape(-1, 1), (len(m), 1))
    return np.concatenate([m, g, m * g], axis=1)


def spectral_fit(x, y):
    """One eigendecomposition for the whole ridge path (float64, size min(n, p))."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    mu, sd, ym = x.mean(0), x.std(0).clip(1e-6), y.mean(0)
    z, yc = (x - mu) / sd, y - ym
    if len(z) < z.shape[1]:
        values, v = eigh(z @ z.T, check_finite=False)
        basis, projected = z.T @ v, v.T @ yc
    else:
        values, basis = eigh(z.T @ z, check_finite=False)
        projected = basis.T @ (z.T @ yc)
    return mu, sd, ym, np.maximum(values, 0), basis, projected


def ridge_predict(model, x, alpha):
    mu, sd, ym, values, basis, projected = model
    return (((np.asarray(x, np.float64) - mu) / sd) @ basis) @ (projected / (values[:, None] + float(alpha))) + ym


def select_alpha(x, y, groups, alphas=ALPHAS, folds=5, average='pooled'):
    """Alpha with the smallest perturbation-macro CV response MSE.

    Rows of one parent never straddle training and validation. The squared error
    is averaged over genes, then over the rows of each parent, then over parents.
    `average='pooled'` averages over all validation parents of all folds (bulk
    L1000); `average='fold'` averages parents within each fold and then over folds
    (single-cell units). One candidate score is returned per alpha.
    """
    if average not in ('pooled', 'fold'):
        raise ValueError("average must be 'pooled' or 'fold'")
    x, y, groups = np.asarray(x, np.float64), np.asarray(y, np.float64), np.asarray(groups).astype(str)
    splits = min(folds, len(set(groups)))
    if splits < 2:
        return 1.0, [float('nan')] * len(alphas)
    errors = [[] for _ in alphas]
    for train, valid in GroupKFold(splits).split(x, groups=groups):
        model = spectral_fit(x[train], y[train])
        parent = groups[valid]
        order = {p: i for i, p in enumerate(sorted(set(parent)))}
        index = np.array([order[p] for p in parent])
        for j, alpha in enumerate(alphas):
            row = np.square(ridge_predict(model, x[valid], alpha) - y[valid]).mean(1)
            per_parent = (np.bincount(index, row) / np.bincount(index)).tolist()
            errors[j].extend(per_parent if average == 'pooled' else [float(np.mean(per_parent))])
    scores = [float(np.mean(e)) for e in errors]
    return float(alphas[int(np.argmin(scores))]), scores


@dataclass
class LinearTime:
    model: tuple
    alpha: float
    scores: list

    def response(self, features):
        """Predicted response (treated minus control) for rows of `features`."""
        return ridge_predict(self.model, features, self.alpha)


def fit(features, response, parents, alphas=ALPHAS, average='pooled'):
    """Select alpha by grouped CV on the visible fitting pool and refit on all of it."""
    alpha, scores = select_alpha(features, response, parents, alphas, average=average)
    return LinearTime(spectral_fit(features, response), alpha, scores)


