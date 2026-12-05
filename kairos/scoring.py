"""Reported response, population and network metrics (SI Note 9)."""
import numpy as np
from scipy.stats import rankdata, ttest_ind
from sklearn.metrics import average_precision_score, roc_auc_score


def pcc(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a - a.mean(-1, keepdims=True), b - b.mean(-1, keepdims=True)
    den = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    return np.divide((a * b).sum(-1), den, out=np.full_like(den, np.nan), where=den > 1e-12)


def deg_indices(treated, control):
    """Two-sided Welch test across supplied genes; BH q < 0.05, no fallback."""
    p = ttest_ind(treated, control, axis=0, equal_var=False).pvalue
    p = np.where(np.isfinite(p), p, 1.)
    order = np.argsort(p, kind='stable')
    q = np.empty_like(p)
    q[order] = np.minimum(1, np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1])
    ix = np.flatnonzero(q < .05)
    return ix


def profile_scores(prediction, target, control, deg=None):
    p, y, c = (np.asarray(x, float) for x in (prediction, target, control))
    if p.ndim != 1 or p.shape != y.shape or p.shape != c.shape or not np.isfinite([p, y, c]).all():
        raise ValueError('Finite aligned gene vectors required')
    a, b = p - c, y - c
    out = {'delta_pearson': float(pcc(a, b)), 'delta_mse': float(np.mean((p - y) ** 2)),
           'delta_spearman': float(pcc(rankdata(a), rankdata(b)))}
    for sign, label in ((1, 'up'), (-1, 'down')):
        pi, yi = np.flatnonzero(sign * a > 0), np.flatnonzero(sign * b > 0)
        pi = pi[np.argsort(-sign * a[pi], kind='stable')[:100]]
        yi = yi[np.argsort(-sign * b[yi], kind='stable')[:100]]
        out['response_precision_at_100_' + label] = len(np.intersect1d(pi, yi)) / len(pi) if len(pi) else np.nan
    if deg is not None:
        ix = np.asarray(deg, int)
        out['significant_deg_delta_pearson'] = float(pcc(a[ix], b[ix])) if len(ix) >= 2 else np.nan
        out['significant_deg_mse'] = float(np.mean((a[ix] - b[ix]) ** 2)) if len(ix) else np.nan
        out['significant_deg_direction'] = float(np.mean(np.sign(a[ix]) == np.sign(b[ix]))) if len(ix) else np.nan
    return out


def next_step_direction(predicted_response, measured_response, previous_response):
    a, b = np.asarray(predicted_response) - previous_response, np.asarray(measured_response) - previous_response
    ix = np.argsort(-abs(b), kind='stable')[:50]
    return float(np.mean(np.sign(a[ix]) == np.sign(b[ix])))


def population_scores(prediction, target):
    """Energy-U and sum of three unbiased RBF MMD squared terms in supplied PCA50 coordinates."""
    x, y = np.asarray(prediction, float), np.asarray(target, float)
    n, m = len(x), len(y)
    if min(n, m) < 2:
        return {'energy_u': np.nan, 'mmd2_u_multiscale': np.nan}
    def squared(a, b):
        return np.maximum(np.sum(a * a, axis=1)[:, None] + np.sum(b * b, axis=1)[None, :] - 2 * a @ b.T, 0.)
    xx, xy, yy = squared(x, x), squared(x, y), squared(y, y)
    np.fill_diagonal(xx, 0.)
    np.fill_diagonal(yy, 0.)
    sigma = np.median(np.sqrt(yy[np.triu_indices(m, 1)]))
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError('Positive target median bandwidth required')
    result = 0.
    for scale in (.5, 1., 2.):
        gamma = 1 / (2 * (scale * sigma) ** 2)
        ka, kb, kc = np.exp(-gamma * xx), np.exp(-gamma * xy), np.exp(-gamma * yy)
        result += (ka.sum() - np.trace(ka)) / (n * (n - 1)) + (kc.sum() - np.trace(kc)) / (m * (m - 1)) - 2 * kb.mean()
    return {'energy_u': float(2 * np.sqrt(xy).mean() - np.sqrt(xx).sum() / (n * (n - 1)) - np.sqrt(yy).sum() / (m * (m - 1))),
            'mmd2_u_multiscale': float(result)}


def systema(predicted_response, measured_response):
    """Equal-perturbation shared and drug-specific squared errors within one context."""
    p, y = np.asarray(predicted_response, float), np.asarray(measured_response, float)
    pm, ym = p.mean(0), y.mean(0)
    return {'bias_energy': float(np.mean((pm - ym) ** 2)),
            'specific_error_energy': float(np.mean(((p - pm) - (y - ym)) ** 2))}


def auroc(labels, scores):
    labels = np.asarray(labels, bool)
    return float(roc_auc_score(labels, scores)) if labels.any() and not labels.all() else np.nan


def precision_at_k(labels, scores, k):
    ix = np.argsort(-np.asarray(scores), kind='stable')[:k]
    return float(np.mean(np.asarray(labels)[ix]))


def signed_epr(labels, scores, k=100):
    """EPR@k for one edge sign: edges of that sign ranked by the matching signed score."""
    rate = np.mean(labels)
    return precision_at_k(labels, scores, min(k, len(scores))) / rate if rate else np.nan


def network_scores(truth, signed_scores):
    """Dyngen non-self candidates supplied as aligned flat arrays."""
    truth, scores = np.asarray(truth), np.asarray(signed_scores)
    labels, strength = truth != 0, abs(scores)
    density = labels.mean()
    positive, negative = truth > 0, truth < 0
    return {'auroc': auroc(labels, strength),
            'auprc_ratio': float(average_precision_score(labels, strength) / density) if density else np.nan,
            'epr_100': precision_at_k(labels, strength, 100) / density if density else np.nan,
            'activating_epr_100': signed_epr(positive, np.maximum(scores, 0)),
            'inhibitory_epr_100': signed_epr(negative, np.maximum(-scores, 0)),
            'balanced_sign_accuracy': float((np.mean(scores[positive] > 0) + np.mean(scores[negative] < 0)) / 2) if positive.any() and negative.any() else np.nan}


def beeline_auprc_ratio(labels, scores):
    """Continuous PR interpolation across score-tie groups, normalized by edge density."""
    labels, scores = np.asarray(labels, bool), np.asarray(scores, float)
    positives = labels.sum()
    if not positives or positives == len(labels):
        return np.nan
    order = np.argsort(-scores, kind='stable')
    labels, scores = labels[order], scores[order]
    boundaries = np.r_[0, np.flatnonzero(np.diff(scores)) + 1, len(scores)]
    tp = fp = area = 0.
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        a = float(labels[left:right].sum())
        b = right - left - a
        c, d = tp + fp, a + b
        if a:
            integral = a / d if c == 0 else a / d + (tp - a * c / d) / d * np.log((c + d) / c)
            area += a * integral / positives
        tp, fp = tp + a, fp + b
    return float(area / labels.mean())


def aggregate(frame, metrics, strata):
    """Seed median, fold mean, equal time mean, then equal stratum mean."""
    keys = strata + ['fold', 'time_h']
    seeds = frame.groupby(keys + ['seed'], dropna=False)[metrics].mean().reset_index()
    medians = seeds.groupby(keys, dropna=False)[metrics].median().reset_index()
    folds = medians.groupby(strata + ['time_h'], dropna=False)[metrics].mean().reset_index()
    return folds.groupby(strata, dropna=False)[metrics].mean().reset_index()


def paired_bootstrap(first, second, weights, draws=2000, seed=20261110):
    """Joint independent-unit resampling with fixed equal-stratum weights."""
    first, second, weights = map(lambda x: np.asarray(x, float), (first, second, weights))
    difference = first - second
    if first.shape != second.shape or first.shape != weights.shape or first.ndim != 1:
        raise ValueError('Aligned paired unit vectors and weights required')
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(draws):
        ix = rng.integers(0, len(first), len(first))
        samples.append(np.sum(difference[ix] * weights[ix]) / np.sum(weights[ix]))
    return float(np.sum(difference * weights) / weights.sum()), np.quantile(samples, [.025, .975]).tolist()


def systema_discrimination(predicted_response, measured_response):
    """Single-cell perturbation discrimination: centroid PCC accuracy and Top1 retrieval."""
    p, y = np.asarray(predicted_response, float), np.asarray(measured_response, float)
    if p.shape != y.shape or p.ndim != 2 or len(p) < 2:
        return {'centroid_pcc_acc': np.nan, 'top1_pcc_acc': np.nan}
    pc, yc = p - p.mean(0, keepdims=True), y - y.mean(0, keepdims=True)
    pc = pc - pc.mean(1, keepdims=True)
    yc = yc - yc.mean(1, keepdims=True)
    pn = np.linalg.norm(pc, axis=1, keepdims=True)
    yn = np.linalg.norm(yc, axis=1, keepdims=True)
    sim = np.divide(pc @ yc.T, pn @ yn.T, out=np.full((len(p), len(p)), np.nan), where=(pn @ yn.T) > 1e-12)
    diag = np.diag(sim)
    off_mask = ~np.eye(len(p), dtype=bool)
    acc = [float(np.mean(diag[i] > sim[i, off_mask[i]])) for i in range(len(p)) if np.isfinite(diag[i])]
    top1 = [float(diag[i] > np.nanmax(sim[i, off_mask[i]])) for i in range(len(p)) if np.isfinite(diag[i])]
    return {'centroid_pcc_acc': float(np.mean(acc)) if acc else np.nan,
            'top1_pcc_acc': float(np.mean(top1)) if top1 else np.nan}
