"""Retrieval from visible training data and prediction anchors."""
import numpy as np
from .data import atomic_json as write


def standardize(reference, query):
    mu = reference.mean(0)
    sd = reference.std(0).clip(1e-06)
    x, y = ((reference - mu) / sd, (query - mu) / sd)
    return (
        x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12),
        y / np.linalg.norm(y, axis=1, keepdims=True).clip(1e-12),
    )


def embed(reference, query, blocks=None, weights=None):
    """Unified descriptor cosine embedding with optional block weights (L1000)."""
    if not blocks:
        return standardize(reference, query)
    xs, ys = ([], [])
    for (_name, a, b, kind), w in zip(blocks, weights):
        if w == 0:
            continue
        x, y = (reference[:, a:b], query[:, a:b])
        if kind == 'z':
            x, y = standardize(x, y)
        else:
            x = x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12)
            y = y / np.linalg.norm(y, axis=1, keepdims=True).clip(1e-12)
        xs.append(np.sqrt(w) * x)
        ys.append(np.sqrt(w) * y)
    x, y = (np.concatenate(xs, 1), np.concatenate(ys, 1))
    return (
        x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12),
        y / np.linalg.norm(y, axis=1, keepdims=True).clip(1e-12),
    )


def kernel(reference, query, k, temperature, exclude=None, blocks=None, weights=None):
    x, y = embed(reference, query, blocks, weights)
    sim = y @ x.T
    if exclude is not None:
        sim = np.where(exclude, -np.inf, sim)
    order = np.argsort(-sim, axis=1, kind='stable')[:, :k or len(x)]
    v = np.take_along_axis(sim, order, axis=1) / temperature
    v = np.exp(v - v.max(1, keepdims=True))
    v /= v.sum(1, keepdims=True)
    if exclude is not None:
        v = np.where(np.isfinite(np.take_along_axis(sim, order, axis=1)), v, 0.0)
        v /= v.sum(1, keepdims=True)
    w = np.zeros_like(sim)
    np.put_along_axis(w, order, v, axis=1)
    return w


def project_adjust(response, projects):
    """Offsets use only the supplied training groups; remove them before retrieval."""
    mean = response.mean(0)
    table = {}
    for p in sorted(set(projects)):
        keep = np.asarray(projects) == p
        n = int(keep.sum())
        table[p] = (response[keep].mean(0) - mean) * n / (n + 10.0)
    return (np.stack([table[p] for p in projects]), table)


def retrieval(data, root=None):
    """Per-time grouped cross-validated calibration of retrieval on training data."""
    response = data['cells'].mean(2) - data['centers']
    names = sorted(set(data['group_ids']))
    parents = {c: data['parents'][np.flatnonzero(data['group_ids'] == c)[0]] for c in names}
    unique = sorted(set(parents.values()))
    folded = {p: int(i % 3) for i, p in enumerate(np.random.default_rng(0).permutation(unique))}
    blocks = data.get('descriptor_blocks')
    # Retrieval uses the drug-embedding block only.
    mixes = [(1.0, 0.0, 0.0)] if blocks else [None]
    candidates = [(k, t, m) for k in (5, 20, 0) for t in (0.1, 0.5, 1.0) for m in mixes]
    errors = {c: {} for c in candidates}
    banks = []

    def bank(indices, j):
        ids = sorted(set(data['group_ids'][indices]))
        groups = [indices[data['group_ids'][indices] == c] for c in ids]
        values = response[indices, j].copy()
        table = {}
        if data['dataset'] == 'l1000':
            off, table = project_adjust(values, data['projects'][indices])
            values -= off
        pos = {int(i): k for k, i in enumerate(indices)}
        means = np.stack([values[[pos[int(i)] for i in g]].mean(0) for g in groups])
        return dict(
            names=ids,
            groups=groups,
            descriptors=np.stack([data['descriptors'][g].mean(0) for g in groups]),
            response=means,
            table=table,
            parents=np.asarray([parents[c] for c in ids]),
        )

    folds = []
    for f in range(3):
        folds.append(dict(
            fold=f,
            train=[c for c in names if folded[parents[c]] != f],
            held=[c for c in names if folded[parents[c]] == f],
        ))
    for j in range(len(data['visible'])):
        available = np.flatnonzero(data['valid'][:, j])
        banks.append(bank(available, j))
        for f in range(3):
            ti = np.asarray([i for i in available if folded[parents[data['group_ids'][i]]] != f], int)
            hi = np.asarray([i for i in available if folded[parents[data['group_ids'][i]]] == f], int)
            if not len(ti) or not len(hi):
                raise ValueError('Insufficient training observations in a cross-validation time or fold')
            bk = bank(ti, j)
            off = np.stack([bk['table'].get(p, np.zeros(response.shape[-1])) for p in data['projects'][hi]])
            for c in candidates:
                w = kernel(bk['descriptors'], data['descriptors'][hi], c[0], c[1], blocks=blocks, weights=c[2])
                pred = w @ bk['response'] + off
                if data['dataset'] == 'dyngen':
                    mse = np.square(pred - response[hi, j]).mean(1)
                else:
                    a = pred - pred.mean(1, keepdims=True)
                    b = response[hi, j] - response[hi, j].mean(1, keepdims=True)
                    mse = 1 - (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)).clip(1e-12)
                for index, value in zip(hi, mse):
                    errors[c].setdefault(data['group_ids'][index], []).append(float(value))
    ranking = sorted(((float(np.mean([np.mean(v) for v in errors[c].values()])), i, c) for i, c in enumerate(candidates)))
    best = ranking[0][2]
    if root is not None:
        write(
            root / 'results/RETRIEVAL.json',
            dict(
                k=best[0],
                temperature=best[1],
                block_weights=best[2],
                folds=folds,
                blocks=blocks and [b[0] for b in blocks],
                criterion='training parent/TF macro visible response ' + ('MSE' if data['dataset'] == 'dyngen' else 'PCC'),
                candidates=[dict(k=c[0], temperature=c[1], block_weights=c[2], mse=s) for s, _, c in ranking],
                descriptor_fit='fold training data only; dyngen PCA uses visible controls only',
                project_kappa=10,
            ),
        )
    return dict(banks=banks, k=best[0], temperature=best[1], weights=best[2], blocks=blocks)


def retrieved_profile(data, descriptor, parent, project):
    """Per-gene retrieved training responses at every visible time, excluding the own parent or TF group."""
    r = data['retrieval']
    out = []
    for bk in r['banks']:
        w = kernel(
            bk['descriptors'],
            descriptor[None],
            r['k'],
            r['temperature'],
            exclude=(bk['parents'] == parent)[None],
            blocks=r.get('blocks'),
            weights=r.get('weights'),
        )[0]
        value = w @ bk['response']
        if data['dataset'] == 'l1000':
            value = value + bk['table'].get(project, np.zeros_like(value))
        out.append(value)
    return (np.stack(out, -1) / np.sqrt(data['q'])).astype(np.float32)


def start_population(data, qi):
    """Build the initial state at the latest visible anchor not exceeding query time t."""
    q = data['query'][qi]
    t = float(q['time_h'])
    v = data['visible']
    if t < v[0]:
        raise ValueError('Query precedes all visible anchors')
    j = int(np.flatnonzero(v <= t)[-1])
    s = float(v[j])
    lookup = {c: i for i, c in enumerate(data['series'])}
    ci = lookup.get(q['series_id'])
    if ci is not None:
        available = np.flatnonzero((v <= t) & data['valid'][ci])
        if len(available):
            j = int(available[-1])
            s = float(v[j])
        else:
            ci = None
    if data['dataset'] == 'dyngen' and ci is None:
        s = 0.0
        control = np.asarray(data['control_bank'][0.0], np.float32)
        x = control.copy()
        feature = np.ones(1, np.float32)
        mask = np.zeros(len(data['genes']), np.float32)
        mask[data['genes'].index(data['split']['targets'][q['condition']])] = 1
        return dict(t=t, s=s, x=x, control=control, feature=feature, mask=mask)
    control = np.asarray(data['controls'][s], np.float32)
    if data['dataset'] == 'l1000':
        row = data['matched_rowmap'].get((q['series_id'], s))
        if row is not None:
            control = np.asarray(data['matched_bank'][row], np.float32)[None]
    if ci is not None:
        x = data['cells'][ci, j].copy()
        if data['dataset'] == 'l1000':
            control = data['centers'][ci, j][None]
    else:
        r = data['retrieval']
        bk = r['banks'][j]
        w = kernel(
            bk['descriptors'],
            data['query_descriptors'][qi:qi + 1],
            r['k'],
            r['temperature'],
            blocks=r.get('blocks'),
            weights=r.get('weights'),
        )[0]
        response = w @ bk['response']
        if data['dataset'] == 'l1000':
            response += bk['table'].get(q['project_code'], np.zeros_like(response))
            x = (control.mean(0) + response)[None]
        else:
            rng = np.random.default_rng(3107 + qi)
            donors = rng.choice(len(w), len(control), p=w)
            draw = []
            for donor in donors:
                gi = rng.choice(bk['groups'][donor])
                pool = data['cells'][gi, j]
                draw.append(pool[rng.integers(len(pool))] - pool.mean(0))
            residual = np.stack(draw)
            residual -= residual.mean(0)
            x = control.mean(0) + response + residual
    if data['dataset'] == 'l1000':
        feature = (data['query_descriptors'][qi][:len(data['feature_mu'])] - data['feature_mu']) / data['feature_sd']
        mask = np.ones(len(data['genes']), np.float32)
    else:
        feature = np.ones(1, np.float32)
        mask = np.zeros(len(data['genes']), np.float32)
        mask[data['genes'].index(data['split']['targets'][q['condition']])] = 1
    return dict(
        t=t,
        s=s,
        x=x.astype(np.float32),
        control=control.astype(np.float32),
        feature=feature.astype(np.float32),
        mask=mask,
    )


def start_epi88(data, qi):
    q = data['query'][qi]
    t = float(q['time_h'])
    v = data['visible']
    if t < v[0]:
        raise ValueError('Backward query')
    j = int(np.flatnonzero(v <= t)[-1])
    s = float(v[j])
    rng = np.random.default_rng(3107 + qi)
    control = data['controls'][s]
    control_sample = control[rng.choice(len(control), 512, replace=len(control) < 512)]
    if q['series_id'] in data['series']:
        pool = data['pools'][q['series_id'], s]
        x = pool[rng.choice(len(pool), 512, replace=len(pool) < 512)].copy()
    else:
        r = data['retrieval']
        bk = r['banks'][j]
        w = kernel(bk['descriptors'], data['query_descriptors'][qi:qi + 1], r['k'], r['temperature'])[0]
        response = w @ bk['response']
        donors = rng.choice(len(w), 512, p=w)
        residual = []
        for donor in donors:
            gi = int(rng.choice(bk['groups'][donor]))
            pool = data['pools'][data['series'][gi], s]
            residual.append(pool[rng.integers(len(pool))] - data['cells'][gi, j, 0])
        residual = np.stack(residual)
        residual -= residual.mean(0)
        x = control.mean(0) + response + residual
    control_sample = control_sample - control_sample.mean(0) + control.mean(0)
    return dict(
        t=t,
        s=s,
        x=x.astype(np.float32),
        control=control_sample.astype(np.float32),
        feature=((data['query_descriptors'][qi] - data['feature_mu']) / data['feature_sd']).astype(np.float32),
        mask=np.ones(len(data['genes']), np.float32),
    )


def start(data, index):
    return (start_epi88 if data['dataset'] == 'epi88' else start_population)(data, index)
