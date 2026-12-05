"""Interpolation fusion; errors are fitted on training groups only."""
import numpy as np
import torch
from .readout_data import retrieved_profile,start,kernel
from .dynamics_training import tau
from .readouts import force

class Propagator:

    def __init__(self, A):
        A = torch.as_tensor(A, dtype=torch.float64)
        self.lam, self.V = torch.linalg.eig(A)
        self.Vi = torch.linalg.inv(self.V)
        self.M = self.Vi @ self.Vi.T
        self.sum = self.lam[:, None] + self.lam[None, :]
        self.cache = {}

    def phi_sigma(self, dt):
        phi = (self.V * torch.exp(self.lam * dt)[None, :] @ self.Vi).real
        small = self.sum.abs() < 1e-12
        F = torch.where(small, torch.full_like(self.sum, dt), (torch.exp(self.sum * dt) - 1) / torch.where(small, torch.ones_like(self.sum), self.sum))
        S = (self.V @ (self.M * F) @ self.V.T).real
        return (phi, (S + S.T) / 2)

    def gain(self, dt1, dt2, rs, q, rv):
        key = tuple((round(x, 9) for x in (dt1, dt2, rs, q, rv)))
        if key not in self.cache:
            P1, S1 = self.phi_sigma(dt1)
            P2, S2 = self.phi_sigma(dt2)
            Pt = rs * P1 @ P1.T + q * S1
            Q = P2 @ Pt @ P2.T + q * S2 + rv * torch.eye(len(S1), dtype=S1.dtype)
            self.cache[key] = torch.linalg.solve(Q, P2 @ Pt).T.float().numpy()
        return self.cache[key]

def anchor_at(data, i, v):
    """State at visible time v by the start rule without the origin shortcut (own observation or retrieved)."""
    q = data['query'][i]
    series = {c: k for k, c in enumerate(data['series'])}
    ci = series.get(q['series_id'])
    j = int(np.flatnonzero(data['visible'] == v)[0])
    if ci is not None and data['valid'][ci, j]:
        x = data['cells'][ci, j]
        control = data['centers'][ci, j][None] if data['dataset'] == 'l1000' else data['controls'][v]
        return ((x - control.mean(0)).mean(0), True)
    r = data['retrieval']
    bk = r['banks'][j]
    w = kernel(bk['descriptors'], data['query_descriptors'][i:i + 1], r['k'], r['temperature'], blocks=r.get('blocks'), weights=r.get('weights'))[0]
    resp = w @ bk['response']
    if data['dataset'] == 'l1000':
        resp = resp + bk['table'].get(q.get('project_code', ''), np.zeros_like(resp))
    return (resp, False)

def calibrate(model, data, P, device):
    b = data['b']
    resp = data['cells'].mean(2) - data['centers']
    r, loo = ({}, {})
    for j in range(len(data['visible'])):
        rows = np.flatnonzero(data['valid'][:, j])
        rows = rows[np.random.default_rng(j).permutation(len(rows))[:300]]
        est = np.stack([retrieved_profile(data, data['descriptors'][i], data['parents'][i], data['projects'][i])[:, j] for i in rows]) * np.sqrt(data['q'])
        r[j] = float(np.square(est - resp[rows, j]).mean())
        loo[j] = dict(zip(rows.tolist(), est))
    origin = data['dataset'] == 'dyngen'
    num = den = 0.0
    for j in range(len(data['visible']) - (0 if origin else 1)):
        jv = j if origin else j + 1
        rows = [i for i in (np.flatnonzero(data['valid'][:, jv]) if origin else data['pairs'][j]) if origin or i in loo[j]][:300]
        if not rows:
            continue
        s = 0.0 if origin else float(data['visible'][j])
        dt = tau(data, data['visible'][jv]) - tau(data, s)
        with torch.no_grad():
            if origin:
                c0 = data['control_bank'][0.0].mean(0)
                x0 = np.repeat(c0[None], len(rows), 0)
                cs = x0
            else:
                cs = data['centers'][rows, j]
                x0 = np.stack([data['centers'][i, j] + loo[j][i] for i in rows])
            tens = lambda a: torch.as_tensor(np.asarray(a) - b, dtype=torch.float32, device=device)
            p = force(model, data['dataset'], torch.as_tensor(data['features'][rows], dtype=torch.float32, device=device), torch.as_tensor(data['masks'][rows], dtype=torch.float32, device=device))
            rf = (model(tens(x0), dt, p) - model(tens(cs), dt, None)).cpu().numpy()
        mse = float(np.square(rf - resp[rows, jv]).mean())
        Phi, S = P.phi_sigma(dt)
        rs = 0.0 if origin else r[j]
        num += max(mse - rs * float((Phi * Phi).sum() / len(Phi)), 0.001 * mse) * len(rows)
        den += float(torch.diagonal(S).mean()) * len(rows)
    return (r, num / max(den, 1e-12))

def fused_direct(model, data, direct, device):
    """Return the fused direct array (same shape as direct) and a receipt."""
    with torch.no_grad():
        P = Propagator(model.generator().double().cpu().numpy())
    r, q = calibrate(model, data, P, device)
    out = direct.copy()
    used = 0
    b = data['b']
    for i, item in enumerate(data['query']):
        if item.get('time_kind') != 'interpolation':
            continue
        a = start(data, i)
        t, s = (a['t'], a['s'])
        later = [u for u in data['visible'] if u > t]
        if not later or s >= t:
            continue
        v = float(later[0])
        a_v, own_v = anchor_at(data, i, v)
        js = int(np.flatnonzero(data['visible'] == s)[0]) if s in data['visible'] else None
        own_s = s == 0.0 or (js is not None and data['query'][i].get('series_id') in set(data['series']) and data['valid'][list(data['series']).index(data['query'][i]['series_id']), js])
        rs = 0.0 if own_s else r[js]
        rv = 0.0 if own_v else r[int(np.flatnonzero(data['visible'] == v)[0])]
        dt1, dt2 = (tau(data, t) - tau(data, s), tau(data, v) - tau(data, t))
        with torch.no_grad():
            x = torch.as_tensor(a['x'] - b, device=device)
            c = torch.as_tensor(a['control'] - b, device=device)
            pp = force(model, data['dataset'], torch.as_tensor(a['feature'], device=device)[None].expand(len(x), -1), torch.as_tensor(a['mask'], device=device)[None].expand(len(x), -1))
            xv = model(x, dt1 + dt2, pp).mean(0)
            cv = model(c, dt1 + dt2, None).mean(0)
            ct = model(c, dt1, None).mean(0)
        rf_v = (xv - cv).cpu().numpy()
        K = P.gain(dt1, dt2, rs, q, rv)
        out[i] = direct[i] + (a_v - rf_v) @ K.T
        used += 1
    return (out, dict(q=q, retrieval_error={float(data['visible'][k]): v for k, v in r.items()}, fused_queries=used))
