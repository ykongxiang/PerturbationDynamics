"""Kairos training: logarithmic clock and particle energy-distance objective."""
from dataclasses import dataclass
import numpy as np
import torch
from .dynamics import Dynamics, chemical_input, target_input
from .identity import build_coexpression_graph
from .losses import energy_distance_loss
PARTICLES = 32

@dataclass(frozen=True)
class Training:
    steps: int = 900
    learning_rate: float = 0.001
    substeps: int = 32

def tensor(value, device):
    return torch.as_tensor(value, dtype=torch.float32, device=device)

def tau(data, time):
    """Logarithmic experimental clock tau(t) = log(1 + t / t_0)."""
    return float(np.log1p(float(time) / data['origin']))

def draw(data, rng, *, device='cuda'):
    if data['dataset'] == 'epi88':
        return draw_epi88(data, rng, device=device)
    j = int(rng.integers(len(data['pairs'])))
    groups = rng.choice(data['pairs'][j], 8, replace=len(data['pairs'][j]) < 8)
    n = min(32, data['cells'].shape[2])
    ix, iy = ([], [])
    for i in groups:
        a = data['cells'][i, j]
        b = data['cells'][i, j + 1]
        ix.append(rng.choice(len(a), n, replace=False))
        iy.append(rng.choice(len(b), n, replace=False))
    x = data['cells'][groups[:, None], j, np.stack(ix)]
    y = data['cells'][groups[:, None], j + 1, np.stack(iy)]
    put = lambda a: tensor(a - data['b'], device)
    dt = tau(data, data['visible'][j + 1]) - tau(data, data['visible'][j])
    center = tensor(data['centers'][groups, j + 1] - data['b'], device)
    start_center = tensor(data['centers'][groups, j] - data['b'], device)
    if 'control_series' in data:
        ct = data['control_times']
        k = int(rng.choice(data['control_intervals']))
        pool = np.flatnonzero(data['control_series_valid'][:, k] & data['control_series_valid'][:, k + 1])
        cg = rng.choice(pool, 8, replace=len(pool) < 8)
        cx, cy = (data['control_series'][cg, k][:, None], data['control_series'][cg, k + 1][:, None])
        return dict(x=put(x), y=put(y), groups=groups, interval=j, dt=dt, center=center, start_center=start_center, cx=put(cx), cy=put(cy), cdt=tau(data, ct[k + 1]) - tau(data, ct[k]))
    ct = sorted(data['controls'])
    k = int(rng.integers(len(ct) - 1))
    ca, cb = (data['controls'][ct[k]], data['controls'][ct[k + 1]])
    ic = rng.choice(len(ca), min(32, len(ca)), replace=False)
    id_ = rng.choice(len(cb), min(32, len(cb)), replace=False)
    cx = ca[ic]
    cy = cb[id_]
    return dict(x=put(x), y=put(y), groups=groups, interval=j, dt=dt, start_center=start_center, center=center, cx=put(cx)[None], cy=put(cy)[None], cdt=tau(data, ct[k + 1]) - tau(data, ct[k]))

def draw_epi88(data, rng, *, device='cuda'):
    """Sample ragged single-cell populations directly without cached means."""
    j = int(rng.integers(len(data['pairs'])))
    groups = rng.choice(data['pairs'][j], 8, replace=len(data['pairs'][j]) < 8)
    visible = data['visible']

    def sample(x):
        return x[rng.choice(len(x), 32, replace=len(x) < 32)]
    x = np.stack([sample(data['pools'][data['series'][i], float(visible[j])]) for i in groups])
    y = np.stack([sample(data['pools'][data['series'][i], float(visible[j + 1])]) for i in groups])
    times = sorted(data['controls'])
    k = int(rng.integers(len(times) - 1))
    put = lambda a: tensor(a - data['b'], device)
    return dict(x=put(x), y=put(y), groups=groups, interval=j, dt=tau(data, visible[j + 1]) - tau(data, visible[j]), center=put(data['centers'][groups, j + 1]), start_center=put(data['centers'][groups, j]), cx=put(sample(data['controls'][times[k]]))[None], cy=put(sample(data['controls'][times[k + 1]]))[None], cdt=tau(data, times[k + 1]) - tau(data, times[k]))

def draw_origin(data, rng, *, device='cuda'):
    """dyngen shared-origin interval: 8 training groups from the time-0 control to one visible time."""
    j = int(rng.integers(len(data['visible'])))
    groups = rng.choice(len(data['cells']), 8, replace=False)
    n = min(8, data['cells'].shape[2])
    c0 = data['origin_control'] if 'origin_control' in data else data['control_bank'][0.0]
    ix = [rng.choice(len(c0), n, replace=False) for _ in groups]
    iy = [rng.choice(data['cells'].shape[2], n, replace=False) for _ in groups]
    put = lambda a: tensor(a - data['b'], device)
    return dict(x=put(np.stack([c0[i] for i in ix])), y=put(data['cells'][groups[:, None], j, np.stack(iy)]), groups=groups, interval=None, dt=tau(data, data['visible'][j]) - tau(data, 0.0), center=put(data['centers'][groups, j]), start_center=put(c0.mean(0, keepdims=True)).expand(len(groups), -1))

def finite_step(loss, parameters, optimizer):
    parameters = list(parameters)
    optimizer.zero_grad()
    loss.backward()
    if not torch.isfinite(loss) or any((p.grad is not None and (not torch.isfinite(p.grad).all()) for p in parameters)):
        raise FloatingPointError('Nonfinite loss or gradient')
    torch.nn.utils.clip_grad_norm_(parameters, 1.0)
    optimizer.step()
    if any((not torch.isfinite(p).all() for p in parameters)):
        raise FloatingPointError('Nonfinite weights')

def perturbation(model, data, batch):
    device = batch['x'].device
    f = tensor(data['features'][batch['groups']], device)[:, None]
    if data['dataset'] in ('l1000', 'epi88'):
        return chemical_input(model, f)
    if data['dataset'] == 'dyngen':
        mask = tensor(data['masks'][batch['groups']], device)[:, None]
        return target_input(model, f, mask)
    raise ValueError('Unknown dataset')

def numerical(model, x, dt, force):
    density = model.substeps
    with torch.no_grad():
        coarse = model(x, dt, force)
        try:
            model.substeps = density * 2
            fine = model(x, dt, force)
        finally:
            model.substeps = density
        difference = coarse - fine
        absolute = float(difference.abs().max())
        relative = float(difference.square().mean().sqrt() / fine.square().mean().sqrt().clamp_min(1e-08))
    receipt = dict(absolute=absolute, relative_rms=relative, density=density, passed=absolute < 0.001 and relative < 0.001)
    if not receipt['passed'] or not torch.isfinite(fine).all():
        raise FloatingPointError('RK4 half-step check failed: ' + str(receipt))
    return receipt

def fit(data, *, seed=0, device='cuda', config=None, report=None):
    config = config or Training()
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    genes = len(data['genes'])
    a = torch.full((genes,), -0.1, device=device)
    w = torch.zeros(genes, genes, device=device)
    if data['dataset'] == 'epi88':
        expression = np.concatenate(list(data['pools'].values()) + list(data['controls'].values()))
    else:
        expression = np.concatenate((data['cells'][data['valid']].reshape(-1, genes), np.concatenate([data['controls'][t] for t in data['visible']])))
    graph = build_coexpression_graph(expression)
    model = Dynamics(a, w, data['features'].shape[-1], graph, substeps=config.substeps, seed=seed).to(device)
    model.recompute = False
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    rng = np.random.default_rng(seed)
    trace = []
    has_origin = data['dataset'] == 'dyngen' and ('origin_control' in data or 0.0 in data.get('control_bank', {}))
    for step in range(1, config.steps + 1):
        batch = draw(data, rng, device=device)
        if has_origin and rng.random() < 0.5:
            control_part = {k: batch[k] for k in ('cx', 'cy', 'cdt')}
            batch = dict(draw_origin(data, rng, device=device), **control_part)
        force = perturbation(model, data, batch)
        if step == 1:
            initial_numeric = numerical(model, batch['x'], batch['dt'], force)
        pred, cpred = (model(batch['x'], batch['dt'], force), model(batch['cx'], batch['cdt'], None))
        drug = energy_distance_loss(pred, batch['y'], data['q'])
        ctrl = energy_distance_loss(cpred, batch['cy'], data['q'])
        weight = 1.0 if batch['interval'] is None else float(data['interval_weight'][batch['interval']])
        loss = weight * drug + ctrl + 0.01 * model.identity_penalty() + 0.0001 * (model.W * model.offdiag).square().mean()
        before = model.a.detach().clone() if step == 1 else None
        finite_step(loss, model.parameters(), optimizer)
        if step == 1 and float((model.a - before).abs().max()) == 0:
            raise RuntimeError('Parameters did not update')
        if step == 1 or step % 50 == 0:
            item = dict(step=step, loss=float(loss.detach()), drug_loss=float(drug.detach()), control_loss=float(ctrl.detach()))
            trace.append(item)
            if report:
                report(**item)
    terminal_numeric = numerical(model, batch['x'], batch['dt'], perturbation(model, data, batch))
    return (model, dict(a=a.cpu(), W=w.cpu(), graph=graph, trace=trace, initial_numeric=initial_numeric, terminal_numeric=terminal_numeric))
