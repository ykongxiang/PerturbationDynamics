"""CPU forward, one synthetic update, flow and metric checks (SI Notes 1, 5, 6)."""
import numpy as np
import torch
from kairos import Kairos
from kairos.identity import build_coexpression_graph
from kairos.dynamics import chemical_input
from kairos.losses import energy_distance_loss
from kairos.dynamics_training import finite_step
from kairos.scoring import profile_scores, population_scores, systema, network_scores
from kairos.control_projection import time_weights
from kairos.flow import decomposition


def test_cpu_smoke():
    torch.set_num_threads(1)
    torch.manual_seed(0)
    genes = 7
    graph = build_coexpression_graph(torch.randn(20, genes))
    model = Kairos(torch.full((genes,), -.1), torch.zeros(genes, genes), 3, graph)
    model.recompute = False
    x, y = torch.randn(2, 4, genes), torch.randn(2, 4, genes)
    force = chemical_input(model, torch.randn(2, 1, 3))
    value = model(x, .1, force)
    assert value.shape == x.shape and torch.isfinite(value).all()
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    before = model.a.detach().clone()
    loss = energy_distance_loss(value, y, 1.)
    finite_step(loss, model.parameters(), optimizer)
    assert not torch.equal(before, model.a)
    scores = profile_scores(value[0].detach().numpy().mean(0), y[0].numpy().mean(0), np.zeros(genes), [0, 1, 2])
    assert np.isfinite(list(scores.values())).all()
    distances = population_scores(value[0].detach().numpy(), y[0].numpy())
    assert np.isfinite(list(distances.values())).all()
    result = systema(np.ones((3, genes)), np.zeros((3, genes)))
    assert result['bias_energy'] == 1 and result['specific_error_energy'] == 0
    flow = decomposition(model, x[0, 0], y[0, 0], force[0, 0])
    assert torch.allclose(flow['velocity'], model.drift(x[0, 0], force[0, 0]) - model.drift(y[0, 0]), atol=1e-6)
    assert np.allclose(time_weights([6, 24], [15, 48]), [[.5, .5], [-4 / 3, 7 / 3]])
    assert network_scores([1, -1, 0, 0], [2, -2, .1, .2])['auroc'] == 1
