import numpy as np
import pytest
import torch
from kairos.grn import TFPpiRoute
from kairos.grn_training import Training, fit_dyngen, fit_beeline, assert_no_self_expression_leak
from kairos.data import load_data, validate_inputs
from kairos.scoring import deg_indices, profile_scores

@pytest.mark.parametrize('dataset', ['dyngen', 'beeline'])
def test_grn_training_and_network_direction(dataset):
    torch.set_num_threads(1)
    rng = np.random.default_rng(7)
    train = rng.poisson(2, size=(24, 7)).astype(np.float32)
    validation = rng.poisson(2, size=(12, 7)).astype(np.float32)
    genes = tuple(f'g{i}' for i in range(7))
    idx = np.arange(7)
    route = TFPpiRoute(genes, genes, idx, idx, np.ones(7, np.float32), 0.)
    kwargs = dict(route=route, config=Training(epochs=3), seed=0, device='cpu')
    fit = (fit_beeline(train, validation, prior=np.ones((7, 7), np.float32), **kwargs)
           if dataset == 'beeline' else fit_dyngen(train, validation, **kwargs))
    assert 1 <= fit.best_epoch <= 3 and np.isfinite(fit.best_validation_loss)
    adjacency = fit.model.adjacency().detach().numpy()
    assert adjacency.shape == (7, 7) and np.isfinite(adjacency).all()
    assert np.all(np.diag(adjacency) == 0)
    assert assert_no_self_expression_leak(fit.model, torch.from_numpy(validation)) < 2e-5

def test_no_deg_fallback_or_single_gene_correlation():
    values = np.random.default_rng(0).normal(size=(20, 8))
    assert len(deg_indices(values, values)) == 0
    assert np.isnan(profile_scores([1, 2], [1, 2], [0, 0], [0])['significant_deg_delta_pearson'])

def test_training_rejects_inference_inputs():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    train = load_data(root / 'demo/l1000_a549_demo_train.pt')
    validate_inputs(train, training=True)
    query = load_data(root / 'demo/l1000_a549_demo_inference.pt')
    validate_inputs(query)
    with pytest.raises(ValueError):
        validate_inputs(query, training=True)
