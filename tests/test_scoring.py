"""Metric edge cases, Systema discrimination, untransformed LinearTime and published aggregation."""
import numpy as np
import pandas as pd
from kairos.linear_time import fit as fit_linear_time, ridge_predict, interaction_features
def time_features(dataset, descriptors, hours):
    return interaction_features(descriptors, hours)
from kairos.scoring import (
    aggregate,
    beeline_auprc_ratio,
    next_step_direction,
    paired_bootstrap,
    pcc,
    population_scores,
    profile_scores,
    systema_discrimination,
)
from kairos.readout_data import retrieval


def test_response_and_discrimination_metrics():
    assert np.isnan(pcc([1, 1], [1, 2]))
    scored = profile_scores([2, -1, 0], [2, -1, 0], [0, 0, 0], [0, 1])
    assert scored['delta_mse'] == 0
    assert scored['significant_deg_direction'] == 1
    assert scored['response_precision_at_100_up'] == 1
    assert next_step_direction(np.array([1, -2]), np.array([1, -2]), np.zeros(2)) == 1
    assert np.isnan(population_scores(np.ones((1, 2)), np.ones((3, 2)))['energy_u'])
    assert beeline_auprc_ratio([1, 0], [1, 0]) == 2
    assert beeline_auprc_ratio([1, 0], [0, 0]) == 1
    disc = systema_discrimination(np.array([[1., 0., -1.], [-1., 0., 1.]]), np.array([[1., 0., -1.], [-1., 0., 1.]]))
    assert disc == {'centroid_pcc_acc': 1.0, 'top1_pcc_acc': 1.0}


def test_untransformed_linear_time_and_unipert_retrieval():
    feats = time_features('epi88', [[2.0, -1.0], [0.5, 3.0]], [6.0, 24.0])
    np.testing.assert_allclose(feats[:, 2], [6.0, 24.0])
    np.testing.assert_allclose(feats[:, 3:], [[12.0, -6.0], [12.0, 72.0]])
    rng = np.random.default_rng(42)
    d = rng.normal(size=(12, 4))
    h = np.tile([6.0, 24.0], 6)
    p = np.repeat(['p0', 'p1', 'p2', 'p3', 'p4', 'p5'], 2)
    x = time_features('epi88', d, h)
    y = x @ rng.normal(size=(x.shape[1], 5))
    model = fit_linear_time(x, y, p, average='fold')
    pred = model.response(x)
    assert pred.shape == y.shape and np.isfinite(pred).all()

    data = dict(
        dataset='l1000',
        visible=np.array([6.0, 24.0]),
        cells=rng.normal(size=(6, 2, 1, 5)),
        centers=np.zeros((6, 2, 5)),
        valid=np.ones((6, 2), dtype=bool),
        group_ids=np.array([f'g{i}' for i in range(6)]),
        parents=np.array([f'p{i}' for i in range(6)]),
        projects=np.array(['projA'] * 6),
        descriptors=rng.normal(size=(6, 8)),
        descriptor_blocks=[('unipert', 0, 4, 'z'), ('morgan', 4, 6, 'l2'), ('target', 6, 8, 'l2')],
    )
    ret = retrieval(data)
    assert ret['weights'] == (1.0, 0.0, 0.0)


def test_aggregation_and_bootstrap():
    frame = pd.DataFrame([{'method': 'Kairos', 'fold': fold, 'seed': seed, 'time_h': hour, 'value': seed + fold + hour}
                          for fold in (1, 2) for seed in (0, 1, 2) for hour in (6, 24)])
    assert aggregate(frame, ['value'], ['method']).value.iloc[0] == 17.5
    point, interval = paired_bootstrap([1, 1], [0, 0], [1, 1])
    assert point == 1 and interval == [1, 1]
