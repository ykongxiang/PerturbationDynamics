"""Energy-distance objective for Kairos."""
import math
import torch

ENERGY_WEIGHT = 3.0


def energy_v(x, y):
    """Biased empirical energy, normalized by sqrt(gene count), singleton-safe."""
    scale = math.sqrt(x.shape[-1])
    dist = lambda a, b: torch.cdist(a, b, compute_mode='donot_use_mm_for_euclid_dist') / scale
    return 2 * dist(x, y).mean((-1, -2)) - dist(x, x).mean((-1, -2)) - dist(y, y).mean((-1, -2))


def energy_distance_loss(pred, target, q):
    """Energy distance 3 * E(pred, target) / sqrt(q), averaged across groups."""
    return (ENERGY_WEIGHT * energy_v(pred, target) / math.sqrt(q)).mean()
