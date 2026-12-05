"""RK4 integration with block checkpointing and signed intervals."""
import math
import torch
from torch.utils.checkpoint import checkpoint

def rk4(function, state, start, stop, density, recompute=False, *, checkpoint_steps=1):
    if type(checkpoint_steps) is not int or checkpoint_steps < 1:
        raise ValueError('checkpoint_steps must be a positive integer')
    count = max(1, math.ceil(density * abs(stop - start)))
    h = (stop - start) / count
    chunk = checkpoint_steps if recompute and torch.is_grad_enabled() else count
    for first in range(0, count, chunk):

        def block(x, first=first, last=min(first + chunk, count)):
            for i in range(first, last):
                t = start + h * i
                k1 = function(t, x)
                k2 = function(t + h / 2, x + h * k1 / 2)
                k3 = function(t + h / 2, x + h * k2 / 2)
                k4 = function(t + h, x + h * k3)
                x = x + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
            return x
        state = checkpoint(block, state, use_reentrant=False) if recompute and torch.is_grad_enabled() else block(state)
    return state
