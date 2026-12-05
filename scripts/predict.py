"""Predict without query treated expression (Methods, readouts)."""
import argparse
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kairos import Kairos
from kairos.data import load_data, validate_inputs
from kairos.readout_data import start, retrieval
from kairos.readouts import propagate
from kairos.fusion import fused_direct

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('data', type=Path)
p.add_argument('checkpoint', type=Path)
p.add_argument('output', type=Path)
a = p.parse_args()
torch.set_num_threads(1)
data = validate_inputs(load_data(a.data))
if 'retrieval' not in data:
    data['retrieval'] = retrieval(data)
saved = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
if list(data['genes']) != saved['genes']:
    raise ValueError('Checkpoint/input gene order differs')
initial = saved['initialization']
model = Kairos(initial['a'], initial['W'], saved['feature_dim'], initial['graph'], seed=saved['seed'])
model.load_state_dict(saved['state_dict'])
model.recompute = False
values = [propagate(model, data['dataset'], start(data, i), data['b'], data['origin']) for i in range(len(data['query']))]
direct, control = map(np.stack, zip(*values))
fused, _ = fused_direct(model, data, direct, 'cpu')
a.output.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(a.output, prediction=direct, model_control=control, continuous=fused)
