"""Train Kairos on a prepared visible-observation tensor dictionary (SI Note 1)."""
import argparse
from pathlib import Path
import sys
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kairos.dynamics_training import fit
from kairos.data import load_data, validate_inputs

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('data', type=Path)
p.add_argument('output', type=Path)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--device', default='cpu')
a = p.parse_args()
if torch.device(a.device).type == 'cpu':
    torch.set_num_threads(1)
data = validate_inputs(load_data(a.data), training=True)
a.output.parent.mkdir(parents=True, exist_ok=True)
model, initialization = fit(data, seed=a.seed, device=a.device)
torch.save({'state_dict': model.state_dict(), 'initialization': initialization,
            'feature_dim': data['features'].shape[-1], 'seed': a.seed, 'genes': [str(g) for g in data['genes']]}, a.output)
