"""Export a signed source-by-target network from a trained Kairos-GRN checkpoint."""
import argparse
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kairos.grn_data import load_grn
from kairos.grn import GRN, BeelineGRN

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('data', type=Path, help='Original training archive used to reconstruct graph buffers')
p.add_argument('checkpoint', type=Path)
p.add_argument('output', type=Path)
a = p.parse_args()
torch.set_num_threads(1)
saved = torch.load(a.checkpoint, weights_only=True, map_location='cpu')
train, _, route, prior = load_grn(a.data, saved['dataset'])
if list(route.genes) != saved['genes']:
    raise ValueError('Checkpoint/input gene order differs')
torch.manual_seed(saved['seed'])
expression = torch.as_tensor(train, dtype=torch.float32)
model = BeelineGRN(expression, route, prior) if saved['dataset'] == 'beeline' else GRN(expression, route)
model.load_state_dict(saved['state_dict'])
model.eval()
with torch.no_grad():
    adjacency = model.adjacency().cpu().numpy()
a.output.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(a.output, genes=np.asarray(route.genes), adjacency=adjacency)
