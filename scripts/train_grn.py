"""Train the fixed Kairos-GRN model using a preassigned validation partition."""
import argparse
from pathlib import Path
import sys
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kairos.grn_data import load_grn
from kairos.grn_training import fit_beeline, fit_dyngen

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('data', type=Path)
p.add_argument('output', type=Path)
p.add_argument('--dataset', choices=('dyngen', 'beeline'), required=True)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--device', default='cpu')
a = p.parse_args()
if torch.device(a.device).type == 'cpu':
    torch.set_num_threads(1)
train, validation, route, prior = load_grn(a.data, a.dataset)
kwargs = dict(route=route, seed=a.seed, device=a.device)
result = (fit_beeline(train, validation, prior=prior, **kwargs) if a.dataset == 'beeline'
          else fit_dyngen(train, validation, **kwargs))
a.output.parent.mkdir(parents=True, exist_ok=True)
torch.save(dict(state_dict=result.model.state_dict(), dataset=a.dataset, seed=a.seed,
                genes=[str(g) for g in route.genes], best_epoch=result.best_epoch,
                best_validation_loss=result.best_validation_loss,
                history=result.history), a.output)
print(f'Best validation epoch: {result.best_epoch}; loss: {result.best_validation_loss:.6g}')
