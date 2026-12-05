"""Portable tensor-dictionary I/O. Load trusted tensor-only inputs."""
import json
from pathlib import Path
import numpy as np
import torch

def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)

def load_data(path):
    def convert(value):
        if isinstance(value, torch.Tensor):
            return value.cpu().numpy()
        if isinstance(value, dict):
            return {k: convert(v) for k, v in value.items()}
        if isinstance(value, tuple) and all(isinstance(v, str) for v in value):
            return np.asarray(value)
        if isinstance(value, (tuple, list)):
            return [convert(v) for v in value]
        return value
    return convert(torch.load(path, weights_only=True, map_location='cpu'))

def validate_inputs(data, *, training=False):
    if data.get('held_treated_read', False) is not False:
        raise ValueError('Held-out treated observations cannot be an input')
    if training and any(k in data for k in ('query', 'query_descriptors', 'target')):
        raise ValueError('Use a separate visible-observation training dictionary')
    if any('expression' in row or 'target' in row for row in data.get('query', [])):
        raise ValueError('Query dictionaries cannot contain treated targets')
    if data['dataset'] not in ('l1000', 'epi88', 'dyngen'):
        raise ValueError('Unsupported dynamics dataset')
    if len(data['genes']) != len(set(data['genes'])):
        raise ValueError('Duplicate genes')
    return data
