"""Score aligned saved means and optional PCA50 populations (SI Note 5)."""
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kairos.scoring import profile_scores, population_scores, systema


def score_file(arrays, metadata):
    rows = []
    with np.load(arrays, allow_pickle=False) as saved:
        for i, row in metadata.iterrows():
            deg = np.flatnonzero(saved['deg'][i]) if 'deg' in saved else None
            scores = profile_scores(saved['prediction'][i], saved['target'][i], saved['control'][i], deg)
            if 'prediction_pca50' in saved:
                scores.update(population_scores(saved['prediction_pca50'][i], saved['target_pca50'][i]))
            rows.append(dict(row, **scores))
        for _, indices in metadata.groupby(['task', 'time_h']).groups.items():
            indices = np.asarray(indices)
            groups = metadata.loc[indices, ['parent_id', 'pert_id']].reset_index(drop=True)
            def parent_means(values):
                frame = pd.DataFrame(values)
                frame.index = pd.MultiIndex.from_frame(groups)
                return frame.groupby(level=[0, 1]).mean().groupby(level=0).mean().to_numpy()
            control = saved['control'][indices].astype(float)
            components = systema(parent_means(saved['prediction'][indices].astype(float) - control),
                                 parent_means(saved['target'][indices].astype(float) - control))
            for i in indices:
                rows[i].update(components)
    return pd.DataFrame(rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('arrays', type=Path)
    p.add_argument('metadata', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    score_file(a.arrays, pd.read_csv(a.metadata)).to_csv(a.output, index=False, float_format='%.17g')
