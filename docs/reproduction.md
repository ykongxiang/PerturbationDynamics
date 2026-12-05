# Reproduction

## Dynamics

The README commands fit the bundled L1000 subset and predict six 48-hour queries.
The same entry points accept prepared L1000, Parse-Epi and dyngen dictionaries (see inputs.md).
Defaults: 900 Adam updates, learning rate 0.001, 32 particles and 32 RK4 substeps.
The clock is log(1 + t / t0). Seeds and compute devices are execution options.

Forward-looking prediction uses visible observations and projected controls.
A response readout adds the measured query-time control to the predicted treatment-minus-model-control response
(`kairos.readouts.control_anchored`). Measured query-time treated expression is used only by a separate evaluator.

## Static GRN

```sh
python scripts/train_grn.py data/grn.npz runs/grn.pt --dataset dyngen --seed 0 --device cpu
python scripts/infer_grn.py data/grn.npz runs/grn.pt runs/network.npz
```

For the experimental GRN benchmark, use `--dataset beeline` and supply the observed TF/PPI route and prior arrays.
Training runs 100 epochs with learning rate 0.02, target sampling ratio 0.15 and
a 30-epoch sparsity warmup followed by a 60-epoch ramp. Checkpoints minimize validation
reconstruction loss.
Network output `adjacency[i, j]` is the signed source-gene i to target-gene j score.

## Reference methods and evaluation

Global TM: `readouts.train_mean_l1000` or `readouts.train_mean_singlecell`.
LinearTime: `linear_time.bulk_features` or `linear_time.interaction_features`, then
`linear_time.fit` and the returned object's `response` method. Time uses experimental hours
or recorded simulation time. Regularization selection groups observations by perturbation parent.
Control interpolation/extrapolation: `control_projection.time_weights`.

```sh
python scripts/score.py evaluation.npz query_metadata.csv runs/query_scores.csv
```

The scoring archive supplies aligned prediction, target and matched control means,
optional DEG masks, and optional population coordinates in a common PCA50 space.
Evaluation inputs remain separate from training inputs. The aggregation helpers
require caller-supplied grouping columns.

The dyngen DEG definition is a two-sided Welch test over all 500 genes with
Benjamini-Hochberg q < 0.05. There is no top-gene fallback; DEG correlation omits queries
with fewer than two significant genes. Population TM scores are undefined.
