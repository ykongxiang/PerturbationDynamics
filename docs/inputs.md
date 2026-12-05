# Input formats

## Prepared dynamics dictionaries

The bundled `.pt` files contain tensors, primitive values and dictionaries and load with
`torch.load(weights_only=True)`. `kairos.data.load_data` converts tensors into NumPy arrays.
The example is a concrete input template; preserve gene order across files.

| Key | Meaning |
| --- | --- |
| `dataset`, `genes` | `l1000`, `epi88` or `dyngen`; ordered gene names |
| `cells` | Visible treated states, groups x times x cells x genes (L1000/dyngen) |
| `centers`, `b` | Matched visible control centers and training baseline |
| `visible`, `origin`, `q` | Visible times, clock origin and training normalization |
| `features`, `masks` | Drug descriptors or genetic perturbation encodings |
| `valid`, `pairs`, `interval_weight` | Available training observations and intervals |
| `controls` | Visible-time control populations |
| `series` | Ordered group labels |

Optional observed-control series and dyngen origin populations are supported by
`dynamics_training.py`. Parse-Epi uses ragged population lists.
Inference additionally supplies target-free `query` records, `query_descriptors`,
training descriptors, parent/group/project labels, and matched or projected control banks.
The bundled inference dictionary illustrates the complete L1000 format.

## Static GRN archive

A pickle-free NPZ with `genes` (string vector), `train` and `validation`
(nonnegative finite cells x genes matrices, disjoint cell partitions).
Dyngen uses an identity source-to-TF route.
The experimental GRN benchmark (`--dataset beeline`) additionally requires `tf_genes`, COO `source_indices`, `tf_indices`, `values`,
scalar `ppi_scale`, and `prior_values` as a nonnegative TF-by-target matrix.
Prior inputs encode observable prior knowledge and exclude the evaluation reference network.
Keep the original training archive for inference; it reconstructs the model's graph buffers.

## Evaluation archive

`prediction`, `target`, `control`: queries x genes arrays. Optional `deg`: queries x genes
boolean masks. Optional `prediction_pca50`, `target_pca50`: queries x cells x common PCA coordinates.
Metadata rows must align with the arrays and include `task`, `time_h`, `parent_id`, `pert_id`.
Use separate scoring calls for separate contexts, methods and datasets.
