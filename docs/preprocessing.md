# From processed tables to model inputs

The [preprocessing scripts](../preprocessing/README.md) export filtered, normalized full tables,
**not training-ready inputs**. Choose the folds and visible times first, then build a dictionary
using the [input schema](inputs.md). Keep assessment expression out of every fitted statistic.

- **Parse-Epi panel:** Fit Seurat-style dispersion on visible fit cells after whole-library
  log-CP10K. Use `scanpy.pp.highly_variable_genes(flavor='seurat', n_top_genes=None)`;
  rank finite `dispersions_norm` among non-mitochondrial genes detected in at least 20 fit
  cells. Take 2,000, breaking ties and returning columns in source order. Project cells onto
  this panel before computing means or assembling ragged treatment and control pools.
- **Axes and centers:** Build `visible` and `valid` from the selected times and available
  fit observations. Pivot L1000 condition means and their exact matched controls; use
  same-time fit DMSO means as Parse-Epi centers. Build control banks and any control intervals
  from the selected observations only. Baseline `b` is the mean of time-specific control
  means, with equal weight per time; the clock origin is 6 h for L1000 and Parse-Epi.
- **Scale and pairs:** `q` is the mean squared treated-minus-control condition response
  across valid fit observations and genes, floored at `1e-4`. For each adjacent visible
  interval, `pairs` indexes series observed at both ends. For interval `j`, let `d_j` be
  the mean squared difference between its endpoint treated means over those series and
  genes. Set `interval_weight` proportional to `1 / max(d_j, 0.01 * mean(d), 1e-8)` and
  normalize the weights to mean one. The sampler requires nonempty pairs in each interval.
- **Descriptors:** Compute the feature mean and standard deviation across fit series only,
  floor the deviation at `1e-6`, and use the same scaling for query descriptors. Chemical
  `masks` are ones across the chosen gene axis.
