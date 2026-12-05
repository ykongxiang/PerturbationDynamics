# Preprocess public perturbation data

**These are full, filtered expression tables, not training-ready inputs.** The scripts do not
pick folds or visible times, fit a Parse-Epi gene panel, or compute training statistics. After
splitting, derive the fit-specific control centers, `b`, `q`, `valid`, `pairs`, `interval_weight`,
and descriptor scaling as described in [preprocessing notes](../docs/preprocessing.md). See
[the training dictionary schema](../docs/inputs.md).

Run from the repository root after obtaining the [public files](../docs/data.md). The
[download list](../docs/download_sources.csv) gives filenames and checksums. Use Python 3.10+
with NumPy and pandas; sci-Plex3 and Parse-Epi need SciPy, and L1000 needs h5py, RDKit and PyTorch.
Each script can be run independently. sci-Plex3 also needs the L1000 gene annotation.

The paper used **256-dimensional descriptors**. Defaults here are L1000 Morgan fingerprints
and Parse-Epi parent one-hot vectors. Both scripts accept an external `--descriptors` CSV keyed
by the `parent_id` used in the series CSV, followed by numeric vector columns. Supplying the
paper's 256-dimensional descriptors this way reproduces its input encoding.
Descriptor coverage does not change which observations are kept; unavailable vectors are missing.

## L1000

```sh
python preprocessing/l1000.py \
  --instinfo downloads/instinfo_beta.txt --geneinfo downloads/geneinfo_beta.txt \
  --compoundinfo downloads/compoundinfo_beta.txt \
  --treatment downloads/level3_beta_trt_cp_n1805898x12328.gctx \
  --control downloads/level3_beta_ctl_n188708x12328.gctx --output prepared/l1000
```

Keeps A549 and MCF7 at 10 µM and 6/24/48 h, with 978 landmarks, valid parent structures, and at least three passing wells per treated condition and per matched DMSO plate context.

In `A549.pt` and `MCF7.pt`, `treated_mean` and `matched_control_mean` follow `condition_row`
in the conditions CSV, `control_pool_means` follows `pool_row` in the control pools CSV, and
`descriptors` follows `series_row` in the series CSV. Well CSVs record the exact matches.
Read the arrays with `torch.load(..., weights_only=True)` or `kairos.data.load_data`.
The GCTX files are read in blocks; allow a few GB of RAM and minutes to tens of minutes per line.

## sci-Plex3

```sh
prefix=GSM4150378_sciPlex3_A549_MCF7_K562_screen
python preprocessing/sciplex.py \
  --counts "downloads/$prefix"_UMI.count.matrix.gz \
  --cell-annotations "downloads/$prefix"_cell.annotations.txt.gz \
  --gene-annotations "downloads/$prefix"_gene.annotations.txt.gz \
  --pdata downloads/GSM4150378_sciPlex3_pData.txt.gz \
  --geneinfo downloads/geneinfo_beta.txt --output prepared/sciplex
```

Keeps hash-QC-passing A549/MCF7 at 24 h, 10 µM treatments and exact-context vehicles, on the shared landmark axis; missing landmarks are marked as such.

`sciplex.npz` contains replicate-level means of per-cell human-library log-CP10K and their
matched deltas. Rows of `target`, `control` and `delta` follow the groups CSV; `control_mean`
follows the controls CSV. Columns follow the genes CSV and `landmark_mapped`. Use
`np.load(..., allow_pickle=False)`. The gzip is streamed once; allow several minutes and a few GB
of RAM. Cross-platform compound matching is downstream.

## Parse-Epi

```sh
python preprocessing/epi88.py --source downloads/parse_export.zip --output prepared/epi88
```

Keeps the Non Automated 2.5 µM screen at 6/24/32/48 h (88 entries, 85 parents) with at least 500 detected genes, at least 1,000 UMIs and at most 20% mitochondrial UMIs per cell.

Pass the ZIP or the extracted `Non Automated` directory containing `DGE.mtx.gz`,
`cell_metadata.csv.gz` and `all_genes.csv.gz`. The script computes whole-library log-CP10K;
by default it keeps the full gene axis so callers can fit their own 2,000-HVG panel.
`--gene-panel` only projects onto an externally selected list (one gene ID per line).
Load `expression/*.npz` with `scipy.sparse.load_npz`. The block manifest lists zero-based
row offsets into `epi88_cells.csv.gz`; use `pool` and `time_h` to assemble ragged populations
(including same-time `CONTROL` cells). Columns follow the genes CSV; NPY descriptor rows
follow the series CSV. The counts are streamed once; allow a few GB of RAM, about 15 GB of
output space for the full panel, and tens of minutes. Use a fresh output directory.
