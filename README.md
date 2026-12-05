<h1 align="center">Kairos</h1>

<p align="center"><b>Forecasting cell populations after a perturbation, at times that were never measured.</b></p>

<p align="center"><a href="https://ykongxiang.github.io/KairosWeb/"><b>▶&nbsp; Explore Kairos on the interactive website</b></a><br><sub>conditioned landscapes · animated forecasts of unseen populations · method walk-through</sub></p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="https://doi.org/10.5281/zenodo.24551371">Benchmark data</a> ·
  <a href="#figures">Figures</a>
</p>

<p align="center"><img src="docs/img/kairos-l1000-forward.png" alt="L1000 hold-out design and forward-looking readout: Kairos leads the strongest published predictor in all four metrics." width="900"></p>

<p align="center"><sub><b>Held-out prediction on LINCS L1000.</b> Kairos forecasts responses of unseen compounds at an unseen time without target-time measurements, ahead of the strongest published predictor by +59% (ΔPCC), +38% (MSE), +69% (DEG ΔPCC) and +30% (DEG MSE). Manuscript Fig. 3a,b.</sub></p>

Code for *Learning cellular perturbation responses as conditional dynamics*.

## Overview

<table>
<tr>
<td width="36%" valign="top"><img src="docs/img/kairos-framework.png" alt="Kairos framework: an untreated and a perturbation-conditioned field advance the same start state; the gap at the query time is the response." width="100%"></td>
<td valign="top">

Kairos learns from gene-expression snapshots how each perturbation reshapes a vector field over cell states, and forecasts treated and untreated populations at the same target time. Their difference is the predicted response.

- **Conditioned dynamics:** one model gives the untreated (*p* = 0) and perturbed (*p* ≠ 0) fields.
- **Signed gene interactions:** a learned, directed interaction matrix couples the dynamics and is scored against regulatory networks.
- **Two readouts:** the forward-looking readout predicts absolute treated states from visible times alone; the response readout also replaces the predicted control mean with the measured target-time control mean.
- **Kairos-GRN:** a companion model for signed network inference.
- **Evaluation:** bulk (LINCS L1000) and single-cell (Parse-Epi, dyngen-KO) hold-outs of perturbations and of time, plus recovery of simulated and experimental regulatory networks.

<sub>Manuscript Fig. 2a.</sub>

</td>
</tr>
</table>

## Installation

```sh
git clone https://github.com/ykongxiang/PerturbationDynamics.git
cd PerturbationDynamics
python -m venv .venv && source .venv/bin/activate
python -m pip install -e '.[test,demo]'
```

Python 3.10 or newer. Kairos uses PyTorch, NumPy, SciPy, pandas and scikit-learn; the `demo` extra adds Matplotlib and Jupyter, the `test` extra adds pytest. CPU execution is supported, and training accepts `--device cuda` with a compatible PyTorch build. [requirements-tested.txt](requirements-tested.txt) records the tested Python 3.12 CPU environment.

## Quick start

```sh
python scripts/train.py demo/l1000_a549_demo_train.pt runs/dynamics.pt --seed 0 --device cpu
python scripts/predict.py demo/l1000_a549_demo_inference.pt runs/dynamics.pt runs/predictions.npz
```

The example trains from scratch on a 64-gene LINCS L1000 A549 subset with visible 6 h and 24 h measurements, and predicts six 48 h queries. Queries carry drug descriptors and context labels only. The [training notebook](notebooks/01_train_and_predict.ipynb) walks through the same steps; `python -m pytest -q` checks the installation.

## Data

The [Kairos benchmark data](https://doi.org/10.5281/zenodo.24551371) on Zenodo contain:

- **dyngen-KO:** nine simulated knockout systems with expression, controls, perturbation targets and signed reference networks (`dyngen_perturbation/`).
- **dyngen-static:** 30 simulated static GRN datasets with signed reference networks (`dyngen_grn/`).
- **Experimental GRN benchmark:** seven processed scRNA-seq datasets curated by BEELINE (hESC, hHep, mDC, mESC, mHSC-E, mHSC-GM, mHSC-L) with their ChIP-seq reference networks (`experimental_grn/`).

Download `kairos-data.zip` and extract it anywhere; its `README.md` describes array schemas, units and gene alignment. The three perturbation-response datasets come from their original sources:

| Dataset | Original source | Data used |
| --- | --- | --- |
| LINCS L1000 | [LINCS2020 / CLUE](https://clue.io/data/CMap2020) | Level 3 expression, 978 landmark genes |
| Parse-Epi | [Parse Biosciences, Evercode WT Mega 384 drug screen](https://www.parsebiosciences.com/datasets/high-throughput-single-cell-profiling-of-a-drug-screen-with-evercode-wt-mega-384/) | Non Automated branch, 6, 24, 32 and 48 h |
| sci-Plex3 | [GEO GSE139944](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE139944), sample [GSM4150378](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4150378) | Cross-platform single-cell drug response |

[download_sources.csv](docs/download_sources.csv) lists exact files with URLs, sizes and SHA256 checksums; [docs/data.md](docs/data.md) has the details.

## Using your own data

1. **Preprocess.** [`preprocessing/`](preprocessing/README.md) turns the original L1000, Parse-Epi and sci-Plex3 downloads into filtered expression tables (`preprocessing/l1000.py`, `epi88.py`, `sciplex.py`).
2. **Build inputs.** Choose folds and visible times, then assemble the training and inference dictionaries following the [input formats](docs/inputs.md) and [preprocessing notes](docs/preprocessing.md). The bundled `demo/` files are a complete template. The paper used 256-dimensional perturbation descriptors; pass them with `--descriptors`, or use the built-in Morgan fingerprints (L1000) and parent one-hot vectors (Parse-Epi).
3. **Train and predict.** `scripts/train.py` and `scripts/predict.py`, as in the quick start. Defaults: 900 Adam updates, learning rate 0.001, 32 particles, RK4 integration.
4. **Score.** `python scripts/score.py evaluation.npz query_metadata.csv runs/query_scores.csv` computes ΔPCC, MSE, DEG metrics, MMD² and Energy-U for aligned predictions and targets.

For network inference with Kairos-GRN:

```sh
python scripts/train_grn.py data/grn.npz runs/grn.pt --dataset dyngen --seed 0 --device cpu
python scripts/infer_grn.py data/grn.npz runs/grn.pt runs/network.npz
```

`--dataset beeline` selects the experimental GRN benchmark, which also takes the TF/PPI route and prior arrays described in [input formats](docs/inputs.md). The exported `adjacency[i, j]` is the signed score from source gene `i` to target gene `j`. The reference methods (Train Mean, LinearTime, control projection) and aggregation helpers are described in [docs/reproduction.md](docs/reproduction.md).

Identifiers in code and command lines: Parse-Epi is `epi88`, and the experimental GRN benchmark is `beeline`.

## Figures

[Source Data](results/source_data/README.md) and a [panel index](results/source_data/panel_index.csv) provide scientific tables for all 34 indexed panels: 39 compact CSV tables and four Excel workbooks with panel sheets. The plotting code covers 32 panels. Fig. 3a and Fig. 4a are manuscript schematics.

| Module | Panels | Notebook |
| --- | --- | --- |
| [figures/fig1.py](figures/fig1.py) | Fig. 1b–j | [Fig. 1](notebooks/02_plot_fig1.ipynb) |
| [figures/fig3.py](figures/fig3.py) | Fig. 3b–i | [Fig. 3b–i](notebooks/03_plot_fig3.ipynb) |
| [figures/fig4.py](figures/fig4.py) | Fig. 4b–i | [Fig. 4b–i](notebooks/04_plot_fig4.ipynb) |
| [figures/fig5.py](figures/fig5.py) | Fig. 5a–g | [Fig. 5](notebooks/05_plot_fig5.ipynb) |

```sh
python -m figures.plot fig3 c --out runs/fig3c.png
python -m figures.plot --all --out-dir runs/panels
```

Each notebook contains one editable cell and a saved high-resolution image per panel. See the [figure guide](figures/README.md) for usage.

## Repository contents

| Path | Contents |
| --- | --- |
| `kairos/` | Dynamics and GRN models, training, readouts, control projection, reference methods, scoring |
| `scripts/` | Training, prediction, GRN training and inference, scoring |
| `preprocessing/` | Conversion of original public data into filtered tables |
| `demo/` | Training and inference dictionaries for the compact L1000 example |
| `notebooks/` | Training/prediction and plotting notebooks |
| `figures/` | Main-figure panel plotting code |
| `results/source_data/` | Scientific panel tables, Excel workbooks and panel index |
| `docs/` | Input formats, preprocessing, reproduction, data sources |
| `tests/` | Implementation and input-validation tests |

## License

Code is under the [MIT License](LICENSE). The Zenodo deposit is CC BY-NC 4.0, and original datasets keep their own terms.
