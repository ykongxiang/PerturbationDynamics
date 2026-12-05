# Data sources

| Dataset | Source | Used |
| --- | --- | --- |
| L1000 | [CLUE LINCS2020](https://clue.io/data/CMap2020), Level 3 beta | MCF7 and A549, 978 landmark genes |
| Parse-Epi | [Parse Evercode WT Mega 384 drug screen](https://www.parsebiosciences.com/datasets/high-throughput-single-cell-profiling-of-a-drug-screen-with-evercode-wt-mega-384/) | Non Automated branch; 88 drug entries, 85 parents; 6, 24, 32 and 48 h |
| sci-Plex3 | GEO [GSM4150378](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4150378), series GSE139944 | A549, MCF7 and K562 screen |
| Experimental GRN benchmark | [Benchmark data v3](https://doi.org/10.5281/zenodo.3701939), curated by BEELINE | Seven expression datasets and ChIP-seq reference networks |

[download_sources.csv](download_sources.csv) lists the exact L1000 and sci-Plex3 files with URLs, sizes and SHA256 checksums. The compact L1000 example in `demo/` is derived from the L1000 data.

The [Zenodo deposit](https://doi.org/10.5281/zenodo.24551371) holds the processed dyngen-KO simulations (nine systems, 500 genes), the dyngen-static simulations (30 networks, 100 genes) and the seven experimental GRN datasets, with their reference networks; see its `LICENSE.md`.

The MIT license covers the code. Original data keep their own licenses.
