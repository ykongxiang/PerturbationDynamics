# Main-figure plotting

Open the notebook for [Fig. 1](../notebooks/02_plot_fig1.ipynb), [Fig. 3b–i](../notebooks/03_plot_fig3.ipynb), [Fig. 4b–i](../notebooks/04_plot_fig4.ipynb), [Fig. 5](../notebooks/05_plot_fig5.ipynb).
Each cell draws one independent panel from the supplied Source Data and displays a high-resolution image. Run all cells after installing the repository's `demo` extra.

```sh
python -m pip install -e '.[demo]'
python -m figures.plot fig3 c --out c.png
python -m figures.plot --all --out-dir panels
```

To draw a panel on your own axes, pass `figures.data.load_panel('fig3', 'c')` and an axes object to `figures.fig3.panel_c`.

`load_panel` returns scientific values and identifiers. Each renderer derives its own display coordinates, marks, rounded labels and routine summaries. To inspect a single table without joining different observation types:

```python
from figures.data import load_table
expression = load_table('fig3', 'd', 'expression')
coordinates = load_table('fig4', 'd')
```

Fig. 4d reconstructs density fields and contours from the supplied cell coordinates; it requires no image assets or PCA fitting. [The Source Data guide](../results/source_data/README.md) defines the fields, units and missing values.
