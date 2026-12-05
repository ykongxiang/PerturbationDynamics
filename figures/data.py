"""Load scientific tables independently of figure layout and styling."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INDEX = Path('results/source_data/panel_index.csv')
REQUIRED = {'fig1':dict.fromkeys('bcdefghij'), 'fig3':dict.fromkeys('bcdefghi'),
            'fig4':dict.fromkeys('bcdefghi'), 'fig5':dict.fromkeys('abcdefg')}


def _require(data, columns, label):
    for column in columns:
        if column not in data.columns:
            raise ValueError(f'{label}: missing column {column!r}')


def panel_index(root=ROOT):
    index = pd.read_csv(Path(root) / INDEX)
    _require(index, ('figure','panel','table','source_data','workbook','sheet','rows'), INDEX.name)
    if index.duplicated(['figure','panel','table']).any():
        raise ValueError('panel_index.csv: duplicate table entry')
    return index


def load_table(figure, panel, table='values', *, root=ROOT, required=()):
    """Read a single compact scientific table, without deriving any plot marks."""
    figure, panel = figure.lower(), panel.lower()
    index = panel_index(root)
    hit = index[index.figure.str.lower().eq(figure) & index.panel.eq(panel) & index.table.eq(table)]
    if len(hit) != 1:
        raise ValueError(f'{figure}{panel}/{table}: expected one table entry, found {len(hit)}')
    entry = hit.iloc[0]
    data = pd.read_csv(Path(root) / entry.source_data, float_precision='round_trip')
    if len(data) != entry.rows:
        raise ValueError(f'{figure}{panel}/{table}: table row count differs from index')
    if data.empty or data.isna().all().any():
        raise ValueError(f'{figure}{panel}/{table}: empty table or entirely empty column')
    _require(data, [required] if isinstance(required,str) else required, f'{figure}{panel}')
    return data


def load_panel(figure, panel, *, root=ROOT, required=()):
    """Load all tables for a panel. `table` identifies components in mixed panels.

    Use load_table for a single rectangular table suitable for a spreadsheet.
    Renderers derive positions, labels, summaries and density fields in memory.
    """
    figure, panel = figure.lower(), panel.lower()
    index = panel_index(root)
    entries = index[index.figure.str.lower().eq(figure) & index.panel.eq(panel)]
    if entries.empty:
        raise ValueError(f'{figure}{panel}: no Source Data tables')
    frames = [load_table(figure,panel,row.table,root=root).assign(table=row.table)
              for row in entries.itertuples()]
    data = pd.concat(frames,ignore_index=True)
    _require(data, [required] if isinstance(required,str) else required, f'{figure}{panel}')
    return data
