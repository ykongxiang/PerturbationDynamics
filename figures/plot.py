"""Render one panel or the public panel inventory from the command line."""

import argparse
from importlib import import_module
from pathlib import Path

import matplotlib as mpl
from matplotlib import pyplot as plt

from .data import REQUIRED, load_panel, panel_index
from .style import RC, panel_letter


SIZES = {
    'fig1': {'b': (10, 4.5), 'c': (7, 3), 'd': (12, 3), 'g': (10, 3.6),
             'i': (6, 5.5), 'j': (8, 3.8)},
    'fig3': {'b': (7.6, 3.9), 'c': (8, 4.5), 'd': (11, 4.5),
             'e': (12, 7.5), 'f': (9.6, 6.4)},
    'fig4': {'b': (8, 4), 'c': (8, 4.5), 'd': (10, 4),
             'e': (10, 4.5), 'f': (9, 4.3), 'g': (8, 5.2), 'h': (10, 4), 'i': (11, 3.8)},
    'fig5': {'a': (10, 3.8), 'b': (8, 4.5), 'c': (10, 7), 'd': (8, 3.8), 'e': (11, 4.1), 'f': (7.8, 3.1), 'g': (7.8, 3.1)},
}


def plot_panel(figure, panel):
    """Build a Matplotlib figure for one indexed panel."""
    figure, panel = figure.lower(), panel.lower()
    if panel not in REQUIRED.get(figure, {}):
        raise ValueError(f'{figure}{panel}: no plotting renderer')
    data = load_panel(figure, panel)
    renderer = getattr(import_module(f'.{figure}', __package__), f'panel_{panel}')
    with mpl.rc_context(RC):
        fig, ax = plt.subplots(figsize=SIZES.get(figure, {}).get(panel, (6, 3.6)), layout='constrained')
        try:
            renderer(data, ax)
            panel_letter(ax, panel)
        except Exception:
            plt.close(fig)
            raise
    return fig


def main(argv=None):
    """Save one panel to a file, or save the entire inventory as PNGs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('figure', nargs='?')
    parser.add_argument('panel', nargs='?')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--all', action='store_true')
    parser.add_argument('--out-dir', type=Path)
    args = parser.parse_args(argv)
    if args.all:
        if args.figure or args.panel or args.out or not args.out_dir:
            parser.error('--all requires --out-dir and no single-panel arguments')
        args.out_dir.mkdir(parents=True, exist_ok=True)
        panels = [(row.figure.lower(), row.panel, args.out_dir / f'{row.figure.lower()}{row.panel}.png')
                  for row in panel_index().drop_duplicates(["figure", "panel"]).itertuples()
                  if row.panel in REQUIRED.get(row.figure.lower(), {})]
    else:
        if not (args.figure and args.panel and args.out) or args.out_dir:
            parser.error('specify FIGURE PANEL --out FILE, or --all --out-dir DIR')
        panels = [(args.figure, args.panel, args.out)]
    plt.switch_backend('Agg')
    for figure, panel, output in panels:
        try:
            fig = plot_panel(figure, panel)
        except ValueError as error:
            parser.error(str(error))
        try:
            with mpl.rc_context(RC):
                fig.savefig(output, dpi=180, bbox_inches='tight')
        finally:
            plt.close(fig)


if __name__ == '__main__':
    main()
