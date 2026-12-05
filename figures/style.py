"""Shared display settings and colours for the main figures."""

from matplotlib.colors import LinearSegmentedColormap

INK, GREY, LIGHT, WHITE = '#242424', '#8a8985', '#d9d8d4', '#ffffff'
RED, BLUE, GREEN, PURPLE = '#b26d5d', '#106898', '#6b7d73', '#7b61a8'
SKY, GOLD, SLATE, MUTED_GREY = '#aed0ee', '#aa8534', '#6b798e', '#9aa0a6'
METHOD = {
    'Kairos': RED, 'ExPO': '#b1d5c8', 'CMonge': '#a9be7b', 'ChemCPA': '#ecb0c1',
    'PRnet': '#d4d3ca', 'STATE': SKY, 'PerturbNet': '#a9be7b', 'CPA': '#ecb0c1',
    'MLP': '#bdcbd2', 'LinearTime': '#ddbb99', 'Train Mean': '#bec2bc', 'Measured': BLUE,
    'scNODE': BLUE, 'MIOFlow': PURPLE,
}
SCORE_MARKS = {
    'Measured': ('o', METHOD['Measured']), 'Kairos': ('D', METHOD['Kairos']),
    'LinearTime': ('s', '#7c5b3e'), 'Train Mean': ('^', '#7a7a7a'),
}
LINEAGE = {
    'MCF7': '#4994c4', 'A549': '#ba5b49', 'VCaP': '#663d74',
    'A549-like': '#4182a4', 'THP-1-like': '#a76283', 'Both': '#ba5b49',
}
RESPONSE = {
    'MCF7': (SKY, '#4182a4'), 'A549': ('#f8c6b5', '#b15a43'),
    'VCaP': ('#bba1cb', '#422256'),
}
ARROW_GREY, INSET_GREY = '#c8c9c7', '#bdbcb8'
DIVERGING = LinearSegmentedColormap.from_list('signed', [BLUE, WHITE, RED])
SEQUENTIAL = LinearSegmentedColormap.from_list('ordered', ['#f7f6f2', '#b3c5d6', '#6f8faf'])

BASE_SIZE = 8
SMALL_SIZE = BASE_SIZE - 1
PAD_INCHES = .04
RC = {
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'],
    'font.size': BASE_SIZE, 'axes.titlesize': BASE_SIZE, 'axes.labelsize': BASE_SIZE,
    'xtick.labelsize': BASE_SIZE, 'ytick.labelsize': BASE_SIZE, 'legend.fontsize': BASE_SIZE,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 0.7, 'axes.labelcolor': INK, 'text.color': INK,
    'xtick.color': INK, 'ytick.color': INK,
    'figure.constrained_layout.w_pad': PAD_INCHES, 'figure.constrained_layout.h_pad': PAD_INCHES,
    'savefig.pad_inches': PAD_INCHES,
}


def panel_letter(ax, letter):
    """Place a bold panel letter above the upper-left corner."""
    return ax.annotate(letter, (0, 1), xycoords='axes fraction', xytext=(0, 2),
                       textcoords='offset points', weight='bold', fontsize=BASE_SIZE + 2,
                       ha='left', va='bottom')
