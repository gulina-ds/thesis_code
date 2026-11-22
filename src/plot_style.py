"""One plot style for all figures in the thesis."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = PROJECT_ROOT / 'figures'

BLUE = '#2a78d6'        # main colour (one series)
LIGHT_BLUE = '#cde2fb'  # fills
INK = '#0b0b0b'         # text and reference lines
GREY = '#52514e'        # secondary text

# Light-to-dark blue for counts, and red-grey-blue for values from -1 to +1
BLUES = LinearSegmentedColormap.from_list('blues', ['#cde2fb', '#6da7ec', '#2a78d6', '#184f95', '#0d366b'])
RED_GREY_BLUE = LinearSegmentedColormap.from_list('red_grey_blue', ['#e34948', '#f0efec', '#2a78d6'])


def use_thesis_style():
    """Set the Matplotlib style used for all figures."""
    plt.rcParams.update({
        'figure.dpi': 110,
        'font.size': 11,
        'axes.titlesize': 13,
        'axes.titleweight': 'bold',
        'axes.labelcolor': GREY,
        'axes.edgecolor': '#c3c2b7',
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': True,
        'axes.axisbelow': True,
        'grid.color': '#e1e0d9',
        'grid.linewidth': 0.8,
        'xtick.color': GREY,
        'ytick.color': GREY,
        'legend.frameon': False,
    })


def save_figure(fig, name):
    """Save a figure as PDF (for LaTeX) and PNG (for Word) in the figures folder."""
    FIG_DIR.mkdir(exist_ok=True)
    for ext in ['pdf', 'png']:
        fig.savefig(FIG_DIR / f'{name}.{ext}', dpi=300, bbox_inches='tight')
