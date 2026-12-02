import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

NAVY, TEAL, BLUE, AMBER, RED, GRAY = '#1B365D', '#007C89', '#3B82F6', '#D97706', '#B91C1C', '#64748B'
GRID, INK, GREEN = '#E2E8F0', '#172940', '#0F766E'
mpl.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 7, 'mathtext.fontset': 'dejavusans',
    'axes.labelsize': 8, 'axes.titlesize': 8, 'axes.titleweight': 'bold',
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': GRAY, 'axes.linewidth': .65, 'axes.labelcolor': INK,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'xtick.color': INK, 'ytick.color': INK,
    'text.color': INK, 'legend.fontsize': 7, 'legend.frameon': False,
    'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 600,
})
WIDTH_CM = 17.1
SIZES = dict(fig1_hero=13.8, fig2_fusion_mechanism=8.8,
             fig3_decoupling_dualaxis=9.6, fig4_selective_ir_pareto=8.2,
             fig5_external_stress=8.6, figS1_functional_groups=11.5)

def canvas(name):
    return plt.figure(figsize=(WIDTH_CM/2.54, SIZES[name]/2.54))

def panel(fig, x, y, letter, title):
    fig.text(x, y, f'({letter})', fontsize=9, weight='bold', va='top')
    fig.text(x + .045, y, title, fontsize=8, weight='bold', va='top')

def grid(ax, axis='y'):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=GRID, linewidth=.5)

def save(fig, output, name, *, author=''):
    fig.canvas.draw()
    for suffix in ('pdf', 'png'):
        path = Path(output) / f'{name}.{suffix}'
        meta = {'Author': author, 'Creator': 'Matplotlib'} if suffix == 'pdf' else {'Software': 'Matplotlib'}
        fig.savefig(path, metadata=meta)
    plt.close(fig)

