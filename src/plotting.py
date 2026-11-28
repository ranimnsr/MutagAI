"""
Conventions graphiques communes à tous les notebooks.

Toutes les figures du projet utilisent la même palette et le même style, et
sont exportées au même endroit avec la même résolution. Centraliser cela ici
évite de recopier dix lignes de `rcParams` dans chaque notebook.

Palette : les couleurs catégorielles sont celles d'une palette de référence
validée pour le daltonisme (écart CVD suffisant entre les slots voisins). On
utilise les deux premiers slots pour les deux classes, et jamais plus de trois
slots sur une même figure.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"

# --- Palette -------------------------------------------------------------
SURFACE = "#fcfcfb"      # fond des figures
INK = "#0b0b0b"          # texte principal
INK_SECONDARY = "#52514e"
MUTED = "#898781"        # axes et étiquettes
GRID = "#e1e0d9"         # grille très discrète
BASELINE = "#c3c2b7"

# Slots catégoriels, à assigner dans cet ordre (jamais en cycle).
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
          "#e87ba4", "#008300", "#6250d6", "#e34948"]

# Les deux classes du problème. 1 = mutagène (cf. src/data.py).
CLASS_NAMES = {0: "Non mutagène", 1: "Mutagène"}
CLASS_COLORS = {0: SERIES[0], 1: SERIES[1]}

# Couleurs des atomes pour le dessin des molécules. On suit la convention
# CPK de la chimie (C gris, N bleu, O rouge, Cl vert...) : c'est ce qu'attend
# un lecteur du domaine. Chaque atome porte en plus son symbole écrit, donc
# l'information n'est jamais portée par la couleur seule.
ATOM_COLORS = {
    "C": "#52514e", "H": "#f0efec", "N": "#2a78d6", "O": "#d03b3b",
    "S": "#eda100", "P": "#eb6834", "F": "#1baf7a", "Cl": "#008300",
    "Br": "#8b2f1a", "I": "#6250d6",
    "Na": "#e87ba4", "K": "#e87ba4", "Li": "#e87ba4", "Ca": "#c86aa0",
}


def setup_style() -> None:
    """Applique le style du projet. À appeler une fois par notebook."""
    mpl.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "sans-serif"],
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "axes.labelsize": 9,
        "axes.labelcolor": INK_SECONDARY,
        "text.color": INK,
        # Axes discrets : on garde le bas et la gauche, on retire le cadre.
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": BASELINE,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK_SECONDARY,
        "ytick.labelcolor": INK_SECONDARY,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "lines.linewidth": 2.0,
        "lines.markersize": 8,
    })


def save_fig(fig, name: str, directory: Path = FIGURES_DIR) -> Path:
    """Exporte une figure en PNG dans results/figures/ et renvoie son chemin."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (name if name.endswith(".png") else f"{name}.png")
    fig.savefig(path)
    return path


def class_legend(ax, **kwargs):
    """Légende « Non mutagène / Mutagène » avec les couleurs du projet."""
    handles = [plt.Line2D([], [], marker="s", linestyle="none", markersize=8,
                          color=CLASS_COLORS[c], label=CLASS_NAMES[c])
               for c in (0, 1)]
    return ax.legend(handles=handles, **kwargs)
