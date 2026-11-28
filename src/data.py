"""
Chargement du dataset et conversion entre formats.

Principe : il n'y a qu'UNE seule source de vérité, le TUDataset de PyTorch
Geometric. Les formats NetworkX et GraKeL sont DÉRIVÉS de celui-ci, graphe par
graphe et dans le même ordre. Ainsi, l'indice i désigne toujours la même
molécule dans les trois formats, et les plis de validation croisée (qui sont
des listes d'indices) sont valables pour toutes les méthodes.

On n'utilise volontairement pas `grakel.datasets.fetch_dataset` : télécharger
le dataset une deuxième fois via GraKeL ne garantirait pas le même ordre des
graphes ni le même encodage des étiquettes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import networkx as nx
import numpy as np
from torch_geometric.datasets import TUDataset

# Racine du projet (le dossier qui contient src/), pour que les chemins
# fonctionnent quel que soit le dossier depuis lequel on lance le notebook.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"

SUPPORTED_DATASETS = ("MUTAG", "Mutagenicity")

# Correspondance indice -> symbole chimique, tirée des README officiels des
# datasets TU Dortmund. L'indice est la position du 1 dans le one-hot de `x`.
ATOM_SYMBOLS = {
    "MUTAG": ["C", "N", "O", "F", "I", "Cl", "Br"],
    "Mutagenicity": ["C", "O", "Cl", "H", "N", "F", "Br", "S", "P", "I",
                     "Na", "K", "Li", "Ca"],
}
BOND_TYPES = {
    "MUTAG": ["aromatic", "single", "double", "triple"],
    # Mutagenicity est en forme de Kekulé : pas de type « aromatique ».
    "Mutagenicity": ["single", "double", "triple"],
}
# Étiquette d'origine de la classe « mutagène » dans chaque dataset.
MUTAGEN_LABEL = {"MUTAG": 1, "Mutagenicity": 0}


@dataclass
class MolecularDataset:
    """Les mêmes molécules, dans le même ordre, sous les trois formats."""

    name: str
    pyg: TUDataset                    # pour les GNN
    nx_graphs: list[nx.Graph]         # pour les features à la main et les walks
    y: np.ndarray                     # étiquettes, shape (n_graphes,)
    atom_symbols: list[str]
    bond_types: list[str]
    # Position de chaque molécule dans le dataset d'origine. Utile après un
    # filtrage, pour retrouver une molécule dans le notebook d'exploration.
    original_indices: np.ndarray | None = None
    _grakel_cache: list | None = field(default=None, repr=False)

    def __len__(self) -> int:
        return len(self.y)

    @property
    def grakel_graphs(self) -> list:
        """Format GraKeL, construit à la demande (import de grakel coûteux)."""
        if self._grakel_cache is None:
            self._grakel_cache = to_grakel(self.nx_graphs)
        return self._grakel_cache


# ---------------------------------------------------------------------------
# Conversions
# ---------------------------------------------------------------------------

def pyg_to_networkx(data) -> nx.Graph:
    """Convertit un objet `torch_geometric.data.Data` en graphe NetworkX.

    Chaque nœud porte l'attribut `atom` (indice du type d'atome) et chaque
    arête l'attribut `bond` (indice du type de liaison). Les atomes isolés
    sont conservés : ils comptent dans la taille de la molécule.
    """
    num_nodes = data.num_nodes
    atom = data.x.argmax(dim=1).tolist()

    g = nx.Graph()
    # On ajoute explicitement tous les nœuds, y compris ceux sans liaison.
    g.add_nodes_from((i, {"atom": atom[i]}) for i in range(num_nodes))

    edge_index = data.edge_index.t().tolist()
    if data.edge_attr is not None:
        bond = data.edge_attr.argmax(dim=1).tolist()
    else:
        bond = [0] * len(edge_index)

    # PyG stocke chaque liaison dans les deux sens ; nx.Graph les fusionne.
    for (u, v), b in zip(edge_index, bond):
        g.add_edge(u, v, bond=b)
    return g


def to_grakel(nx_graphs: list[nx.Graph]) -> list:
    """Convertit des graphes NetworkX en objets `grakel.Graph`.

    Les étiquettes de nœuds (type d'atome) sont celles qu'utilisent les
    kernels WL et Graphlet comme couleur initiale. On construit le graphe à
    partir d'un dictionnaire d'adjacence contenant TOUS les nœuds, sinon
    GraKeL perdrait les atomes isolés.
    """
    from grakel import Graph  # import local : grakel n'est utile qu'ici

    graphs = []
    for g in nx_graphs:
        adjacency = {u: list(g.neighbors(u)) for u in g.nodes}
        node_labels = {u: g.nodes[u]["atom"] for u in g.nodes}
        edge_labels = {}
        for u, v, d in g.edges(data=True):
            # GraKeL attend une étiquette pour chaque sens de l'arête.
            edge_labels[(u, v)] = d["bond"]
            edge_labels[(v, u)] = d["bond"]
        graphs.append(Graph(adjacency, node_labels=node_labels,
                            edge_labels=edge_labels))
    return graphs


# ---------------------------------------------------------------------------
# Point d'entrée
# ---------------------------------------------------------------------------

def load_dataset(name: str = "MUTAG", root: str | Path = RAW_DIR,
                 connected_only: bool = False) -> MolecularDataset:
    """Charge le dataset et renvoie ses trois formats alignés.

    Le téléchargement n'a lieu qu'au premier appel ; ensuite PyG relit le
    cache dans `data/raw/<name>/`.

    `connected_only=True` ne conserve que les molécules formant **une seule
    composante connexe**. Mutagenicity contient 6,8 % de molécules
    fragmentées (sels, complexes, et 38 entrées dont la liste de liaisons a
    été tronquée à la source — voir le notebook 01). Les écarter donne un
    dataset homogène où le diamètre et le plus court chemin moyen sont
    définis sur le graphe entier, et où un GNN peut propager l'information
    entre deux atomes quelconques.

    Le dataset filtré porte le nom `<name>-connected` : plis, caches et
    lignes de résultats sont ainsi stockés séparément, et les deux variantes
    ne peuvent pas être confondues.
    """
    if name not in SUPPORTED_DATASETS:
        raise ValueError(f"Dataset inconnu : {name}. Choix : {SUPPORTED_DATASETS}")

    pyg = TUDataset(root=str(root), name=name)

    # Harmonisation des étiquettes : on veut 1 = mutagène pour les deux
    # datasets. MUTAG respecte déjà cette convention, mais pas Mutagenicity
    # (README TU : 0 = mutagen, 1 = nonmutagen ; 2 401 mutagènes, comme dans
    # Kazius et al. 2005). On inverse donc les étiquettes stockées, ce qui
    # garde PyG, NetworkX et `y` cohérents.
    if MUTAGEN_LABEL[name] == 0:
        pyg._data.y = 1 - pyg._data.y

    nx_graphs = [pyg_to_networkx(d) for d in pyg]
    y = pyg.y.numpy().astype(int)  # pyg.y concatène les étiquettes dans l'ordre
    kept = np.arange(len(nx_graphs))

    if connected_only:
        kept = np.array([i for i, g in enumerate(nx_graphs)
                         if nx.is_connected(g)], dtype=int)
        pyg = pyg[kept.tolist()]
        nx_graphs = [nx_graphs[i] for i in kept]
        y = y[kept]
        name = f"{name}-connected"

    ds = MolecularDataset(
        name=name,
        pyg=pyg,
        nx_graphs=nx_graphs,
        y=y,
        atom_symbols=ATOM_SYMBOLS[name.removesuffix("-connected")],
        bond_types=BOND_TYPES[name.removesuffix("-connected")],
        original_indices=kept,
    )
    check_alignment(ds)
    return ds


def check_alignment(ds: MolecularDataset, check_grakel: bool = False) -> None:
    """Vérifie que les formats décrivent bien les mêmes molécules, dans le
    même ordre : même nombre d'atomes, de liaisons, même étiquette.

    Lève une AssertionError au premier écart. `check_grakel=True` vérifie
    aussi le format GraKeL (plus lent, car il le construit).
    """
    assert len(ds.pyg) == len(ds.nx_graphs) == len(ds.y)
    assert len(ds.atom_symbols) == ds.pyg.num_node_features, (
        f"{len(ds.atom_symbols)} symboles pour {ds.pyg.num_node_features} features de nœuds"
    )

    for i, (data, g) in enumerate(zip(ds.pyg, ds.nx_graphs)):
        assert g.number_of_nodes() == data.num_nodes, f"graphe {i} : nœuds"
        # PyG compte chaque arête non orientée deux fois.
        assert 2 * g.number_of_edges() == data.num_edges, f"graphe {i} : arêtes"
        assert int(data.y) == ds.y[i], f"graphe {i} : étiquette"

    if check_grakel:
        for i, (gk, g) in enumerate(zip(ds.grakel_graphs, ds.nx_graphs)):
            labels = gk.get_labels(purpose="dictionary")
            assert len(labels) == g.number_of_nodes(), f"graphe {i} : GraKeL nœuds"
            assert all(labels[u] == g.nodes[u]["atom"] for u in g.nodes), (
                f"graphe {i} : GraKeL étiquettes"
            )
