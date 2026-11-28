"""
Features structurelles calculées à la main (étape 3 du projet).

Chaque molécule est résumée par un vecteur de descripteurs issus du cours :
taille, degrés, coefficient de clustering, nombre cyclomatique, distances, et
composition chimique. C'est la baseline que les kernels et les GNN devront
battre, et c'est aussi la source des statistiques descriptives du notebook 01
(on ne calcule donc ces quantités qu'à un seul endroit).

`extract_features` renvoie un DataFrame avec des colonnes nommées : pratique
pour l'exploration et pour l'importance des features. Les modèles utilisent
`.to_numpy()`.
"""

from __future__ import annotations

from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# Colonnes structurelles, dans l'ordre. Les comptages d'atomes (n_C, n_N, ...)
# sont ajoutés ensuite, car ils dépendent du dataset.
STRUCTURAL_COLUMNS = [
    "n_nodes", "n_edges", "density",
    "deg_mean", "deg_max", "deg_std",
    "clustering_mean", "n_triangles",
    "n_components", "cyclomatic",
    "diameter_lcc", "avg_path_lcc",
]


def graph_features(g: nx.Graph, atom_symbols: list[str]) -> dict[str, float]:
    """Descripteurs d'une molécule.

    Les quantités de distance (diamètre, plus court chemin moyen) ne sont
    définies que sur un graphe connexe : on les calcule sur la plus grande
    composante connexe (LCC), comme indiqué dans ARCHITECTURE.md.
    """
    n = g.number_of_nodes()
    m = g.number_of_edges()
    degrees = np.array([d for _, d in g.degree()], dtype=float)
    components = list(nx.connected_components(g))

    # Plus grande composante connexe
    lcc = g.subgraph(max(components, key=len))
    if lcc.number_of_nodes() > 1:
        diameter = float(nx.diameter(lcc))
        avg_path = float(nx.average_shortest_path_length(lcc))
    else:
        # Molécule réduite à un atome : distances nulles par convention.
        diameter = 0.0
        avg_path = 0.0

    feats = {
        "n_nodes": float(n),
        "n_edges": float(m),
        "density": float(nx.density(g)),
        "deg_mean": float(degrees.mean()) if n else 0.0,
        "deg_max": float(degrees.max()) if n else 0.0,
        "deg_std": float(degrees.std()) if n else 0.0,
        "clustering_mean": float(nx.average_clustering(g)) if n else 0.0,
        "n_triangles": float(sum(nx.triangles(g).values()) // 3),
        "n_components": float(len(components)),
        # Nombre cyclomatique (nombre de cycles indépendants) : m - n + c.
        # Pour une molécule, c'est le nombre de cycles de sa structure.
        "cyclomatic": float(m - n + len(components)),
        "diameter_lcc": diameter,
        "avg_path_lcc": avg_path,
    }

    # Composition chimique : un comptage par type d'atome présent dans le dataset.
    counts = np.zeros(len(atom_symbols))
    for _, a in g.nodes(data="atom"):
        counts[a] += 1
    feats.update({f"n_{s}": float(c) for s, c in zip(atom_symbols, counts)})
    return feats


def feature_names(atom_symbols: list[str]) -> list[str]:
    """Noms des colonnes produites par `extract_features`."""
    return STRUCTURAL_COLUMNS + [f"n_{s}" for s in atom_symbols]


def extract_features(graphs: list[nx.Graph], atom_symbols: list[str]) -> pd.DataFrame:
    """Matrice de features, shape (n_graphes, n_features).

    L'ordre des lignes est celui des graphes, donc celui des étiquettes et des
    plis de validation croisée.
    """
    rows = [graph_features(g, atom_symbols) for g in graphs]
    return pd.DataFrame(rows, columns=feature_names(atom_symbols))


def load_or_compute(graphs: list[nx.Graph], atom_symbols: list[str],
                    dataset_name: str, cache_dir: Path = PROCESSED_DIR,
                    force: bool = False) -> tuple[pd.DataFrame, float]:
    """Idem `extract_features`, avec un cache sur disque.

    Renvoie `(features, temps_de_calcul_en_secondes)`.

    Le calcul prend une cinquantaine de secondes sur Mutagenicity : inutile
    de le refaire à chaque réexécution du notebook. Mais le temps renvoyé est
    toujours celui du **vrai calcul**, relu depuis le cache le cas échéant :
    le coût de préparation fait partie de la comparaison entre méthodes, et
    il serait malhonnête d'enregistrer le temps d'une lecture de fichier.

    Le cache est invalidé automatiquement s'il ne correspond plus au dataset.
    """
    import json
    import time

    path = cache_dir / f"handcrafted_{dataset_name}.npy"
    meta_path = path.with_suffix(".json")
    columns = feature_names(atom_symbols)

    if path.exists() and meta_path.exists() and not force:
        X = np.load(path)
        meta = json.loads(meta_path.read_text())
        if X.shape == (len(graphs), len(columns)):
            return pd.DataFrame(X, columns=columns), meta["compute_time_s"]
        print(f"Cache {path.name} obsolète ({X.shape}) : recalcul.")

    start = time.perf_counter()
    df = extract_features(graphs, atom_symbols)
    elapsed = time.perf_counter() - start

    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, df.to_numpy())
    meta_path.write_text(json.dumps(
        {"dataset": dataset_name, "shape": list(df.shape),
         "columns": columns, "compute_time_s": elapsed}, indent=2))
    return df, elapsed
