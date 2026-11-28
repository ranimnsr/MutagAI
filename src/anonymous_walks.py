"""
Anonymous walk embeddings (approche 3 du cours).

Une marche aléatoire ordinaire dépend des identifiants des nœuds : la marche
`A → B → C → B` n'est pas comparable à `X → Y → Z → Y` si l'on regarde les
noms. On les **anonymise** en remplaçant chaque nœud par son rang de première
visite : les deux marches deviennent toutes les deux `(1, 2, 3, 2)`.

L'intérêt est décisif pour une tâche au niveau graphe : le motif `1232` a le
même sens dans n'importe quelle molécule. La représentation est
**intrinsèquement canonique**, sans aucun alignement à faire entre molécules.
Une molécule est alors décrite par la distribution de probabilité de ses
anonymous walks.

Le nombre d'anonymous walks distincts de longueur `l` est le **nombre de Bell**
`B_l` : 2, 5, 15, 52, 203, 877, 4140 pour l = 2 à 8. Il explose, ce qui borne
en pratique les longueurs utilisables.
"""

from __future__ import annotations

import math
import time

import networkx as nx
import numpy as np


def walk_vocabulary(l: int) -> dict[tuple[int, ...], int]:
    """Tous les anonymous walks possibles de longueur `l` (soit l+1 nœuds).

    Une suite valide `(a_0, …, a_l)` vérifie trois contraintes :
    - `a_0 = 1` : le point de départ est toujours le premier nœud visité ;
    - `a_i ≠ a_{i-1}` : pas de boucle sur place (les molécules n'ont pas de
      self-loops) ;
    - une valeur nouvelle vaut exactement `max + 1` : les rangs de première
      visite se suivent sans trou.
    """
    sequences: list[tuple[int, ...]] = []

    def extend(seq: list[int], highest: int) -> None:
        if len(seq) == l + 1:
            sequences.append(tuple(seq))
            return
        for value in range(1, highest + 2):
            if value != seq[-1]:
                extend(seq + [value], max(highest, value))

    extend([1], 1)
    return {w: i for i, w in enumerate(sorted(sequences))}


def required_walks(l: int, eps: float = 0.1, delta: float = 0.05) -> int:
    """Nombre de marches à simuler, d'après la borne vue en cours.

        m = ⌈ (2 / ε²) · ( ln(2^η − 2) − ln δ ) ⌉

    où `η` est le nombre d'anonymous walks possibles de longueur `l`. Elle
    garantit que la distribution estimée s'écarte de la vraie de moins de `ε`
    (en norme L1) avec probabilité au moins `1 − δ`.

    Comme `η` croît comme un nombre de Bell, `m` croît lui aussi très vite :
    c'est la formule, et non le goût, qui impose de rester à des longueurs
    modestes.
    """
    eta = len(walk_vocabulary(l))
    return math.ceil(2 / eps ** 2 * (math.log(2 ** eta - 2) - math.log(delta)))


def _neighbor_table(g: nx.Graph) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Table de voisinage rectangulaire, pour tirer des voisins en masse.

    Renvoie `(neighbors, degrees, startable)` où `neighbors[u, j]` est le
    j-ième voisin de `u` (les lignes sont complétées par des zéros), et
    `startable` liste les nœuds de degré non nul — un atome isolé ne peut pas
    amorcer de marche.
    """
    nodes = sorted(g.nodes)
    index = {u: i for i, u in enumerate(nodes)}
    degrees = np.array([g.degree(u) for u in nodes], dtype=np.int64)
    width = max(1, int(degrees.max(initial=0)))

    neighbors = np.zeros((len(nodes), width), dtype=np.int64)
    for u in nodes:
        for j, v in enumerate(g.neighbors(u)):
            neighbors[index[u], j] = index[v]

    return neighbors, degrees, np.flatnonzero(degrees > 0)


def _anonymize(walks: np.ndarray) -> np.ndarray:
    """Convertit des marches en motifs anonymes, de façon vectorisée.

    `walks` a la forme `(m, l+1)` et contient des indices de nœuds. On renvoie
    un tableau de même forme contenant les rangs de première visite.

    Le calcul évite toute boucle Python sur les marches :
    1. `first[i, j]` = position de la première occurrence, dans la marche `i`,
       du nœud visité en position `j` ;
    2. un nœud est « nouveau » en position `j` si `first[i, j] == j` ;
    3. le rang cherché est le nombre de nœuds nouveaux apparus jusqu'à cette
       première occurrence, d'où un `cumsum`.
    """
    m, length = walks.shape
    same = walks[:, :, None] == walks[:, None, :]      # (m, l+1, l+1)
    first = same.argmax(axis=2)                        # première position égale
    is_new = first == np.arange(length)[None, :]
    rank_at_position = np.cumsum(is_new, axis=1)
    return np.take_along_axis(rank_at_position, first, axis=1)


def embed(graphs: list[nx.Graph], l: int = 5, m: int | None = None,
          seed: int = 42, eps: float = 0.1,
          delta: float = 0.05) -> tuple[np.ndarray, int, float]:
    """Distribution des anonymous walks de chaque graphe.

    Renvoie `(X, m, secondes)` où `X` a la forme `(n_graphes, B_l)` et où
    chaque ligne somme à 1. `m` est le nombre de marches effectivement
    simulé : s'il n'est pas fourni, il est déduit de la borne du cours.

    Un graphe sans aucune arête reçoit une ligne de zéros : aucune marche
    n'y est possible, et le classifieur verra que la molécule est atypique.
    """
    vocabulary = walk_vocabulary(l)
    if m is None:
        m = required_walks(l, eps, delta)

    # Encodage d'un motif en entier, pour retrouver son indice sans dict
    # dans la boucle : chaque rang tient sur un chiffre en base (l + 2).
    base = l + 2
    powers = base ** np.arange(l + 1)
    lookup = np.full(base ** (l + 1), -1, dtype=np.int64)
    for pattern, idx in vocabulary.items():
        lookup[int(np.dot(pattern, powers))] = idx

    X = np.zeros((len(graphs), len(vocabulary)), dtype=np.float64)
    rng = np.random.default_rng(seed)

    start = time.perf_counter()
    for i, g in enumerate(graphs):
        neighbors, degrees, startable = _neighbor_table(g)
        if startable.size == 0:          # molécule sans aucune liaison
            continue

        walks = np.empty((m, l + 1), dtype=np.int64)
        walks[:, 0] = rng.choice(startable, size=m)
        for step in range(1, l + 1):
            current = walks[:, step - 1]
            # Un voisin tiré uniformément parmi ceux du nœud courant
            pick = (rng.random(m) * degrees[current]).astype(np.int64)
            walks[:, step] = neighbors[current, pick]

        codes = _anonymize(walks) @ powers
        counts = np.bincount(lookup[codes], minlength=len(vocabulary))
        X[i] = counts / counts.sum()

    return X, m, time.perf_counter() - start
