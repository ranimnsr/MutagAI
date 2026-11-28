"""
Graph kernels : Graphlet et Weisfeiler-Lehman, via GraKeL.

Un graph kernel associe à chaque paire de graphes une mesure de similarité
`k(G, G')`. L'ensemble de ces valeurs forme la **matrice de Gram**, que l'on
passe ensuite à un SVM avec `kernel="precomputed"`. L'intérêt par rapport aux
features à la main : on ne décide plus à la main de ce qui compte, on compare
directement des sous-structures.

Les deux kernels du cours :

- **Graphlet** : représente un graphe par la distribution de ses petits
  sous-graphes induits (les *graphlets*) de taille k. L'énumération exhaustive
  coûte O(n^k) ; on échantillonne donc un nombre fixe de sous-graphes.
- **Weisfeiler-Lehman** : applique h tours de *color refinement*. À chaque
  tour, la couleur d'un atome devient un hachage de sa couleur et de celles de
  ses voisins. Un graphe est décrit par son histogramme de couleurs sur tous
  les tours — un « bag of colors ». Le coût est linéaire en le nombre
  d'arêtes, d'où un kernel beaucoup plus rapide.
"""

from __future__ import annotations

import time

import numpy as np


def make_kernel(name: str, normalize: bool = True, **params):
    """Construit un objet kernel GraKeL.

    `normalize=True` applique k(G,G') / sqrt(k(G,G) · k(G',G')), l'équivalent
    d'un cosinus. C'est indispensable ici : les molécules vont de 4 à 417
    atomes, et sans normalisation les grosses molécules auraient
    mécaniquement les similarités les plus élevées, quelle que soit leur
    structure.
    """
    from grakel.kernels import (GraphletSampling, ShortestPath, VertexHistogram,
                                WeisfeilerLehman)

    if name == "wl":
        # h = n_iter tours de raffinement. Le kernel de base compte les
        # couleurs de nœuds (VertexHistogram) : c'est le « bag of colors ».
        return WeisfeilerLehman(n_iter=params.pop("h", 3),
                                base_graph_kernel=VertexHistogram,
                                normalize=normalize, **params)
    if name == "graphlet":
        # `sampling` évite l'énumération exhaustive en O(n^k).
        n_samples = params.pop("n_samples", 500)
        return GraphletSampling(k=params.pop("k", 4),
                                sampling={"n_samples": n_samples},
                                normalize=normalize, **params)
    if name == "shortest_path":
        return ShortestPath(normalize=normalize, **params)
    raise ValueError(f"Kernel inconnu : {name}")


def compute_gram(graphs, name: str, normalize: bool = True,
                 **params) -> tuple[np.ndarray, float]:
    """Matrice de Gram de tous les graphes, et le temps de calcul.

    Renvoie une matrice `(n_graphes, n_graphes)` et les secondes écoulées.
    Le temps fait partie des résultats : comparer le coût des kernels est
    l'un des objectifs du notebook 03.

    ⚠️ La matrice est calculée sur **l'ensemble** des graphes d'un coup, test
    compris. C'est la pratique standard de la littérature sur les graph
    kernels, et aucune étiquette n'intervient — mais le vocabulaire de
    couleurs du WL est bien construit en voyant les graphes de test. Le
    notebook 03 quantifie l'effet de cette transduction en recalculant le
    kernel sur le train seul.
    """
    kernel = make_kernel(name, normalize=normalize, **params)
    start = time.perf_counter()
    K = kernel.fit_transform(graphs)
    return np.asarray(K), time.perf_counter() - start


def fit_kernel(train_graphs, name: str, normalize: bool = True,
               **params) -> tuple[object, np.ndarray, float]:
    """Ajuste un kernel sur les seuls graphes d'entraînement et le **renvoie**.

    Contrairement à `compute_gram_inductive`, qui transforme tout le dataset
    d'un coup, on garde ici l'objet kernel ajusté. Cela permet de traiter une
    molécule isolée plus tard — c'est ce dont l'interface a besoin pour faire
    une vraie prédiction à la demande :

        kernel, K_train, _ = fit_kernel(train_graphs, "wl", h=3)
        ligne = kernel.transform([molecule])      # (1, n_train)

    Renvoie `(kernel, K_train, secondes)`.
    """
    kernel = make_kernel(name, normalize=normalize, **params)
    start = time.perf_counter()
    K_train = np.asarray(kernel.fit_transform(train_graphs))
    return kernel, K_train, time.perf_counter() - start


def compute_gram_inductive(graphs, train_idx, name: str, normalize: bool = True,
                           **params) -> tuple[np.ndarray, np.ndarray, float]:
    """Variante strictement inductive : le kernel n'est **ajusté que sur le
    train**, puis appliqué aux autres graphes.

    Renvoie `(K_train, K_autres, secondes)` où `K_train` est de forme
    `(n_train, n_train)` et `K_autres` de forme `(n_graphes, n_train)` : pour
    chaque graphe du dataset, sa similarité aux graphes d'entraînement.

    Sert à vérifier que le calcul transductif de `compute_gram` ne gonfle pas
    artificiellement les scores.
    """
    train_graphs = [graphs[i] for i in train_idx]
    kernel, K_train, secondes = fit_kernel(train_graphs, name,
                                           normalize=normalize, **params)

    start = time.perf_counter()
    K_other = np.asarray(kernel.transform(graphs))
    return K_train, K_other, secondes + (time.perf_counter() - start)
