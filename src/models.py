"""
Architectures de réseaux de neurones sur graphes (GNN).

Les trois modèles partagent **exactement la même ossature**, pour que la
comparaison porte sur la seule chose qui les distingue : la façon d'agréger
les voisins.

    entrée : type d'atome (one-hot)
      ↓
    L couches de message passing  (GCNConv / SAGEConv / GINConv)
      ↓  chacune suivie de BatchNorm + ReLU + dropout
    global pooling  (somme ou moyenne sur tous les atomes)
      ↓  un seul vecteur par molécule
    MLP de classification
      ↓
    2 scores de classe

**Ce qui change d'un modèle à l'autre :**

| Modèle | Agrégation des voisins |
|---|---|
| GCN | moyenne normalisée par les degrés |
| GraphSAGE | agrège les voisins, puis concatène avec le nœud lui-même |
| GIN | **somme** des voisins, puis un MLP |

La somme du GIN n'est pas un détail. La moyenne donne le même résultat pour
un atome entouré de 3 carbones et pour un atome entouré de 6 carbones :
l'information du nombre est perdue. La somme les distingue. C'est ce qui
permet au GIN d'atteindre le pouvoir de discrimination du test de
Weisfeiler-Lehman.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.nn import (GCNConv, GINConv, SAGEConv, global_add_pool,
                                global_mean_pool)

POOLINGS = {"sum": global_add_pool, "mean": global_mean_pool}
ARCHITECTURES = ("gcn", "sage", "gin")


def _make_conv(name: str, in_dim: int, out_dim: int) -> nn.Module:
    """Une couche de message passing, selon l'architecture demandée."""
    if name == "gcn":
        return GCNConv(in_dim, out_dim)
    if name == "sage":
        return SAGEConv(in_dim, out_dim)
    if name == "gin":
        # Le GIN applique un MLP après la somme des voisins. C'est ce MLP qui
        # rend l'agrégation injective, donc aussi discriminante que le WL.
        mlp = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim),
        )
        # train_eps=True : le poids du nœud central est appris, au lieu
        # d'être fixé à 1.
        return GINConv(mlp, train_eps=True)
    raise ValueError(f"Architecture inconnue : {name}. Choix : {ARCHITECTURES}")


class GNN(nn.Module):
    """Classifieur de graphes, commun aux trois architectures."""

    def __init__(self, in_dim: int, architecture: str = "gin", hidden: int = 64,
                 num_layers: int = 3, dropout: float = 0.5,
                 pooling: str = "sum", num_classes: int = 2):
        super().__init__()
        if pooling not in POOLINGS:
            raise ValueError(f"Pooling inconnu : {pooling}. Choix : {tuple(POOLINGS)}")

        self.architecture = architecture
        self.pooling = POOLINGS[pooling]
        self.dropout = dropout

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for couche in range(num_layers):
            self.convs.append(_make_conv(architecture,
                                         in_dim if couche == 0 else hidden,
                                         hidden))
            # La BatchNorm stabilise l'entraînement : sans elle, les valeurs
            # explosent vite avec un pooling par somme.
            self.norms.append(nn.BatchNorm1d(hidden))

        self.activation = nn.ReLU()
        self.classifier = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x, edge_index, batch):
        # 1. Message passing : chaque atome intègre ses voisins, L fois
        for conv, norm in zip(self.convs, self.norms):
            x = self.activation(norm(conv(x, edge_index)))
            x = nn.functional.dropout(x, p=self.dropout, training=self.training)

        # 2. Global pooling : d'un vecteur par atome à un vecteur par molécule.
        #    `batch` indique à quelle molécule appartient chaque atome.
        molecule = self.pooling(x, batch)

        # 3. Classification
        return self.classifier(molecule)

    def embed(self, x, edge_index, batch) -> torch.Tensor:
        """Le vecteur de la molécule, avant classification.

        Sert au t-SNE du notebook 06 : on veut voir l'espace que le modèle a
        appris, pas sa décision finale.
        """
        for conv, norm in zip(self.convs, self.norms):
            x = self.activation(norm(conv(x, edge_index)))
        return self.pooling(x, batch)

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def make_model(architecture: str, in_dim: int, **kwargs) -> GNN:
    """Raccourci : `make_model("gin", in_dim=14, num_layers=3)`."""
    return GNN(in_dim=in_dim, architecture=architecture, **kwargs)
