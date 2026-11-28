"""
Entraînement d'un GNN sur un pli, avec early stopping.

Le protocole est volontairement le même que pour les méthodes
traditionnelles (voir `evaluation.run_cv`) :

- le modèle n'apprend que sur le **train** ;
- la **validation** sert uniquement à décider quand arrêter, et à comparer
  les configurations d'hyperparamètres ;
- le **test** n'est touché qu'une fois, avec les poids du meilleur epoch.

L'early stopping surveille la ROC-AUC de validation plutôt que la perte :
c'est la métrique qui nous intéresse, et sur ~400 molécules de validation
elle est plus stable que l'accuracy.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader

from .evaluation import SEED, score


@dataclass
class FoldResult:
    """Ce que produit l'entraînement sur un pli."""

    scores: dict[str, float]            # accuracy et ROC-AUC sur le test
    best_epoch: int
    epochs_run: int
    seconds: float
    best_val_auc: float = 0.0           # sert à départager les configurations
    config: dict = field(default_factory=dict)
    state_dict: dict = field(repr=False, default_factory=dict)
    history: dict[str, list[float]] = field(repr=False, default_factory=dict)


def _loaders(dataset, indices, batch_size: int, shuffle: bool):
    return DataLoader([dataset[int(i)] for i in indices],
                      batch_size=batch_size, shuffle=shuffle)


@torch.no_grad()
def evaluate(model, loader) -> tuple[dict[str, float], float]:
    """Métriques et perte moyenne sur un ensemble de molécules."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    logits_all, y_all, total_loss, n = [], [], 0.0, 0

    for batch in loader:
        logits = model(batch.x, batch.edge_index, batch.batch)
        total_loss += criterion(logits, batch.y).item() * batch.num_graphs
        n += batch.num_graphs
        logits_all.append(logits)
        y_all.append(batch.y)

    logits = torch.cat(logits_all)
    y_true = torch.cat(y_all).numpy()
    # Probabilité de la classe 1 (mutagène), pour la ROC-AUC
    proba = torch.softmax(logits, dim=1)[:, 1].numpy()
    y_pred = logits.argmax(dim=1).numpy()
    return score(y_true, y_pred, proba), total_loss / max(n, 1)


def train_fold(model, dataset, train_idx, val_idx, test_idx,
               epochs: int = 150, patience: int = 20, lr: float = 1e-3,
               weight_decay: float = 0.0, batch_size: int = 64,
               seed: int = SEED, verbose: bool = False) -> FoldResult:
    """Entraîne un modèle sur un pli et renvoie ses scores de test.

    `patience` : nombre d'epochs sans amélioration de la ROC-AUC de
    validation avant d'arrêter. Les poids restitués sont ceux du **meilleur**
    epoch, pas ceux du dernier.
    """
    torch.manual_seed(seed)

    train_loader = _loaders(dataset, train_idx, batch_size, shuffle=True)
    val_loader = _loaders(dataset, val_idx, batch_size, shuffle=False)
    test_loader = _loaders(dataset, test_idx, batch_size, shuffle=False)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr,
                                 weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    best_auc, best_epoch, best_state, sans_progres = -np.inf, 0, None, 0
    history = {"train_loss": [], "val_loss": [], "val_auc": []}
    start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        somme_perte, n = 0.0, 0
        for batch in train_loader:
            optimizer.zero_grad()
            logits = model(batch.x, batch.edge_index, batch.batch)
            loss = criterion(logits, batch.y)
            loss.backward()
            optimizer.step()
            somme_perte += loss.item() * batch.num_graphs
            n += batch.num_graphs

        val_scores, val_loss = evaluate(model, val_loader)
        history["train_loss"].append(somme_perte / n)
        history["val_loss"].append(val_loss)
        history["val_auc"].append(val_scores["roc_auc"])

        if val_scores["roc_auc"] > best_auc:
            best_auc, best_epoch = val_scores["roc_auc"], epoch
            best_state = copy.deepcopy(model.state_dict())
            sans_progres = 0
        else:
            sans_progres += 1
            if sans_progres >= patience:
                break

        if verbose and epoch % 10 == 0:
            print(f"    epoch {epoch:>3} | perte train {history['train_loss'][-1]:.4f} "
                  f"| val auc {val_scores['roc_auc']:.4f}")

    # On restitue le meilleur état avant de toucher au test
    model.load_state_dict(best_state)
    test_scores, _ = evaluate(model, test_loader)

    return FoldResult(scores=test_scores, best_epoch=best_epoch, epochs_run=epoch,
                      seconds=time.perf_counter() - start, best_val_auc=best_auc,
                      state_dict=best_state, history=history)


def run_cv_gnn(dataset, y, folds, make_model_fn, param_grid: dict | None = None,
               verbose: bool = True, cache_path=None, force: bool = False,
               **train_kwargs) -> dict:
    """Entraîne un GNN sur les 10 plis et agrège les résultats.

    `make_model_fn(**config)` est appelée **une fois par configuration et par
    pli** : chaque entraînement repart de poids neufs.

    `param_grid` liste les hyperparamètres à essayer, par exemple
    `{"pooling": ["sum", "mean"]}`. Comme pour les méthodes traditionnelles,
    la configuration retenue est celle qui maximise la **ROC-AUC de
    validation** — le test n'intervient jamais dans ce choix.

    `cache_path` enregistre le résultat complet sur disque. Entraîner les
    trois architectures demande plus d'une heure sur CPU : sans cache, la
    moindre réexécution du notebook — ne serait-ce que pour corriger une
    figure — recommencerait tout. Le temps d'entraînement renvoyé reste
    celui du **vrai calcul**, relu depuis le cache le cas échéant.
    """
    from itertools import product
    from pathlib import Path

    if cache_path is not None:
        cache_path = Path(cache_path)
        if cache_path.exists() and not force:
            payload = torch.load(cache_path, weights_only=False)
            if len(payload["fold_scores"]) == len(folds):
                if verbose:
                    print(f"  (relu depuis le cache {cache_path.name})")
                return payload
            print(f"  cache {cache_path.name} obsolète : réentraînement.")

    param_grid = param_grid or {}
    noms = list(param_grid)
    configurations = [dict(zip(noms, valeurs))
                      for valeurs in product(*(param_grid[n] for n in noms))] or [{}]

    fold_scores, resultats, total = [], [], 0.0

    for k, (train_idx, val_idx, test_idx) in enumerate(folds):
        meilleur = None
        for config in configurations:
            essai = train_fold(make_model_fn(**config), dataset, train_idx,
                               val_idx, test_idx, **train_kwargs)
            essai.config = config
            total += essai.seconds
            if meilleur is None or essai.best_val_auc > meilleur.best_val_auc:
                meilleur = essai

        fold_scores.append(meilleur.scores)
        resultats.append(meilleur)
        if verbose:
            print(f"  pli {k:>2} | val auc {meilleur.best_val_auc:.4f} | "
                  f"test acc {meilleur.scores['accuracy']:.4f} "
                  f"auc {meilleur.scores['roc_auc']:.4f} | "
                  f"{meilleur.epochs_run:>3} epochs | {meilleur.config}")

    accuracy = np.array([s["accuracy"] for s in fold_scores])
    auc = np.array([s["roc_auc"] for s in fold_scores])
    payload = {
        "fold_scores": fold_scores,
        "results": resultats,
        "train_time_s": total,
        "summary": (f"accuracy {accuracy.mean():.4f} ± {accuracy.std(ddof=1):.4f}   "
                    f"ROC-AUC {auc.mean():.4f} ± {auc.std(ddof=1):.4f}   "
                    f"({total:.0f} s)"),
    }

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, cache_path)

    return payload
