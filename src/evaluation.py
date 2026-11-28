"""
Protocole d'évaluation commun à TOUTES les méthodes.

- `get_folds`   : 10 plis stratifiés, générés une seule fois puis relus depuis
                  le disque. Chaque pli fixe aussi une partie validation
                  interne (prise dans le train), pour que la sélection
                  d'hyperparamètres et l'early stopping utilisent exactement
                  les mêmes molécules pour toutes les méthodes.
- `score`       : accuracy et ROC-AUC.
- `Timer`       : chronométrage (préparation des features / entraînement).
- `log_result`  : écrit le résumé dans results/metrics.csv et les scores pli
                  par pli dans results/fold_scores.csv (nécessaires au test de
                  Wilcoxon apparié du notebook 06).
"""

from __future__ import annotations

import contextlib
import json
import os
import random
import time
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"

SEED = 42
N_SPLITS = 10
VAL_FRACTION = 0.1  # part du train de chaque pli réservée à la validation

# Codage des rôles dans le fichier de plis
TRAIN, VAL, TEST = 0, 1, 2


# ---------------------------------------------------------------------------
# Reproductibilité
# ---------------------------------------------------------------------------

def set_seed(seed: int = SEED) -> None:
    """Fixe toutes les graines (Python, NumPy, PyTorch si disponible)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# Plis de validation croisée
# ---------------------------------------------------------------------------

def folds_path(dataset_name: str) -> Path:
    """Un fichier de plis par dataset (MUTAG pour le développement,
    Mutagenicity pour les résultats finaux)."""
    return PROCESSED_DIR / f"folds_{dataset_name}.npy"


def _generate_roles(y: np.ndarray, n_splits: int, val_fraction: float,
                    seed: int) -> np.ndarray:
    """Construit la matrice des rôles, shape (n_splits, n_graphes).

    roles[k, i] vaut TRAIN, VAL ou TEST : le rôle de la molécule i dans le
    pli k. Chaque molécule est en TEST dans exactement un pli.
    """
    n = len(y)
    roles = np.full((n_splits, n), TRAIN, dtype=np.int8)
    outer = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    for k, (train_idx, test_idx) in enumerate(outer.split(np.zeros(n), y)):
        # Validation interne stratifiée, tirée uniquement dans le train.
        _, val_idx = train_test_split(
            train_idx, test_size=val_fraction, stratify=y[train_idx],
            random_state=seed + k,
        )
        roles[k, val_idx] = VAL
        roles[k, test_idx] = TEST
    return roles


def get_folds(y: np.ndarray, dataset_name: str, regenerate: bool = False,
              n_splits: int = N_SPLITS, val_fraction: float = VAL_FRACTION,
              seed: int = SEED) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Renvoie la liste des plis : [(train_idx, val_idx, test_idx), ...].

    Au premier appel (notebook 02), les plis sont générés puis sauvegardés.
    Aux appels suivants, ils sont RELUS depuis le disque : tous les modèles
    voient donc exactement les mêmes découpages. `regenerate=True` écrase le
    fichier ; à n'utiliser qu'en connaissance de cause, car cela invalide
    tous les résultats déjà enregistrés.
    """
    y = np.asarray(y)
    path = folds_path(dataset_name)

    if path.exists() and not regenerate:
        roles = np.load(path)
        if roles.shape[1] != len(y):
            raise ValueError(
                f"{path.name} contient {roles.shape[1]} graphes, le dataset en a {len(y)}."
            )
    else:
        roles = _generate_roles(y, n_splits, val_fraction, seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, roles)

    check_folds(roles)
    return [
        (np.where(r == TRAIN)[0], np.where(r == VAL)[0], np.where(r == TEST)[0])
        for r in roles
    ]


def check_folds(roles: np.ndarray) -> None:
    """Garde-fous : chaque molécule est testée exactement une fois, et
    train / val / test sont disjoints dans chaque pli (garanti par la
    construction en matrice de rôles)."""
    n_test = (roles == TEST).sum(axis=0)
    assert np.all(n_test == 1), "Une molécule est testée 0 ou plusieurs fois"
    assert np.isin(roles, (TRAIN, VAL, TEST)).all()


# ---------------------------------------------------------------------------
# Métriques et chronométrage
# ---------------------------------------------------------------------------

def score(y_true, y_pred, y_proba) -> dict[str, float]:
    """Accuracy et ROC-AUC d'un pli.

    `y_proba` est le score de la classe positive (1 = mutagène) : une
    probabilité, ou la sortie de `decision_function` pour un SVM. La ROC-AUC
    n'exige qu'un ordre, pas une probabilité calibrée.
    """
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
    }


@contextlib.contextmanager
def quiet_sklearn_parallel():
    """Masque un avertissement interne de scikit-learn 1.8.

    Dès qu'un estimateur utilise `n_jobs=-1` **dans un noyau Jupyter**,
    scikit-learn émet un `UserWarning` sur `sklearn.utils.parallel.delayed`
    à chaque tâche parallèle. Il est sans effet sur les résultats (le même
    code dans un script Python n'en produit aucun), mais il génère des
    centaines de milliers de lignes qui rendent le notebook illisible et
    pèsent une centaine de mégaoctets.

    Le filtre est posé ici, et non dans une cellule de configuration, parce
    qu'ipykernel réinitialise les filtres d'avertissement à chaque cellule.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message=r".*parallel\.delayed.*", category=UserWarning)
        yield


def predict_scores(model, X) -> np.ndarray:
    """Score continu de la classe positive, pour la ROC-AUC.

    `predict_proba` quand le modèle le fournit, sinon `decision_function`
    (cas du SVM). La ROC-AUC n'a besoin que d'un ordre, pas d'une probabilité
    calibrée : les deux conviennent.
    """
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


class Timer:
    """Chronomètre utilisable avec `with` :

        with Timer() as t:
            model.fit(X, y)
        t.seconds
    """

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self._start
        return False


# ---------------------------------------------------------------------------
# Boucle de validation croisée commune aux méthodes « vecteur + classifieur »
# ---------------------------------------------------------------------------

@dataclass
class CVResult:
    """Résultat d'une validation croisée sur les 10 plis."""

    fold_scores: list[dict[str, float]]
    train_time_s: float
    chosen_params: list[dict]
    models: list                 # le modèle retenu pour chaque pli
    scalers: list                # le StandardScaler ajusté sur chaque train

    def summary(self) -> str:
        acc = np.array([s["accuracy"] for s in self.fold_scores])
        auc = np.array([s["roc_auc"] for s in self.fold_scores])
        return (f"accuracy {acc.mean():.4f} ± {acc.std(ddof=1):.4f}   "
                f"ROC-AUC {auc.mean():.4f} ± {auc.std(ddof=1):.4f}   "
                f"({self.train_time_s:.1f} s)")


def run_cv(X: np.ndarray, y: np.ndarray, folds, make_estimator,
           param_grid: dict | None = None, standardize: bool = True,
           select_on: str = "roc_auc", verbose: bool = True) -> CVResult:
    """Évalue un classifieur scikit-learn sur les plis partagés.

    Le protocole, identique pour toutes les méthodes du projet :

    1. la standardisation est **ajustée sur le train seul**, puis appliquée
       à val et test — sinon la moyenne et l'écart-type du test fuiteraient
       dans l'entraînement ;
    2. chaque combinaison d'hyperparamètres est entraînée sur le train et
       notée sur la **validation interne** ;
    3. le modèle retenu est celui qui maximise `select_on` sur la validation.
       Il est déjà entraîné sur le train : on ne le réentraîne pas sur
       train + val, afin que toutes les familles de méthodes voient
       exactement le même nombre de molécules d'entraînement (les GNN ont
       besoin de la validation pour l'early stopping et ne peuvent pas s'en
       servir pour entraîner) ;
    4. le pli de test n'est touché qu'une seule fois, à la toute fin.

    `select_on` vaut "roc_auc" par défaut : sur une validation de ~390
    molécules, l'accuracy varie par paliers et départage mal les candidats.
    """
    from itertools import product

    from sklearn.preprocessing import StandardScaler

    X, y = np.asarray(X), np.asarray(y)
    param_grid = param_grid or {}
    keys = list(param_grid)
    configs = [dict(zip(keys, values))
               for values in product(*(param_grid[k] for k in keys))] or [{}]

    fold_scores, chosen, models, scalers = [], [], [], []
    total_time = 0.0

    for k, (train_idx, val_idx, test_idx) in enumerate(folds):
        with Timer() as timer, quiet_sklearn_parallel():
            X_tr, X_va, X_te = X[train_idx], X[val_idx], X[test_idx]
            scaler = None
            if standardize:
                scaler = StandardScaler().fit(X_tr)   # train uniquement
                X_tr, X_va, X_te = (scaler.transform(X_tr), scaler.transform(X_va),
                                    scaler.transform(X_te))

            best_score, best_cfg, best_model = -np.inf, None, None
            for cfg in configs:
                model = make_estimator(**cfg).fit(X_tr, y[train_idx])
                val = score(y[val_idx], model.predict(X_va),
                            predict_scores(model, X_va))[select_on]
                if val > best_score:
                    best_score, best_cfg, best_model = val, cfg, model

            test = score(y[test_idx], best_model.predict(X_te),
                         predict_scores(best_model, X_te))

        total_time += timer.seconds
        fold_scores.append(test)
        chosen.append(best_cfg)
        models.append(best_model)
        scalers.append(scaler)

        if verbose:
            print(f"  pli {k:>2} | val {select_on} {best_score:.4f} | "
                  f"test acc {test['accuracy']:.4f} auc {test['roc_auc']:.4f} | "
                  f"{timer.seconds:5.1f} s | {best_cfg}")

    return CVResult(fold_scores, total_time, chosen, models, scalers)


def run_cv_kernel(K: np.ndarray, y: np.ndarray, folds,
                  C_values=(0.01, 0.1, 1, 10, 100), verbose: bool = True,
                  K_columns: np.ndarray | None = None) -> CVResult:
    """Même protocole que `run_cv`, pour un SVM à noyau **précalculé**.

    Une matrice de Gram ne s'indexe pas comme une matrice de features : il
    faut découper les lignes *et* les colonnes. Pour un pli donné, le SVM
    reçoit :

    - `K[train, train]` pour apprendre ;
    - `K[val, train]` et `K[test, train]` pour prédire — c'est-à-dire la
      similarité de chaque molécule évaluée aux seules molécules
      d'entraînement. Utiliser `K[test, test]` serait une erreur.

    Aucune standardisation : la normalisation du kernel (cosinus) a déjà été
    appliquée au moment du calcul de la matrice de Gram.

    `K_columns` permet de passer une matrice dont les colonnes indexent déjà
    un sous-ensemble de graphes (cas inductif) ; par défaut les colonnes de
    `K` indexent tous les graphes.
    """
    from sklearn.svm import SVC

    K, y = np.asarray(K), np.asarray(y)
    fold_scores, chosen, models = [], [], []
    total_time = 0.0

    for k, (train_idx, val_idx, test_idx) in enumerate(folds):
        with Timer() as timer:
            cols = train_idx if K_columns is None else K_columns
            K_tr = K[np.ix_(train_idx, cols)]
            K_va = K[np.ix_(val_idx, cols)]
            K_te = K[np.ix_(test_idx, cols)]

            best_score, best_C, best_model = -np.inf, None, None
            for C in C_values:
                model = SVC(kernel="precomputed", C=C).fit(K_tr, y[train_idx])
                val = score(y[val_idx], model.predict(K_va),
                            predict_scores(model, K_va))["roc_auc"]
                if val > best_score:
                    best_score, best_C, best_model = val, C, model

            test = score(y[test_idx], best_model.predict(K_te),
                         predict_scores(best_model, K_te))

        total_time += timer.seconds
        fold_scores.append(test)
        chosen.append({"C": best_C})
        models.append(best_model)

        if verbose:
            print(f"  pli {k:>2} | val auc {best_score:.4f} | "
                  f"test acc {test['accuracy']:.4f} auc {test['roc_auc']:.4f} | "
                  f"{timer.seconds:5.1f} s | C={best_C}")

    return CVResult(fold_scores, total_time, chosen, models, [None] * len(folds))


# ---------------------------------------------------------------------------
# Enregistrement des résultats
# ---------------------------------------------------------------------------

METRICS_COLUMNS = [
    "dataset", "family", "method", "params",
    "accuracy_mean", "accuracy_std", "roc_auc_mean", "roc_auc_std",
    "prep_time_s", "train_time_s", "n_folds", "timestamp",
]


def _upsert(df_new: pd.DataFrame, path: Path, keys: list[str]) -> pd.DataFrame:
    """Ajoute des lignes à un CSV en remplaçant celles qui ont les mêmes
    clés : relancer une méthode met sa ligne à jour au lieu de la dupliquer."""
    if path.exists():
        df_old = pd.read_csv(path)
        merged = df_old.merge(df_new[keys].drop_duplicates(), on=keys,
                              how="left", indicator=True)
        df_old = df_old[(merged["_merge"] == "left_only").to_numpy()]
        df_new = pd.concat([df_old, df_new], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    df_new.to_csv(path, index=False)
    return df_new


def log_result(dataset: str, family: str, method: str,
               fold_scores: list[dict[str, float]],
               prep_time_s: float, train_time_s: float,
               params: dict | None = None,
               results_dir: Path = RESULTS_DIR) -> dict:
    """Enregistre les résultats d'une méthode sur les 10 plis.

    - fold_scores  : une entrée `score(...)` par pli, dans l'ordre des plis.
    - prep_time_s  : temps de préparation des représentations (features,
                     matrice de Gram, embeddings), une seule fois.
    - train_time_s : temps total d'entraînement + prédiction sur les plis.

    L'écart-type est l'écart-type empirique sur les plis (ddof=1).
    """
    params_str = json.dumps(params or {}, sort_keys=True)
    acc = np.array([s["accuracy"] for s in fold_scores])
    auc = np.array([s["roc_auc"] for s in fold_scores])

    summary = {
        "dataset": dataset, "family": family, "method": method,
        "params": params_str,
        "accuracy_mean": acc.mean(), "accuracy_std": acc.std(ddof=1),
        "roc_auc_mean": auc.mean(), "roc_auc_std": auc.std(ddof=1),
        "prep_time_s": prep_time_s, "train_time_s": train_time_s,
        "n_folds": len(fold_scores),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    _upsert(pd.DataFrame([summary], columns=METRICS_COLUMNS),
            results_dir / "metrics.csv", keys=["dataset", "method"])

    per_fold = pd.DataFrame({
        "dataset": dataset, "method": method, "fold": np.arange(len(acc)),
        "accuracy": acc, "roc_auc": auc,
    })
    _upsert(per_fold, results_dir / "fold_scores.csv", keys=["dataset", "method"])

    return summary
