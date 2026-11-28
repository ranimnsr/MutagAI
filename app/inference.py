"""
Chargement des modèles entraînés et prédiction sur une molécule.

Ce module ne contient **aucun code d'interface** : il est testable sans
lancer Streamlit, et l'interface (`app.py`) ne fait que l'habiller.

--------------------------------------------------------------------------
La règle qui gouverne tout ce fichier
--------------------------------------------------------------------------

Une démonstration n'a de valeur que si elle prédit sur des molécules que le
modèle **n'a jamais vues**. Sinon elle montre une mémorisation, pas une
prédiction — et c'est exactement la faute que le projet entier s'applique à
éviter.

On fixe donc **un seul pli**, le pli n° 3, et on se limite à ses molécules de
test. Les quatre modèles sont chargés dans leur version entraînée sur le
train de ce même pli. Conséquence : les quatre prédisent sur exactement les
mêmes molécules inconnues, et leurs scores sont comparables entre eux.

--------------------------------------------------------------------------
Le point intéressant : le coût d'inférence inverse le classement
--------------------------------------------------------------------------

Un GNN prédit avec une passe avant sur ~26 000 poids, et c'est tout ce qu'il
faut embarquer. Le kernel WL doit comparer la molécule à **chacune** des
3 272 molécules d'entraînement : il faut donc les livrer avec le modèle, et
chaque prédiction coûte plusieurs fois plus de temps. Le WL gagne en accuracy
mais perd en déploiement. L'interface chronomètre chaque prédiction pour
rendre cet arbitrage visible au lieu de le décréter.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import data, evaluation as ev, kernels, models  # noqa: E402

# --------------------------------------------------------------------------
# Configuration — identique à celle des notebooks 03 et 05
# --------------------------------------------------------------------------

DATASET = "Mutagenicity"
PLI = 3                       # le pli de référence, le même pour tous
H_WL = 3                      # nombre de tours de raffinement du WL
C_CANDIDATS = (0.01, 0.1, 1, 10, 100)
HIDDEN, COUCHES, DROPOUT = 64, 3, 0.5

NOMS = {"gin": "GIN", "gcn": "GCN", "sage": "GraphSAGE", "wl": "WL Kernel + SVM"}
FAMILLES = {"gin": "GNN", "gcn": "GNN", "sage": "GNN", "wl": "traditionnelle"}
ORDRE = ("wl", "gin", "gcn", "sage")


@dataclass
class Moteur:
    """Tout ce qu'il faut pour prédire, chargé une seule fois."""

    ds: object
    test_idx: np.ndarray
    reseaux: dict = field(default_factory=dict)      # architecture -> modèle
    kernel: object = None                            # kernel WL ajusté
    svm: SVC = None
    c_retenu: float = 1.0
    temps_chargement: dict = field(default_factory=dict)

    @property
    def symboles(self) -> list[str]:
        return self.ds.atom_symbols


# --------------------------------------------------------------------------
# Chargement
# --------------------------------------------------------------------------

def charger() -> Moteur:
    """Charge le jeu de données, les trois GNN et le SVM à kernel WL.

    Opération lourde (quelques dizaines de secondes) : l'interface la met en
    cache et ne l'exécute qu'une fois par session.
    """
    ev.set_seed(ev.SEED)
    ds = data.load_dataset(DATASET, connected_only=True)
    folds = ev.get_folds(ds.y, ds.name)
    train_idx, val_idx, test_idx = folds[PLI]

    moteur = Moteur(ds=ds, test_idx=np.asarray(test_idx))

    # --- les trois GNN, dans leur version entraînée sur ce pli -------------
    for architecture in models.ARCHITECTURES:
        depart = time.perf_counter()
        chemin = PROJECT_ROOT / "data" / "processed" / f"gnn_{architecture}_{ds.name}.pt"
        if not chemin.exists():
            raise FileNotFoundError(
                f"Modèle manquant : {chemin}. Exécutez d'abord le notebook 05.")
        resultat = torch.load(chemin, weights_only=False)
        pli = resultat["results"][PLI]

        modele = models.make_model(architecture, ds.pyg.num_node_features,
                                   hidden=HIDDEN, num_layers=COUCHES,
                                   dropout=DROPOUT,
                                   pooling=pli.config.get("pooling", "sum"))
        modele.load_state_dict(pli.state_dict)
        modele.eval()
        moteur.reseaux[architecture] = modele
        moteur.temps_chargement[architecture] = time.perf_counter() - depart

    # --- le kernel WL + SVM ------------------------------------------------
    depart = time.perf_counter()
    graphes = ds.grakel_graphs
    moteur.kernel, K_train, _ = kernels.fit_kernel(
        [graphes[i] for i in train_idx], "wl", h=H_WL)

    # Le C est choisi sur la validation, jamais sur le test : c'est le même
    # protocole que le notebook 03.
    K_val = np.asarray(moteur.kernel.transform([graphes[i] for i in val_idx]))
    y_train, y_val = ds.y[train_idx], ds.y[val_idx]

    meilleur_auc, moteur.c_retenu = -np.inf, 1.0
    for C in C_CANDIDATS:
        essai = SVC(kernel="precomputed", C=C).fit(K_train, y_train)
        auc = roc_auc_score(y_val, essai.decision_function(K_val))
        if auc > meilleur_auc:
            meilleur_auc, moteur.c_retenu = auc, C

    # `probability=True` ajoute une calibration de Platt, pour afficher une
    # probabilité comparable à celle des GNN plutôt qu'une distance signée.
    moteur.svm = SVC(kernel="precomputed", C=moteur.c_retenu,
                     probability=True, random_state=ev.SEED).fit(K_train, y_train)
    moteur.temps_chargement["wl"] = time.perf_counter() - depart

    # Préchauffage : la toute première passe PyTorch paie des allocations qui
    # n'ont rien à voir avec le modèle. Sans ce tour à blanc, la première
    # molécule affichée semblerait dix fois plus lente que les suivantes.
    predire(moteur, int(moteur.test_idx[0]))

    return moteur


# --------------------------------------------------------------------------
# Prédiction
# --------------------------------------------------------------------------

def predire(moteur: Moteur, indice: int) -> dict[str, dict]:
    """Probabilité de « mutagène » selon chaque modèle, et le temps mis.

    `indice` est l'indice de la molécule dans le jeu de données filtré.
    """
    sortie = {}

    molecule = moteur.ds.pyg[int(indice)]
    lot = torch.zeros(molecule.num_nodes, dtype=torch.long)   # un seul graphe
    for architecture, modele in moteur.reseaux.items():
        depart = time.perf_counter()
        with torch.no_grad():
            logits = modele(molecule.x, molecule.edge_index, lot)
            proba = torch.softmax(logits, dim=1)[0, 1].item()
        sortie[architecture] = {"proba": proba,
                                "ms": (time.perf_counter() - depart) * 1000}

    # Le WL doit comparer la molécule à toutes celles du train : c'est là que
    # se paie le coût d'inférence.
    depart = time.perf_counter()
    ligne = np.asarray(moteur.kernel.transform([moteur.ds.grakel_graphs[int(indice)]]))
    proba = moteur.svm.predict_proba(ligne)[0, 1]
    sortie["wl"] = {"proba": float(proba),
                    "ms": (time.perf_counter() - depart) * 1000}

    for info in sortie.values():
        info["classe"] = int(info["proba"] >= 0.5)
    return sortie


def molecule_networkx(moteur: Moteur, indice: int):
    """Le graphe NetworkX d'une molécule, avec les symboles chimiques."""
    graphe = moteur.ds.nx_graphs[int(indice)]
    symboles = moteur.symboles
    etiquettes = {n: symboles[graphe.nodes[n]["atom"]] for n in graphe.nodes}
    return graphe, etiquettes


def resume_molecule(moteur: Moteur, indice: int) -> dict:
    """Quelques chiffres descriptifs, pour l'en-tête de la fiche."""
    graphe, etiquettes = molecule_networkx(moteur, indice)
    compte: dict[str, int] = {}
    for symbole in etiquettes.values():
        compte[symbole] = compte.get(symbole, 0) + 1
    return {
        "atomes": graphe.number_of_nodes(),
        "liaisons": graphe.number_of_edges(),
        "formule": " ".join(f"{s}{n}" for s, n in
                            sorted(compte.items(), key=lambda kv: -kv[1])),
        "vraie_classe": int(moteur.ds.y[int(indice)]),
    }


def scores_globaux(moteur: Moteur) -> dict[str, dict]:
    """Accuracy et temps moyen de chaque modèle sur les molécules de test.

    Ces chiffres portent sur **un seul pli** : ils ne remplacent pas les
    moyennes sur 10 plis de `results/metrics.csv`, qui restent la référence
    du projet. Ils servent ici à situer la molécule affichée dans un
    ensemble, pas à départager les méthodes.
    """
    justes = {cle: 0 for cle in ORDRE}
    temps = {cle: 0.0 for cle in ORDRE}

    for indice in moteur.test_idx:
        prediction = predire(moteur, int(indice))
        verite = int(moteur.ds.y[int(indice)])
        for cle in ORDRE:
            justes[cle] += int(prediction[cle]["classe"] == verite)
            temps[cle] += prediction[cle]["ms"]

    n = len(moteur.test_idx)
    return {cle: {"accuracy": justes[cle] / n, "ms_moyen": temps[cle] / n}
            for cle in ORDRE}
