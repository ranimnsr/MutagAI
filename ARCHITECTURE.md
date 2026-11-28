# Prédiction de la toxicité moléculaire par Graph Machine Learning

> Comparaison de méthodes traditionnelles (features structurelles, graph kernels, embeddings de graphes) et de réseaux de neurones sur graphes (GCN, GraphSAGE, GIN) pour la classification de molécules mutagènes.

---

## 1. Problématique

Chaque molécule est un graphe : les **nœuds sont les atomes**, les **arêtes sont les liaisons chimiques**. La tâche est une **classification de graphes binaire** : la molécule est-elle mutagène (toxique) ou non ?

La question de recherche du projet :

> Les GNN, qui apprennent automatiquement leurs représentations, surpassent-ils les méthodes traditionnelles fondées sur des features conçues à la main, et à quel coût computationnel ?

Le projet ne cherche pas seulement à obtenir le meilleur score. Il cherche à **expliquer les écarts** entre les familles de méthodes, en s'appuyant sur la théorie (notamment la correspondance entre le kernel Weisfeiler-Lehman et le modèle GIN).

---

## 2. Dataset

| Caractéristique | Valeur |
|---|---|
| Nom | **Mutagenicity** (TU Dortmund) |
| Nombre de graphes | 4 337 molécules |
| Taille moyenne | ~30 atomes, ~31 liaisons |
| Features de nœuds | Type d'atome (C, N, O, Cl, …), 14 catégories en one-hot |
| Features d'arêtes | Type de liaison (simple, double, triple, aromatique) |
| Étiquette | Mutagène / non mutagène (2 classes, approximativement équilibrées) |
| Dataset de développement | **MUTAG** (188 molécules) pour les tests rapides |

Le dataset est accessible sous deux formats, ce qui permet d'utiliser **exactement les mêmes données** pour les deux familles de méthodes :

```python
# Format PyTorch Geometric — pour les GNN
from torch_geometric.datasets import TUDataset
dataset = TUDataset(root="data/raw", name="Mutagenicity")

# Format GraKeL — pour les graph kernels
from grakel.datasets import fetch_dataset
data = fetch_dataset("Mutagenicity", verbose=False)
```

Un module de conversion (`src/data.py`) garantit que l'ordre des graphes est identique entre les deux formats, ce qui est indispensable pour partager les plis de validation croisée.

---

## 3. Architecture du pipeline

```
                    ┌─────────────────────────────┐
                    │   Mutagenicity (4 337)      │
                    │   graphes bruts             │
                    └──────────────┬──────────────┘
                                   │
                    ┌──────────────▼──────────────┐
                    │  src/data.py                │
                    │  chargement + conversion    │
                    │  PyG  ⇄  NetworkX  ⇄ GraKeL │
                    └──────────────┬──────────────┘
                                   │
                    ┌──────────────▼──────────────┐
                    │  src/evaluation.py          │
                    │  10 plis stratifiés FIXES   │
                    │  sauvegardés sur disque     │
                    └──────────────┬──────────────┘
                                   │
         ┌─────────────────────────┼─────────────────────────┐
         │                         │                         │
┌────────▼─────────┐   ┌───────────▼──────────┐   ┌──────────▼─────────┐
│  TRADITIONNEL    │   │    TRADITIONNEL      │   │       GNN          │
│                  │   │                      │   │                    │
│ Features à la    │   │  Graph kernels       │   │  GCN               │
│ main             │   │  · Graphlet          │   │  GraphSAGE         │
│ → vecteur ℝ^d    │   │  · Weisfeiler-Lehman │   │  GIN               │
│ → RandomForest   │   │  → matrice de Gram   │   │                    │
│ → SVM            │   │  → SVM précalculé    │   │  message passing   │
│                  │   │                      │   │  + global pooling  │
│ Anonymous Walks  │   │                      │   │  + MLP             │
│ → distribution   │   │                      │   │                    │
│ → RandomForest   │   │                      │   │                    │
└────────┬─────────┘   └───────────┬──────────┘   └──────────┬─────────┘
         │                         │                         │
         └─────────────────────────┼─────────────────────────┘
                                   │
                    ┌──────────────▼──────────────┐
                    │  results/metrics.csv        │
                    │  accuracy, ROC-AUC, temps   │
                    │  moyenne ± écart-type       │
                    └──────────────┬──────────────┘
                                   │
                    ┌──────────────▼──────────────┐
                    │  Analyse comparative        │
                    │  · duel WL (h) vs GIN (L)   │
                    │  · t-SNE des embeddings     │
                    │  · GNNExplainer             │
                    └─────────────────────────────┘
```

### Principe directeur : un protocole d'évaluation unique

Toutes les méthodes sont évaluées avec :

- une **validation croisée stratifiée à 10 plis**, dont les indices sont générés une seule fois et sauvegardés dans `data/processed/folds.npy` ;
- les **mêmes métriques** : accuracy et ROC-AUC, rapportées en moyenne ± écart-type sur les 10 plis ;
- une **sélection d'hyperparamètres sur une partie validation interne** uniquement, jamais sur le pli de test ;
- un **temps d'exécution mesuré** (préparation des features et entraînement), afin de comparer le coût et pas seulement la performance.

C'est ce protocole partagé qui rend la comparaison défendable.

---

## 4. Structure des fichiers

```
toxicity-gml/
│
├── README.md                      Présentation, résultats principaux, instructions
├── ARCHITECTURE.md                Ce document
├── requirements.txt               Dépendances figées
├── .gitignore                     Exclut data/raw/ et les checkpoints
│
├── data/
│   ├── raw/                       Dataset téléchargé (non versionné)
│   └── processed/
│       ├── folds.npy              Les 10 plis partagés par tous les modèles
│       ├── handcrafted.npy        Matrice de features de l'étape 3
│       └── aw_embeddings.npy      Embeddings anonymous walks de l'étape 5
│
├── src/
│   ├── __init__.py
│   ├── data.py                    Chargement et conversion entre formats
│   ├── features.py                Calcul des features structurelles à la main
│   ├── kernels.py                 Wrappers Graphlet et WL via GraKeL
│   ├── anonymous_walks.py         Simulation des marches et distribution
│   ├── models.py                  Définition des architectures GCN, GraphSAGE, GIN
│   ├── train.py                   Boucle d'entraînement et early stopping
│   └── evaluation.py              Génération des plis, métriques, chronométrage
│
├── notebooks/
│   ├── 01_exploration.ipynb
│   ├── 02_handcrafted_features.ipynb
│   ├── 03_graph_kernels.ipynb
│   ├── 04_anonymous_walks.ipynb
│   ├── 05_gnn.ipynb
│   └── 06_comparison_analysis.ipynb
│
└── results/
    ├── metrics.csv                Tableau de tous les résultats
    ├── figures/                   Graphiques exportés en PNG
    └── models/                    Poids des meilleurs GNN
```

### Rôle des modules `src/`

Les notebooks racontent l'histoire et affichent les résultats. **La logique réutilisable vit dans `src/`**, pour éviter de dupliquer du code entre les notebooks et pour que les résultats soient reproductibles.

| Module | Responsabilité |
|---|---|
| `data.py` | `load_dataset(name)` renvoie les graphes dans les trois formats avec un ordre garanti identique |
| `features.py` | `extract_features(graphs)` renvoie une matrice `(n_graphes, n_features)` |
| `kernels.py` | `compute_gram(graphs, kernel, **params)` renvoie la matrice de Gram précalculée |
| `anonymous_walks.py` | `embed(graphs, l, m)` renvoie la distribution des anonymous walks |
| `models.py` | Les classes `GCN`, `GraphSAGE`, `GIN`, avec une interface commune |
| `train.py` | `train_fold(model, train_idx, val_idx, test_idx)` renvoie les métriques d'un pli |
| `evaluation.py` | `get_folds()`, `score(y_true, y_pred, y_proba)`, `log_result(...)` |

---

## 5. Contenu détaillé des notebooks

### `01_exploration.ipynb` — Comprendre les données

**Objectif.** Se familiariser avec le dataset et vérifier qu'aucune anomalie ne va fausser la suite.

**Contenu.**
- Chargement du dataset et affichage de sa structure (`Data(x=[...], edge_index=[...], y=[1])`).
- Distribution des classes : combien de molécules mutagènes et non mutagènes ? Le déséquilibre justifie-t-il une métrique particulière ?
- Statistiques descriptives : histogrammes du nombre d'atomes, du nombre de liaisons, du degré moyen, de la densité.
- Fréquence des types d'atomes dans l'ensemble du dataset.
- Vérification de la connexité : y a-t-il des molécules en plusieurs composantes ? des atomes isolés ?
- **Visualisation** : dessin de 4 à 6 molécules avec NetworkX, les atomes coloriés par type, en affichant côte à côte des exemples mutagènes et non mutagènes.
- Première intuition : les molécules mutagènes sont-elles plus grosses ? plus cycliques ? plus riches en azote ?

**Lien avec le cours.** Représentation de graphes, matrice d'adjacence, degrés, connexité, attributs de nœuds.

**Livrable.** Les figures `results/figures/01_*.png` et une conclusion écrite sur ce que l'exploration suggère.

---

### `02_handcrafted_features.ipynb` — Baseline avec features à la main

**Objectif.** Établir le score de référence que toutes les méthodes suivantes devront battre.

**Contenu.**
- **Génération des 10 plis** avec `evaluation.get_folds()` et sauvegarde dans `data/processed/folds.npy`. C'est le point de départ de tout le projet : ce notebook doit être exécuté avant les autres.
- Calcul, pour chaque molécule, d'un vecteur de features structurelles :
  - taille : nombre de nœuds, nombre d'arêtes, densité ;
  - degrés : moyen, maximal, écart-type ;
  - clustering : coefficient moyen, nombre de triangles ;
  - cycles : nombre de cycles indépendants (nombre cyclomatique) ;
  - distances : diamètre, plus court chemin moyen (sur la plus grande composante) ;
  - composition chimique : comptage de chaque type d'atome.
- Standardisation des features, puis entraînement de **Random Forest** et **SVM (noyau RBF)** sur les 10 plis.
- **Importance des features** du Random Forest : quelles propriétés structurelles sont les plus discriminantes ? On s'attend à voir ressortir le comptage d'azote et d'oxygène, liés aux groupes nitro.

**Lien avec le cours.** Partie 1 : node features (degré, centralité, coefficient de clustering) agrégées au niveau du graphe, puis pipeline ML classique.

**Livrable.** Première ligne du tableau `results/metrics.csv` et la figure d'importance des features.

---

### `03_graph_kernels.ipynb` — Le cœur des méthodes traditionnelles

**Objectif.** Appliquer les deux kernels centraux du cours et comprendre leur comportement.

**Contenu.**
- Conversion des graphes au format GraKeL, en conservant le type d'atome comme étiquette de nœud.
- **Graphlet Kernel** : comptage des graphlets de taille 3 et 4. On utilise un échantillonnage plutôt qu'une énumération exhaustive, dont le coût est en `O(n^k)`, et on documente ce choix.
- **Weisfeiler-Lehman Kernel** : application de l'algorithme de color refinement du cours, avec le type d'atome comme couleur initiale.
- **Expérience clé** : faire varier le nombre d'itérations `h` de 1 à 5 et tracer l'accuracy en fonction de `h`. Cette courbe montre jusqu'à quelle profondeur de voisinage l'information reste utile, et à partir de quand elle sature.
- Les matrices de Gram sont précalculées, puis passées à un `SVC(kernel="precomputed")`.
- Comparaison des **temps de calcul** : le Graphlet Kernel est nettement plus coûteux que le WL, ce que le cours annonce et que l'expérience confirme.

**Lien avec le cours.** Partie 1 : Graph Kernels, représentation Bag-of-graphlets, Bag-of-colors, complexité linéaire du WL.

**Livrable.** La courbe accuracy en fonction de `h`, le tableau comparatif des deux kernels, et deux lignes de `metrics.csv`.

---

### `04_anonymous_walks.ipynb` — Embeddings de graphes non supervisés

**Objectif.** Représenter chaque molécule par un vecteur appris à partir de marches aléatoires, sans supervision.

**Contenu.**
- Implémentation des **anonymous walks** : une marche aléatoire est convertie en séquence d'indices de première visite (par exemple `A → B → C → B` devient `1 → 2 → 3 → 2`, soit le motif `1232`).
- Pour chaque molécule, simulation de `m` marches de longueur `l`, puis construction de la **distribution de probabilité** sur l'ensemble des anonymous walks possibles.
- Choix de `l` : le cours donne la formule qui relie le nombre de marches `m` à l'erreur `ε` et à la confiance `δ`. On applique cette formule pour justifier la valeur de `m` retenue, plutôt que de la choisir arbitrairement.
- Classification des distributions obtenues avec Random Forest et Logistic Regression.
- **Analyse critique à inclure dans le rapport** : l'approche 1 du cours, qui consiste à moyenner des embeddings node2vec, est inadaptée ici. node2vec serait entraîné séparément sur chaque molécule, produisant des espaces d'embedding non comparables entre molécules. Les anonymous walks évitent ce problème car leur représentation est intrinsèquement canonique. Documenter ce raisonnement vaut mieux que de produire un résultat médiocre sans l'expliquer.

**Lien avec le cours.** Partie 2 : Embedding Entire Graphs, approche 3 (anonymous walk embeddings) et ses alternatives.

**Livrable.** Une ligne de `metrics.csv` et un paragraphe d'analyse sur les limites des embeddings shallow au niveau graphe.

---

### `05_gnn.ipynb` — Réseaux de neurones sur graphes

**Objectif.** Entraîner trois architectures de GNN sur le même protocole que les méthodes précédentes.

**Contenu.**
- Rappel de l'architecture commune : plusieurs couches de message passing, puis un **global pooling** (somme ou moyenne sur tous les atomes) qui produit le vecteur de la molécule, puis un MLP de classification.
- **GCN** : l'agrégation moyenne normalisée, le modèle de référence.
- **GraphSAGE** : agrégation par concaténation du nœud et de ses voisins, ce qui préserve mieux l'information propre au nœud.
- **GIN** : agrégation par somme suivie d'un MLP. C'est le modèle qui atteint le pouvoir discriminant du test WL, ce qui en fait le pendant neuronal du kernel de l'étape 3.
- Boucle d'entraînement avec early stopping sur la partie validation, sur les **mêmes 10 plis** que précédemment.
- Recherche d'hyperparamètres sur une grille réduite : nombre de couches (2 à 5), dimension cachée (32, 64, 128), taux de dropout, type de pooling (somme contre moyenne).
- Courbes d'apprentissage : perte en entraînement et en validation, pour vérifier l'absence de surapprentissage.

**Lien avec le cours.** Partie 2 : les limites des embeddings shallow énoncées en fin de cours (pas de partage de paramètres, nature transductive, impossibilité d'exploiter les features de nœuds) et la façon dont les GNN y répondent.

**Livrable.** Trois lignes de `metrics.csv`, les courbes d'apprentissage, et les poids sauvegardés dans `results/models/`.

---

### `06_comparison_analysis.ipynb` — Synthèse et explicabilité

**Objectif.** Transformer une collection de résultats en conclusions défendables. C'est le notebook qui donne sa valeur au projet.

**Contenu.**

**a. Le tableau final.** Toutes les méthodes, avec accuracy, ROC-AUC et temps de calcul, en moyenne ± écart-type sur les 10 plis. Un diagramme en barres avec barres d'erreur complète le tableau.

**b. Significativité statistique.** Les écarts observés sont-ils réels ? Un test de Wilcoxon apparié sur les scores des 10 plis permet de déterminer si la différence entre deux méthodes est significative, ou si elle tient à la variance.

**c. Le duel WL contre GIN.** La comparaison centrale du projet. On trace l'accuracy du kernel WL avec `h` itérations face à celle du GIN avec `L` couches, pour `h = L` allant de 1 à 5. La théorie prédit un pouvoir discriminant équivalent ; l'expérience montre où les deux divergent en pratique, et pourquoi (le GIN apprend ses poids, le WL utilise un hachage fixe).

**d. Visualisation des représentations.** Projection t-SNE en 2D des vecteurs de molécules produits par le GIN, coloriés par classe. On compare avec la projection des features à la main, pour voir laquelle sépare le mieux les classes.

**e. Explicabilité.** Application de **GNNExplainer** à plusieurs molécules correctement classées comme mutagènes, afin d'identifier le sous-graphe responsable de la prédiction. La chimie connaît les motifs mutagènes, notamment les **groupes nitro (NO₂)** et certaines **amines aromatiques**. Si le modèle les retrouve sans supervision sur ces motifs, le résultat est concluant et très parlant en soutenance.

**f. Analyse des erreurs.** Quelles molécules sont mal classées par toutes les méthodes ? Ont-elles un point commun (très petites, très grosses, structure inhabituelle) ?

**g. Conclusion.** Quelle famille gagne, de combien, à quel coût. Dans quelles situations une méthode traditionnelle reste préférable : peu de données, besoin d'interprétabilité directe, pas de GPU disponible.

**Livrable.** Le tableau final, l'ensemble des figures, et la section « Résultats » du README.

---

## 6. Ordre d'exécution

Les notebooks ont une dépendance : le notebook 02 génère les plis utilisés par tous les suivants.

```
01_exploration          (indépendant)
02_handcrafted_features (génère data/processed/folds.npy)  ← à exécuter en premier
03_graph_kernels        (lit folds.npy)
04_anonymous_walks      (lit folds.npy)
05_gnn                  (lit folds.npy)
06_comparison_analysis  (lit results/metrics.csv et results/models/)
```

Les notebooks 03, 04 et 05 sont indépendants entre eux et peuvent être exécutés dans n'importe quel ordre.

**Stratégie de développement recommandée.** Chaque notebook commence par une cellule de configuration :

```python
DATASET = "MUTAG"        # 188 molécules, exécution en quelques secondes
# DATASET = "Mutagenicity"  # 4 337 molécules, résultats finaux
```

On développe et on déverminé sur MUTAG, puis on bascule sur Mutagenicity pour la campagne finale. Cette approche évite d'attendre plusieurs minutes à chaque correction de bug.

---

## 7. Résultats attendus

Ces ordres de grandeur, tirés de la littérature sur Mutagenicity, servent de repère pour détecter une erreur d'implémentation. Un score anormalement élevé est souvent le signe d'une fuite de données.

| Méthode | Accuracy attendue |
|---|---|
| Features à la main + RF | 0.70 – 0.75 |
| Graphlet Kernel + SVM | 0.70 – 0.74 |
| WL Kernel + SVM | 0.80 – 0.84 |
| Anonymous Walks + RF | 0.72 – 0.78 |
| GCN | 0.78 – 0.81 |
| GraphSAGE | 0.79 – 0.82 |
| GIN | 0.81 – 0.85 |

Le résultat intéressant n'est pas qu'un modèle gagne, mais que le **WL Kernel reste compétitif face aux GNN** tout en étant beaucoup plus rapide et sans aucun hyperparamètre d'optimisation. C'est une conclusion nuancée, bien plus convaincante qu'un simple « les GNN sont meilleurs ».

---

## 8. Dépendances

```
torch>=2.0
torch-geometric>=2.4
grakel>=0.1.10
networkx>=3.0
scikit-learn>=1.3
numpy
pandas
matplotlib
seaborn
jupyter
```

Aucun GPU n'est nécessaire : sur 4 337 molécules de petite taille, l'entraînement des GNN sur CPU reste de l'ordre de quelques minutes par pli.

---

## 9. Ce qui fait la qualité du projet

1. **Un protocole d'évaluation unique** pour toutes les méthodes, avec des plis partagés. C'est la première chose qu'un évaluateur vérifie.
2. **Le coût est mesuré**, pas seulement la performance. Un modèle qui gagne 2 points pour 50 fois plus de calcul n'est pas forcément le bon choix.
3. **Un lien explicite entre la théorie et l'expérience**, à travers la comparaison entre le kernel WL et le GIN.
4. **De l'explicabilité**, avec une validation par des connaissances chimiques externes au modèle.
5. **Des conclusions honnêtes**, y compris lorsque la méthode traditionnelle l'emporte. C'est ce qui distingue une analyse d'une démonstration.
