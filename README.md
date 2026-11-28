# MutagAI — les réseaux de neurones sur graphes valent-ils leur coût ?

Prédire la **mutagénicité** d'une molécule à partir de sa seule structure, en
comparant honnêtement deux familles de méthodes : les approches traditionnelles
de la théorie des graphes, et les réseaux de neurones sur graphes (GNN).

Une molécule est un graphe : les atomes sont les nœuds, les liaisons sont les
arêtes. La question du projet tient en une phrase :

> **Les GNN, qui apprennent eux-mêmes leur représentation, surpassent-ils les
> méthodes conçues à la main — et à quel coût de calcul ?**

La réponse obtenue est plus intéressante que celle qu'on attendait.

![Six molécules du jeu de données](results/figures/01_molecules_Mutagenicity.png)

---

## Le résultat

Neuf méthodes, 4 040 molécules, **les mêmes 10 découpages pour tout le monde**.

| Méthode | Famille | Accuracy | ROC-AUC | Temps |
|---|---|---|---|---|
| **WL Kernel + SVM** | traditionnelle | **0,833 ± 0,021** | **0,896 ± 0,019** | **13 s** |
| GIN | GNN | 0,811 ± 0,016 | 0,876 ± 0,024 | 1 935 s |
| GCN | GNN | 0,795 ± 0,020 | 0,860 ± 0,017 | 2 364 s |
| GraphSAGE | GNN | 0,785 ± 0,018 | 0,855 ± 0,021 | 2 109 s |
| Descripteurs à la main + SVM | traditionnelle | 0,770 ± 0,022 | 0,831 ± 0,026 | 68 s |
| Descripteurs à la main + RF | traditionnelle | 0,769 ± 0,028 | 0,843 ± 0,021 | 101 s |
| Anonymous Walks + RF | traditionnelle | 0,730 ± 0,024 | 0,816 ± 0,018 | 192 s |
| Anonymous Walks + LogReg | traditionnelle | 0,698 ± 0,020 | 0,771 ± 0,025 | 155 s |
| Graphlet Kernel + SVM | traditionnelle | 0,567 ± 0,006 | 0,611 ± 0,032 | 177 s |

*Prédire toujours « mutagène » donne 0,567. Tous les scores sont des moyennes
± écart-type sur 10 plis, jamais un score unique.*

![Comparaison de toutes les méthodes](results/figures/05_comparaison_Mutagenicity-connected.png)

**Trois conclusions.**

**1. Le kernel Weisfeiler-Lehman bat les trois GNN**, de 2 à 5 points — en
**150 fois moins de calcul**. Ce n'est pas une anomalie : Errica et al.
([*A Fair Comparison of GNNs for Graph Classification*](https://arxiv.org/abs/1912.09893),
ICLR 2020) montrent que sur les jeux moléculaires classiques, des méthodes
simples évaluées rigoureusement tiennent tête aux GNN.

**2. Les GNN apportent tout de même un gain réel** sur les descripteurs écrits
à la main : +1,5 à +4,1 points. Apprendre la représentation sert, mais
beaucoup moins que la littérature ne le laisse croire.

**3. Le GIN gagne chez les GNN pour la raison prévue par la théorie.** C'est
la seule architecture qui **somme** ses voisins plutôt que de les moyenner, et
c'est la seule pour laquelle la validation choisit majoritairement le pooling
par somme (6 fois sur 10, contre 0 fois sur 10 pour le GCN). La somme est
injective là où la moyenne perd le nombre de voisins : c'est précisément ce qui
rapproche le GIN du test de Weisfeiler-Lehman. Personne n'a soufflé ce choix au
modèle — il a été fait pli par pli, sur la validation.

---

## Ce qui rend ces chiffres comparables

Un tableau de scores ne vaut que par le protocole qui l'a produit. Trois
décisions font tout le travail ici.

**Les 10 plis sont générés une seule fois et partagés par les neuf méthodes.**
Ils sont écrits sur disque par le notebook 02 et relus par tous les autres.
Sans cela, comparer 0,833 et 0,811 n'aurait aucun sens : l'écart pourrait venir
du découpage, pas de la méthode.

**Chaque pli a trois rôles, pas deux.** Le train entraîne, la **validation**
choisit les hyperparamètres et déclenche l'early stopping, le **test** n'est
touché qu'une seule fois. Aucun hyperparamètre n'a jamais vu le test.

**La fuite de données a été testée, pas supposée.** En mélangeant les
étiquettes au hasard, la ROC-AUC tombe à **0,503** — exactement le hasard. Si
une fuite existait, le modèle resterait au-dessus.

Deux vérifications supplémentaires valent d'être mentionnées :

- **Le calcul transductif du kernel WL a été comparé au calcul strictement
  inductif** : écart maximal de `0,000e+00`. Le vocabulaire de couleurs
  construit en voyant les graphes de test ne gonfle donc pas les scores.
- **38 molécules du fichier d'origine sont corrompues** (jusqu'à 417 atomes
  pour 112 liaisons, soit des centaines d'atomes isolés). Le notebook 01 les
  met au jour. Le projet travaille sur les **4 040 molécules d'un seul tenant**,
  ce qui les écarte automatiquement.

---

## L'interface de démonstration

```bash
streamlit run app/app.py
```

Choisir une molécule, la voir dessinée, et lire la réponse des quatre modèles
côte à côte : probabilité, verdict, et **temps de calcul**.

Deux choix qui comptent :

- L'interface ne propose que les **404 molécules de test d'un pli fixé**. Les
  quatre modèles ont appris sur les 3 272 autres et n'ont jamais vu celles-ci.
  Une démonstration qui prédit sur ses propres molécules d'entraînement montre
  une mémorisation, pas une prédiction.
- Le chronomètre révèle un **renversement** : le kernel WL, le plus précis du
  projet, met environ 6 fois plus de temps qu'un GIN par molécule. Un GNN est
  autonome — ses 26 000 poids suffisent. Le kernel WL n'a pas de représentation
  compacte : pour juger une molécule, il doit la comparer aux 3 272 molécules
  d'entraînement, qu'il faut donc livrer avec le modèle. **Le modèle qui gagne
  au tableau des scores est celui qu'on choisirait en dernier pour une API.**

---

## Les méthodes, une par famille

| Famille | Principe | Notebook |
|---|---|---|
| **Descripteurs à la main** | 26 mesures calculées sur le graphe (degrés, clustering, nombre cyclomatique, diamètre, comptage par type d'atome) | `02` |
| **Graph kernels** | Comparer les graphes sans les représenter : Graphlet (sous-graphes échantillonnés) et Weisfeiler-Lehman (raffinement de couleurs) | `03` |
| **Embeddings de graphes** | Anonymous walks, dont le nombre d'échantillons est fixé par la borne théorique `m = ⌈(2/ε²)(ln(2^η − 2) − ln δ)⌉` | `04` |
| **GNN** | Message passing puis global pooling : GCN, GraphSAGE, GIN | `05` |

Une **analyse critique** figure dans le notebook 04 : moyenner des embeddings
node2vec ne peut pas fonctionner ici. node2vec serait entraîné séparément sur
chaque molécule, et son objectif est invariant par rotation — `ZQ` est une
solution aussi bonne que `Z` pour toute matrice orthogonale `Q`. Les espaces
obtenus ne sont donc pas comparables d'une molécule à l'autre. La démonstration
numérique est dans le notebook : deux embeddings de **la même** molécule ont une
similarité cosinus de −0,059, à peine distinguable des −0,015 obtenus entre
molécules différentes.

---

## Reproduire

```bash
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

Les notebooks s'exécutent **dans l'ordre** : le 02 génère les plis que tous les
autres relisent.

```
01_exploration            indépendant — travaille sur le jeu complet (4 337)
02_handcrafted_features   ← à lancer en premier : génère les plis partagés
03_graph_kernels
04_anonymous_walks
05_gnn
```

Entraîner les trois GNN demande environ **1 h 50 sur CPU**. Les résultats sont
mis en cache sur disque (`data/processed/gnn_*.pt`) : une réexécution du
notebook 05 prend quelques secondes et n'a pas besoin de GPU.

Testé avec Python 3.12 sur CPU uniquement. Toutes les graines sont fixées.

---

## Structure

```
src/                 logique réutilisable, aucun code dupliqué entre notebooks
  data.py            chargement, alignement PyG ⇄ NetworkX ⇄ GraKeL
  evaluation.py      plis partagés, protocole de validation croisée, métriques
  features.py        les 26 descripteurs calculés à la main
  kernels.py         Graphlet et Weisfeiler-Lehman
  anonymous_walks.py vocabulaire, borne d'échantillonnage, embedding
  models.py          GCN, GraphSAGE, GIN sur une ossature commune
  train.py           entraînement d'un pli, early stopping, validation croisée
  plotting.py        style et palette communs à toutes les figures
notebooks/           01 à 05, exécutés, sorties conservées
app/                 interface Streamlit (inference.py testable sans serveur)
results/             metrics.csv, fold_scores.csv, figures/, models/
COURS.md             support de cours : la théorie derrière chaque méthode
ARCHITECTURE.md      cahier des charges du projet
```

---

## Limites assumées

- **Les GNN sont sous-entraînés.** Le plafond de 100 epochs coupe avant
  convergence pour le GCN et le GraphSAGE. Leurs scores sont des bornes basses.
- **La grille d'hyperparamètres des GNN est réduite au pooling.** Explorer en
  plus la profondeur et la dimension cachée représenterait des dizaines
  d'heures de CPU.
- **Les types de liaison ne sont pas exploités.** Les GNN n'utilisent que le
  type d'atome, alors que le jeu de données fournit simple / double / triple.
  C'est la piste d'amélioration la plus évidente.
- **Les graines fixées ne suffisent pas pour un GNN.** Un réentraînement
  identique du GCN a donné 0,7938 au lieu de 0,7953 : l'ordre d'accumulation
  des sommes flottantes dans le message passing n'est pas déterministe sur CPU.
  L'écart reste très inférieur à l'écart-type entre plis (0,020), mais il
  interdit d'annoncer une quatrième décimale.

**À venir.** Un notebook de synthèse (`06`) ajoutera le test de Wilcoxon
apparié entre méthodes, le duel WL(h) contre GIN(L) pour h = L de 1 à 5, une
projection t-SNE des représentations apprises, et l'analyse des molécules
ratées par toutes les méthodes.

---

## Données

[Mutagenicity](https://chrsmrrs.github.io/datasets/docs/datasets/), via
TUDataset — 4 337 composés étiquetés mutagène / non mutagène par test d'Ames,
dont 4 040 d'un seul tenant. Le jeu est téléchargé automatiquement au premier
lancement.
