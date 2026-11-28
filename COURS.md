# Support de cours — Graph Machine Learning appliqué à la toxicité moléculaire

> Document de révision. Il explique **tout ce qu'il faut comprendre** pour
> suivre les notebooks du projet et défendre les choix techniques à l'oral.
> Aucun prérequis en théorie des graphes.

**Comment l'utiliser.** Lis la section correspondant au notebook sur lequel tu
travailles. Les notebooks renvoient ici pour la théorie ; ils ne gardent que
le code et les résultats.

| Section | Notebook |
|---|---|
| 1 à 3 | 01 — exploration |
| 4 | 02 — features à la main |
| 5 | 03 — graph kernels |
| 6 | 04 — anonymous walks |
| 7 et 8 | 05 — GNN |
| 9 | 06 — comparaison |

---

## 1. Un graphe, c'est quoi ?

Un **graphe** est un ensemble de points reliés par des traits.

- les points sont les **nœuds** (ou sommets) ;
- les traits sont les **arêtes** (ou liens).

C'est tout. Un réseau social est un graphe (nœuds = personnes, arêtes =
amitiés). Une carte routière est un graphe (nœuds = villes, arêtes = routes).

### Une molécule est un graphe

| Dans la molécule | Dans le graphe |
|---|---|
| un atome (C, N, O…) | un **nœud** |
| une liaison chimique | une **arête** |
| le type de l'atome | un **attribut de nœud** |
| le type de liaison (simple, double…) | un **attribut d'arête** |

### Le vocabulaire minimal

**Le degré d'un nœud** est son nombre de voisins. Dans une molécule, c'est le
nombre de liaisons de l'atome. Un hydrogène a toujours un degré de 1, un
carbone va jusqu'à 4.

**Un graphe connexe** est un graphe où l'on peut aller de n'importe quel nœud
à n'importe quel autre en suivant les arêtes. Une molécule normale est
connexe. Si elle est en deux morceaux séparés, c'est un sel ou un mélange —
ou une erreur dans les données.

**Un cycle** est un chemin qui revient à son point de départ. Dans une
molécule, c'est un anneau (le benzène est un cycle de 6 carbones). Le
**nombre cyclomatique** compte les cycles indépendants :

```
nombre de cycles = (nombre d'arêtes) − (nombre de nœuds) + (nombre de morceaux)
```

**Le coefficient de clustering** d'un nœud mesure à quel point ses voisins
sont eux-mêmes voisins entre eux. Dans une molécule, il est presque toujours
nul, parce qu'un cycle à 3 atomes est chimiquement tendu et rare. Retiens
cette exception : les rares molécules qui en contiennent (époxydes,
aziridines) sont souvent toxiques.

**La matrice d'adjacence** est une autre façon d'écrire un graphe : un tableau
carré où la case (i, j) vaut 1 si les nœuds i et j sont reliés, 0 sinon.

---

## 2. Le problème posé : classifier des graphes

Il y a trois grandes tâches en Graph ML. Il faut savoir les distinguer.

| Tâche | Exemple | Ce qu'on prédit |
|---|---|---|
| Niveau **nœud** | ce compte Twitter est-il un robot ? | une étiquette par nœud |
| Niveau **arête** | ces deux personnes vont-elles se connaître ? | une étiquette par arête |
| Niveau **graphe** | cette molécule est-elle toxique ? | **une étiquette par graphe entier** |

Notre projet est une **classification de graphes**. Chaque molécule reçoit une
seule étiquette : mutagène (1) ou non (0).

C'est important, parce que cela crée une difficulté propre : il faut
transformer un graphe entier — de taille variable, sans ordre naturel entre
ses nœuds — en **un seul vecteur de taille fixe**. Toutes les méthodes du
projet ne sont que des réponses différentes à cette même question.

### La difficulté de fond : l'invariance par permutation

Les atomes d'une molécule n'ont pas de numéro « naturel ». Si je renumérote
les atomes, c'est toujours la même molécule. Une bonne représentation doit
donc donner **exactement le même vecteur** avant et après renumérotation.

C'est le critère qui sépare les bonnes méthodes des mauvaises, et il revient
dans tout le projet.

---

## 3. Évaluer honnêtement

Cette partie n'est pas de la théorie des graphes, mais c'est elle qu'un
évaluateur vérifie en premier.

### La validation croisée

On ne peut pas entraîner et tester un modèle sur les mêmes molécules : il
suffirait de les apprendre par cœur. On découpe donc le dataset en **10 plis**
(10 paquets). Dix fois de suite :

- 9 paquets servent à l'entraînement,
- 1 paquet sert au test.

Chaque molécule est testée exactement une fois. On obtient 10 scores, et on
rapporte leur **moyenne ± écart-type**. L'écart-type dit à quel point le
résultat est stable ; un score seul ne veut rien dire.

**Stratifié** signifie que chaque paquet contient la même proportion de
molécules toxiques que le dataset entier.

### Les trois rôles : train, validation, test

Dans ce projet, chaque pli découpe les données en **trois** :

| Rôle | Utilité |
|---|---|
| **train** | ajuster les paramètres du modèle |
| **validation** | choisir les hyperparamètres (profondeur, C, nombre de couches…) |
| **test** | mesurer la performance, une seule fois, tout à la fin |

Pourquoi trois et pas deux ? Parce que choisir un hyperparamètre en regardant
le test revient à utiliser le test pour apprendre. Le score obtenu serait
alors optimiste.

### La fuite de données

Une **fuite** (*data leakage*) est le cas où une information du test se
retrouve dans l'entraînement. Le score devient trop beau, et le modèle
s'effondre en vrai usage.

Les fuites classiques :

- **standardiser sur tout le dataset.** La moyenne et l'écart-type utilisés
  pour normaliser doivent être calculés **sur le train seul**. Sinon, des
  informations du test passent dans la préparation.
- **choisir un hyperparamètre sur le test** (voir ci-dessus).
- **utiliser des plis différents selon les méthodes**, ce qui rend la
  comparaison invalide.

**Le test décisif.** On mélange les étiquettes au hasard, on garde tout le
reste identique, et on réentraîne. S'il n'y a pas de fuite, le modèle ne peut
rien apprendre : la ROC-AUC doit tomber à 0,50. Dans ce projet, elle donne
**0,503 ± 0,032** — le pipeline est sain.

### Les deux métriques

**L'accuracy** est le pourcentage de bonnes réponses. Simple, mais trompeuse
si les classes sont déséquilibrées : avec 95 % de molécules saines, répondre
toujours « saine » donne 95 %.

**La ROC-AUC** mesure la capacité à **ordonner** les molécules de la moins à
la plus suspecte. Elle vaut 0,5 pour un modèle au hasard et 1,0 pour un modèle
parfait. Elle ne dépend pas du seuil de décision, ce qui la rend plus stable.

Ici les classes sont presque équilibrées (56,7 % / 43,3 %), donc les deux sont
utilisables. On rapporte les deux.

### Le coût fait partie du résultat

Un modèle qui gagne 2 points pour 50 fois plus de calcul n'est pas forcément
le bon choix. On chronomètre donc :

- la **préparation** (calcul des features, de la matrice de similarité…) ;
- l'**entraînement** (apprentissage et prédiction sur les 10 plis).

**Une précaution à connaître.** Ces temps sont des **temps réels**, mesurés
au chronomètre : ils dépendent de ce que fait la machine par ailleurs. Lors
d'une exécution du projet, le Graphlet Kernel a été mesuré à 3 413 s parce
qu'un autre calcul occupait le processeur — contre 170 s en conditions
normales, pour un résultat identique au millième près. Les **ordres de
grandeur** entre méthodes (secondes contre minutes) sont solides ; un rapport
précis comme « quatorze fois plus cher » n'a de sens que si tout a été mesuré
dans les mêmes conditions — d'une exécution à l'autre, les temps de ce projet
varient d'environ 30 %.

---

## 4. Famille A — les features calculées à la main

### L'idée

C'est la méthode la plus directe. On décide **soi-même** de ce qui est
important, on le mesure, et on obtient un vecteur de nombres par molécule.
Ensuite, on branche n'importe quel modèle de machine learning classique.

Dans ce projet, 26 mesures par molécule :

| Famille | Mesures |
|---|---|
| taille | nombre d'atomes, de liaisons, densité |
| degrés | moyenne, maximum, écart-type |
| cycles | nombre cyclomatique |
| distances | diamètre, plus court chemin moyen |
| clustering | coefficient moyen, nombre de triangles |
| chimie | un comptage par type d'atome (n_C, n_N, n_O…) |

### Comment on sait quelle mesure compte

Deux façons de mesurer l'importance d'une variable, qui ne disent **pas** la
même chose.

**L'importance par impureté** (celle que donne `feature_importances_`)
regarde, à l'intérieur des arbres, de combien chaque variable aide à séparer
les classes. Problème : elle **favorise les variables continues**. Une mesure
comme le plus court chemin moyen prend des centaines de valeurs différentes,
donc offre des centaines de découpes possibles ; un comptage d'azote qui vaut
souvent 0, 1 ou 2 en offre trois. La première paraît plus importante qu'elle
ne l'est.

**L'importance par permutation** mélange les valeurs d'une variable dans le
**jeu de test** et regarde de combien le score chute. Elle répond à la vraie
question : « cette variable aide-t-elle à généraliser ? »

Dans le projet, les deux se contredisent franchement :

| Variable | Impureté | Permutation |
|---|---|---|
| `deg_std` | 0,143 (1ᵉʳ) | 0,050 (3ᵉ) |
| `n_N` (azote) | 0,097 (4ᵉ) | **0,088 (1ᵉʳ)** |

La permutation place l'azote en tête — ce que la chimie prédisait, puisque les
groupes nitro (un azote et deux oxygènes) sont des motifs toxiques connus.

### La limite de l'approche

Chaque molécule est résumée par 26 nombres **globaux**. Deux molécules de même
taille, même composition et même nombre de cycles sont donc indiscernables,
même si leurs atomes sont agencés tout autrement.

Or la toxicité dépend d'un **motif local** : un groupe nitro accroché à un
anneau. Les moyennes calculées sur toute la molécule effacent précisément ce
genre d'information.

**Résultat du projet : 0,770 d'accuracy.** C'est la barre à battre.

---

## 5. Famille B — les graph kernels

### L'idée : comparer sans représenter

Un **kernel** (noyau) est une fonction qui donne la **similarité** entre deux
objets : `k(G, G')` est un nombre d'autant plus grand que les deux graphes se
ressemblent.

L'astuce est qu'on n'a jamais besoin de construire le vecteur d'une molécule.
Il suffit de remplir la **matrice de Gram** : un tableau carré où la case
(i, j) contient la similarité entre les molécules i et j. Un SVM sait
travailler directement avec ce tableau (`kernel="precomputed"`).

**La normalisation.** On divise chaque similarité par la racine du produit des
similarités de chaque molécule avec elle-même :

```
k_normalisé(G, G') = k(G, G') / √( k(G,G) × k(G',G') )
```

C'est l'équivalent d'un cosinus : le résultat est entre 0 et 1, et une
molécule a une similarité de 1 avec elle-même. Indispensable ici, car les
molécules vont de 4 à 98 atomes — sans cela, les grosses molécules auraient
mécaniquement les plus fortes similarités.

### 5.1 Le Graphlet Kernel

**Un graphlet** est un petit sous-graphe. Pour k = 4, c'est tout motif à 4
nœuds : un carré, une étoile, un chemin, un triangle avec une patte…

**Le principe.** On compte combien de fois chaque motif apparaît dans la
molécule. Cela donne un histogramme — le *bag of graphlets*. La similarité
entre deux molécules est le produit scalaire de leurs histogrammes.

**Le problème du coût.** Énumérer tous les sous-graphes à k nœuds d'un graphe
à n nœuds demande de parcourir toutes les combinaisons, soit un coût en
**O(n^k)**. Pour 30 atomes et k = 4, cela fait déjà 27 405 sous-graphes par
molécule.

**La solution.** On **échantillonne** : on tire au hasard un nombre fixe de
sous-graphes (500 ici) au lieu de tous les énumérer. La distribution estimée
approche la vraie.

**La limite décisive.** Le Graphlet Kernel **ignore les types d'atomes**. Il ne
voit que la forme. Un cycle de 6 carbones et un cycle contenant un azote lui
sont identiques.

**Résultat du projet : 0,567** — c'est-à-dire exactement le score d'un modèle
qui répondrait toujours la même chose. Le kernel échoue complètement, pour
deux raisons mesurées dans le notebook 03 :

1. les hydrogènes explicites (44 % des atomes, tous de degré 1) rendent toutes
   les molécules topologiquement semblables : la similarité moyenne entre deux
   molécules est de 0,95 ;
2. l'absence d'étiquettes chimiques, comme expliqué ci-dessus.

Sur MUTAG, qui n'a pas d'hydrogènes explicites, le même kernel atteint 0,751.

### 5.2 Le Weisfeiler-Lehman Kernel

C'est **la** méthode traditionnelle à comprendre. Elle est au cœur du projet.

#### L'algorithme du color refinement

Au départ, chaque atome reçoit une **couleur** : son type chimique. Puis, à
chaque tour :

> la nouvelle couleur d'un atome = un résumé (un « hachage ») de
> **sa couleur actuelle** + **l'ensemble des couleurs de ses voisins**.

Après `h` tours, la couleur d'un atome résume tout son voisinage jusqu'à la
distance `h`.

#### Exemple déroulé à la main

Prenons une molécule minuscule : `O = C — N`

**Tour 0** (couleur = type d'atome) :

| Atome | Couleur |
|---|---|
| O | `O` |
| C | `C` |
| N | `N` |

**Tour 1** (on ajoute les voisins, triés) :

| Atome | Sa couleur + ses voisins | Nouvelle couleur |
|---|---|---|
| O | `O` + {`C`} | `A` |
| C | `C` + {`O`, `N`} | `B` |
| N | `N` + {`C`} | `D` |

**Tour 2** :

| Atome | Sa couleur + ses voisins | Nouvelle couleur |
|---|---|---|
| O | `A` + {`B`} | `E` |
| C | `B` + {`A`, `D`} | `F` |
| N | `D` + {`B`} | `G` |

On voit le mécanisme : la couleur de O au tour 2 encode « je suis un oxygène,
relié à un carbone, lui-même relié à un azote ». Le voisinage s'élargit d'un
cran à chaque tour.

#### La représentation finale

Une molécule est décrite par **l'histogramme de toutes les couleurs
apparues, à tous les tours de 0 à h** — pas seulement au dernier. C'est le
*bag of colors*. La similarité est le produit scalaire de ces histogrammes :
elle compte combien de couleurs deux molécules ont en commun.

#### Pourquoi c'est rapide

Chaque tour parcourt une fois chaque arête. Le coût est donc **linéaire** en
le nombre d'arêtes, contre O(n^k) pour le Graphlet. Dans le projet : **environ
2 secondes** pour les 4 040 molécules, contre près de 3 minutes pour le
Graphlet.

#### Le choix de h : l'expérience clé

| h | Accuracy | Similarité moyenne entre 2 molécules |
|---|---|---|
| 1 | 0,779 | 0,844 |
| 2 | 0,832 | 0,748 |
| 3 | 0,833 | 0,677 |
| 4 | 0,833 | 0,622 |
| 5 | 0,830 | 0,577 |

**Lecture.** Deux tours suffisent déjà. Pourquoi ? Parce qu'il faut à peu près
deux crans de voisinage pour qu'une couleur résume un groupe fonctionnel
entier — un azote, ses deux oxygènes, et l'anneau qui les porte.

**Pourquoi ça sature, et pourquoi ça finirait par se dégrader.** Regarde la
troisième colonne : plus `h` augmente, plus les couleurs se **spécialisent**,
et moins deux molécules ont de couleurs en commun. À la limite, chaque
molécule n'aurait que des couleurs uniques, la similarité tomberait à zéro
partout, et le SVM n'aurait plus rien pour généraliser.

**Résultat du projet : 0,833 d'accuracy en une quinzaine de secondes.** C'est la meilleure
méthode traditionnelle, et de loin la moins chère.

#### Le calcul transductif est-il de la triche ?

La matrice de Gram est calculée sur **toutes** les molécules d'un coup, test
compris. Le vocabulaire de couleurs est donc construit en ayant « vu » le test.
Est-ce une fuite ?

**Non, et c'est démontrable.** Une couleur qui n'apparaît que dans des
molécules de test contribue aux similarités test ↔ test, mais vaut **zéro**
dans toute similarité test ↔ train. Or le SVM n'utilise jamais que
`K[train, train]`, `K[val, train]` et `K[test, train]`. Les couleurs propres
au test n'entrent donc dans aucune valeur réellement utilisée.

Le notebook 03 le vérifie en recalculant le kernel sur le train seul : les
deux matrices sont identiques, avec un écart maximal de **0,000e+00**.

---

## 6. Famille C — les embeddings de graphes

### Le problème : node2vec ne marche pas ici

Le cours propose trois approches pour représenter un graphe entier. La
première consiste à calculer un vecteur par nœud (avec node2vec), puis à en
faire la moyenne.

**Cette approche est inapplicable à une classification de graphes**, et c'est
important de savoir l'expliquer.

node2vec apprend des vecteurs **à l'intérieur d'un graphe donné**. Ici, nous
avons 4 040 graphes séparés : il faudrait entraîner 4 040 modèles
indépendants.

Or l'objectif de node2vec ne dépend de la matrice d'embedding `Z` qu'à travers
des **produits scalaires** entre vecteurs. Si `Q` est une rotation :

```
(Z Q)(Z Q)ᵀ  =  Z Q Qᵀ Zᵀ  =  Z Zᵀ
```

Donc `Z` et `ZQ` sont **deux solutions aussi bonnes l'une que l'autre**. Rien
dans l'objectif ne permet de choisir : c'est l'initialisation aléatoire qui
décide, différemment pour chaque molécule.

Conséquence : la dimension 3 du modèle de la molécule A n'a aucun rapport avec
la dimension 3 du modèle de la molécule B. Comparer leurs moyennes revient à
comparer des mesures exprimées dans des repères tirés au hasard.

**Mesuré dans le notebook 04**, sur 40 molécules : avec deux solutions
également optimales, une **même** molécule obtient un cosinus de −0,059 avec
elle-même. Entre molécules différentes : −0,015. Autrement dit, une molécule
ne se ressemble pas plus à elle-même qu'à n'importe quelle autre.

### La solution : les anonymous walks

**Une marche aléatoire** part d'un atome au hasard et saute de voisin en
voisin, au hasard.

**L'anonymisation** remplace chaque atome par son **rang de première visite** :

| Marche réelle | Ce qu'on retient | Motif anonyme |
|---|---|---|
| `A → B → C → B` | A=1ᵉʳ vu, B=2ᵉ, C=3ᵉ, B déjà vu | `1 2 3 2` |
| `X → Y → Z → Y` | X=1ᵉʳ, Y=2ᵉ, Z=3ᵉ, Y déjà vu | `1 2 3 2` |
| `A → B → A → C` | | `1 2 1 3` |

Les deux premières marches donnent le même motif : c'est bien le même
comportement — avancer, avancer, revenir — décrit sans les noms.

Le motif `1232` a donc **le même sens dans n'importe quelle molécule**. La
représentation est **canonique** : aucun alignement entre molécules n'est
nécessaire, et renuméroter les atomes ne change rien. C'est exactement ce qui
manquait à node2vec.

Une molécule est alors décrite par la **distribution de probabilité** de ses
motifs : quelle fraction de ses marches donne `1232`, quelle fraction donne
`1234`, etc.

### Combien de marches simuler ?

Le nombre de motifs possibles de longueur `l` est le **nombre de Bell** `B_l` :

| l | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| motifs possibles | 2 | 5 | 15 | 52 | 203 | 877 | 4 140 |

Le cours donne la borne qui relie le nombre de marches `m` à l'erreur tolérée
`ε` et à la confiance `1 − δ` :

```
m = ⌈ (2 / ε²) × ( ln(2^η − 2) − ln δ ) ⌉
```

où `η` est le nombre de motifs possibles. Comme `ln(2^η)` vaut `η × ln 2`, le
nombre de marches croît **linéairement en η**, donc comme un nombre de Bell :

| l | marches requises (ε=0,1, δ=0,05) |
|---|---|
| 4 | 2 679 |
| 5 | 7 808 |
| 6 | 28 741 |
| 7 | **122 178** |
| 8 | **574 526** |

C'est la formule, et non le goût, qui impose de s'arrêter à l = 6.

**Résultat du projet : 0,730 d'accuracy.** Mieux que le Graphlet (0,567), mais
sous la baseline à la main (0,770) — et pour la même raison que le Graphlet :
les motifs ne disent **rien des atomes traversés**.

Détail notable : la courbe en `l` **ne sature pas** (0,608 → 0,694 → 0,714 →
0,730). C'est le coût, et non l'information, qui arrête la méthode.

### Les trois limites des embeddings shallow

Le cours les énonce, et le projet les illustre :

1. **pas de partage de paramètres** : un modèle par graphe, rien n'est
   réutilisé d'une molécule à l'autre ;
2. **nature transductive** : impossible de traiter un graphe jamais vu sans
   tout réentraîner ;
3. **impossibilité d'exploiter les attributs de nœuds** : le type d'atome est
   ignoré.

Les GNN répondent aux trois d'un coup.

---

## 7. Famille D — les réseaux de neurones sur graphes (GNN)

### L'idée : le message passing

Un GNN ne mémorise pas un vecteur par nœud. Il apprend une **fonction**,
partagée par tous les graphes, qui met à jour la représentation d'un atome à
partir de celle de ses voisins.

Une couche de GNN fait deux choses :

1. **agréger** les vecteurs des voisins en un seul vecteur ;
2. **combiner** ce résumé avec le vecteur de l'atome lui-même, puis appliquer
   une transformation apprise.

```
h_v ← MISE_À_JOUR( h_v , AGRÉGER({ h_u : u voisin de v }) )
```

Empiler `L` couches, c'est laisser l'information remonter de `L` crans de
distance. **C'est exactement le color refinement du WL** — à ceci près que les
poids sont appris au lieu d'être un hachage fixe.

L'agrégation doit être **invariante à l'ordre** des voisins (somme, moyenne,
maximum), puisqu'un atome n'a pas de « premier voisin ».

### Du nœud au graphe : le global pooling

Après les couches de message passing, chaque atome a son vecteur. Pour obtenir
**un seul vecteur par molécule**, on agrège tous les atomes :

- **somme** : sensible à la taille de la molécule, conserve le compte ;
- **moyenne** : insensible à la taille ;
- **maximum** : retient le motif le plus marqué.

Puis un petit réseau classique (MLP) produit la prédiction.

### Les trois architectures du projet

| Modèle | Agrégation | Particularité |
|---|---|---|
| **GCN** | moyenne normalisée des voisins | le modèle de référence ; mélange le nœud et ses voisins |
| **GraphSAGE** | agrège les voisins, puis **concatène** avec le nœud | préserve mieux l'information propre à l'atome |
| **GIN** | **somme** des voisins, puis un MLP | atteint le pouvoir de discrimination du test WL |

**Pourquoi la somme plutôt que la moyenne ?** Prenons un atome avec 3 voisins
carbone, et un autre avec 6 voisins carbone. La **moyenne** donne le même
résultat dans les deux cas : l'information du nombre est perdue. La **somme**
les distingue. C'est le point clé de l'article qui a introduit le GIN : parmi
les agrégations simples, seule la somme est **injective**, c'est-à-dire qu'à
deux voisinages différents elle associe deux résultats différents.

---

## 8. Le lien WL ↔ GIN : le cœur du projet

C'est la comparaison la plus intéressante à défendre à l'oral.

### Ce que dit la théorie

| Weisfeiler-Lehman | GIN |
|---|---|
| `h` tours de raffinement | `L` couches de message passing |
| couleur = hachage **fixe** du voisinage | vecteur = fonction **apprise** du voisinage |
| agrégation : multi-ensemble des couleurs | agrégation : **somme** des vecteurs |
| non supervisé | supervisé, entraîné sur les étiquettes |

Le résultat théorique : **un GNN ne peut pas distinguer plus de graphes que
le test WL**, et le GIN atteint cette borne. Le WL est donc le plafond, et le
GIN le modèle neuronal qui le touche.

### Ce que l'expérience doit montrer

Si la théorie dit qu'ils ont le même pouvoir de discrimination, pourquoi les
scores différeraient-ils ?

Parce que « distinguer » et « généraliser » sont deux choses différentes :

- le WL utilise un **hachage fixe** : deux voisinages différents donnent deux
  couleurs différentes, mais deux voisinages *presque* identiques donnent deux
  couleurs **sans aucun rapport**. Il n'y a pas de notion de proximité ;
- le GIN **apprend** ses poids : deux voisinages semblables obtiennent des
  vecteurs proches, et le modèle peut généraliser de l'un à l'autre.

En contrepartie, le GIN doit apprendre ses poids à partir des données, ce qui
demande des exemples et du temps de calcul. Le WL n'a aucun paramètre à
apprendre.

**C'est la question centrale du projet** : ce que l'apprentissage apporte
réellement par rapport à un hachage fixe, et à quel prix.

---

## 9. Lire les résultats du projet

### Le tableau complet

Sur les 4 040 molécules connexes de Mutagenicity, mêmes 10 paquets pour tout
le monde.

| Méthode | Famille | Accuracy | ROC-AUC | Coût |
|---|---|---|---|---|
| **WL Kernel + SVM** | traditionnelle | **0,833 ± 0,021** | **0,896 ± 0,019** | **13 s** |
| GIN | GNN | 0,811 ± 0,016 | 0,876 ± 0,024 | 1 935 s |
| GCN | GNN | 0,795 ± 0,020 | 0,860 ± 0,017 | 2 364 s |
| GraphSAGE | GNN | 0,785 ± 0,018 | 0,855 ± 0,021 | 2 109 s |
| Features à la main + SVM | traditionnelle | 0,770 ± 0,022 | 0,831 ± 0,026 | 68 s |
| Features à la main + RF | traditionnelle | 0,769 ± 0,028 | 0,843 ± 0,021 | 101 s |
| Anonymous Walks + RF | traditionnelle | 0,730 ± 0,024 | 0,816 ± 0,018 | 192 s |
| Anonymous Walks + LogReg | traditionnelle | 0,698 ± 0,020 | 0,771 ± 0,025 | 155 s |
| Graphlet Kernel + SVM | traditionnelle | 0,567 ± 0,006 | 0,611 ± 0,032 | 177 s |

*Baseline (toujours répondre « mutagène ») : 0,567.*

### Les trois leçons à retenir

**1. La méthode la plus performante est la moins chère.** Le WL devance les
descripteurs écrits à la main de 6 points, et le meilleur GNN de 2 points, en
13 secondes — contre 100 secondes pour les descripteurs et plus de 1 900 pour
un GNN, soit **150 fois moins de calcul**. Ce n'est pas l'intuition habituelle
« mieux = plus cher ».

**2. Ignorer les types d'atomes coûte très cher.** Les deux dernières
méthodes du tableau — Graphlet et anonymous walks — sont exactement les deux
méthodes **purement topologiques**. Elles ne regardent que la forme. Or le
notebook 02 montre que le simple comptage d'azote est le descripteur le plus
utile de tous.

**3. Un bon résultat sur un petit dataset ne prouve rien.** Sur MUTAG (188
molécules), les anonymous walks atteignent 0,852 et dominent toutes les autres
méthodes. Sur Mutagenicity (4 040 molécules), elles tombent à 0,730 et passent
quatrièmes. Rien n'a changé dans la méthode, seulement les données.

**4. Les GNN apportent quelque chose, mais pas la révolution annoncée.** Les
trois architectures battent les descripteurs écrits à la main (+1,5 à
+4,1 points) : apprendre la représentation est donc réellement utile. Mais
aucune ne rattrape le kernel WL. Ce résultat n'est pas une anomalie du
projet : Errica et al. (2020) montrent que sur les jeux moléculaires
classiques, des méthodes simples évaluées *honnêtement* tiennent tête aux
GNN — et que beaucoup de publications à l'avantage des GNN reposaient sur un
protocole d'évaluation trop permissif. Deux réserves à garder en tête : les
GNN sont ici sous-entraînés (plafond de 100 epochs sur CPU) et n'exploitent
que le type d'atome, pas le type de liaison.

**5. Le GIN gagne chez les GNN, pour la raison que la théorie prévoyait.**
C'est la seule architecture qui **somme** ses voisins, et la validation
choisit le pooling par somme 6 fois sur 10 pour lui — alors qu'elle choisit
la moyenne 10 fois sur 10 pour le GCN, qui moyenne déjà dans ses couches.
Personne n'a soufflé ce choix au modèle : il a été fait pli par pli, sur la
validation. C'est la confirmation expérimentale du lien WL ↔ GIN de la
section 8.

### Pourquoi on a filtré le dataset

Le notebook 01 découvre deux anomalies :

- 7 % des molécules sont en plusieurs morceaux (sels, complexes) ;
- 38 molécules sont **abîmées dans le fichier d'origine** : elles comptent
  jusqu'à 417 atomes mais pas plus de 112 liaisons, ce qui laisse des
  centaines d'atomes totalement isolés.

Le projet travaille donc sur les **4 040 molécules d'un seul tenant**. Ce
filtrage écarte automatiquement les 38 molécules abîmées, et il a en prime
divisé par trois le temps de calcul des features (28 s au lieu de 75 s).

---

## 10. Glossaire

| Terme | Définition courte |
|---|---|
| **Accuracy** | pourcentage de bonnes réponses |
| **Anonymous walk** | marche aléatoire décrite par les rangs de première visite |
| **Arête** | lien entre deux nœuds ; ici, une liaison chimique |
| **Color refinement** | procédé du WL : la couleur d'un nœud intègre celles de ses voisins |
| **Connexe** | graphe d'un seul tenant |
| **Degré** | nombre de voisins d'un nœud |
| **Fuite de données** | information du test qui passe dans l'entraînement |
| **Global pooling** | agrégation de tous les nœuds en un vecteur de graphe |
| **Graphlet** | petit sous-graphe (3 ou 4 nœuds) |
| **Kernel** | fonction de similarité entre deux objets |
| **Matrice de Gram** | tableau de toutes les similarités deux à deux |
| **Message passing** | mise à jour d'un nœud à partir de ses voisins |
| **Nœud** | point du graphe ; ici, un atome |
| **Nombre cyclomatique** | nombre de cycles indépendants |
| **ROC-AUC** | qualité du classement des exemples, de 0,5 (hasard) à 1 |
| **Transductif** | qui nécessite de voir toutes les données d'un coup |
| **Validation croisée** | découpage en plis pour évaluer sans tricher |

---

## 11. Questions probables en soutenance

**« Pourquoi avoir choisi une classification de graphes ? »**
Parce que l'étiquette porte sur la molécule entière, pas sur ses atomes. Cela
impose de transformer un graphe de taille variable en un vecteur de taille
fixe — c'est la difficulté centrale, et chaque famille de méthodes y répond
différemment.

**« Comment garantissez-vous que la comparaison est équitable ? »**
Les 10 plis sont générés une seule fois, enregistrés sur disque, et relus par
toutes les méthodes. La standardisation est ajustée sur le train seul. Les
hyperparamètres sont choisis sur une validation interne, jamais sur le test.
Et aucune méthode n'est réentraînée sur train + validation, pour que toutes
voient le même nombre de molécules.

**« Votre score dépasse l'intervalle attendu, n'est-ce pas une fuite ? »**
On l'a testé : avec des étiquettes mélangées, la ROC-AUC tombe à 0,503, soit
le hasard. S'il y avait une fuite, le modèle apprendrait quand même quelque
chose.

**« Pourquoi le Graphlet Kernel échoue-t-il ? »**
Deux causes mesurées. Les hydrogènes explicites (44 % des atomes, tous de
degré 1) rendent les molécules topologiquement interchangeables : la
similarité moyenne entre deux molécules atteint 0,95. Et le kernel ignore les
types d'atomes, alors que la toxicité tient à un groupe nitro. Quadrupler le
nombre de tirages ne change rien, donc ce n'est pas un problème
d'échantillonnage.

**« Calculer le kernel sur tout le dataset, n'est-ce pas tricher ? »**
Non, et c'est démontré dans le notebook 03. Une couleur propre au test ne
contribue qu'aux similarités test ↔ test, que le SVM n'utilise jamais. Les
matrices inductive et transductive sont identiques, à 0,000e+00 près.

**« Pourquoi ne pas avoir utilisé node2vec ? »**
Parce que son objectif est invariant par rotation : `Z` et `ZQ` sont deux
solutions aussi bonnes. Avec un modèle par molécule, chacune se retrouve dans
un repère différent. Mesuré : une même molécule obtient un cosinus de −0,059
avec elle-même selon la solution retenue.

**« Quelle est la différence entre le WL et le GIN ? »**
Le même mécanisme : élargir le voisinage d'un cran à chaque étape. Le WL
utilise un hachage fixe, le GIN des poids appris. La théorie leur donne le
même pouvoir de discrimination, mais le GIN peut rapprocher deux voisinages
semblables, là où le hachage les sépare arbitrairement.

**« Si le WL gagne, à quoi servent les GNN ? »**
Le WL ne fournit qu'une similarité, pas une représentation réutilisable. Un
GNN donne un vecteur par molécule, transférable à une autre tâche, et il
s'explique (on peut identifier le sous-graphe responsable d'une prédiction).
Le WL, lui, reste imbattable quand les données sont peu nombreuses, qu'il n'y
a pas de GPU, ou qu'on ne veut aucun hyperparamètre à régler.
