"""
Interface de démonstration : prédire la mutagénicité d'une molécule.

Lancement, depuis la racine du projet :

    streamlit run app/app.py

Toute la logique de chargement et de prédiction vit dans `inference.py`.
Ce fichier ne fait que l'afficher.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import streamlit as st

DOSSIER_APP = Path(__file__).resolve().parent
PROJECT_ROOT = DOSSIER_APP.parent
for chemin in (PROJECT_ROOT, DOSSIER_APP):
    if str(chemin) not in sys.path:
        sys.path.insert(0, str(chemin))

# On importe `inference` directement plutôt que `from app import inference`.
# Streamlit enregistre le script lancé sous le nom de son fichier : `app` dans
# sys.modules désigne donc déjà `app.py` lui-même, et demander `app.inference`
# retomberait sur ce script encore en cours d'initialisation — d'où une erreur
# d'import circulaire trompeuse. Importer le module par son propre nom évite
# complètement la collision entre le dossier `app/` et le fichier `app.py`.
import inference as inf               # noqa: E402
from src import plotting              # noqa: E402

st.set_page_config(page_title="Mutagénicité — démonstration",
                   page_icon="🧪", layout="wide")


# --------------------------------------------------------------------------
# Chargement (une seule fois par session)
# --------------------------------------------------------------------------

@st.cache_resource(show_spinner="Chargement des molécules et des modèles…")
def moteur():
    plotting.setup_style()
    return inf.charger()


@st.cache_data(show_spinner="Évaluation des modèles sur les molécules tenues à l'écart…")
def scores():
    return inf.scores_globaux(moteur())


m = moteur()
globaux = scores()


# --------------------------------------------------------------------------
# Dessin d'une molécule
# --------------------------------------------------------------------------

def dessiner(indice: int):
    graphe, etiquettes = inf.molecule_networkx(m, indice)
    n = graphe.number_of_nodes()

    couleurs = [plotting.ATOM_COLORS.get(etiquettes[v], plotting.MUTED)
                for v in graphe.nodes]
    # Les hydrogènes sont presque blancs : un contour les garde visibles.
    bordures = [plotting.INK_SECONDARY if etiquettes[v] == "H" else "none"
                for v in graphe.nodes]
    # Le texte doit rester lisible sur pastille sombre comme sur pastille claire.
    textes = {v: plotting.SURFACE if etiquettes[v] in ("C", "N", "O", "Cl", "Br", "I")
              else plotting.INK for v in graphe.nodes}

    figure, axes = plt.subplots(figsize=(5.6, 4.8))

    # Kamada-Kawai cherche à respecter les distances dans le graphe : sur une
    # molécule, les cycles ressortent comme des cycles et les chaînes restent
    # droites. Un spring_layout donne une pelote dès 50 atomes. Au-delà de
    # 200 atomes son coût quadratique devient sensible, d'où le repli.
    if n <= 200:
        positions = nx.kamada_kawai_layout(graphe)
    else:
        positions = nx.spring_layout(graphe, seed=inf.ev.SEED, k=0.9)

    # Pastilles et texte rétrécissent avec la taille de la molécule.
    taille = max(90, min(380, int(6000 / max(n, 1))))
    police = max(5.0, min(8.5, 55 / max(n, 1) ** 0.5))

    largeurs = [0.9 + 1.1 * graphe.edges[e].get("bond", 0) for e in graphe.edges]
    nx.draw_networkx_edges(graphe, positions, ax=axes, width=largeurs,
                           edge_color=plotting.INK_SECONDARY, alpha=0.55)
    nx.draw_networkx_nodes(graphe, positions, ax=axes, node_size=taille,
                           node_color=couleurs, edgecolors=bordures,
                           linewidths=0.8)
    for noeud, (x, y) in positions.items():
        axes.text(x, y, etiquettes[noeud], ha="center", va="center",
                  fontsize=police, fontweight="bold", color=textes[noeud])

    axes.set_axis_off()
    figure.tight_layout()
    return figure


# --------------------------------------------------------------------------
# Barre latérale : choisir une molécule
# --------------------------------------------------------------------------

st.sidebar.title("Choisir une molécule")
st.sidebar.caption(
    f"{len(m.test_idx)} molécules du pli n° {inf.PLI}, qu'aucun des quatre "
    "modèles n'a vues pendant son entraînement.")

filtre = st.sidebar.radio(
    "Filtrer", ["Toutes", "Mutagènes", "Non mutagènes", "Les modèles se trompent"],
    help="« Les modèles se trompent » retient les molécules ratées par au "
         "moins trois des quatre modèles : ce sont les cas intéressants.")


@st.cache_data(show_spinner=False)
def indices_filtres(choix: str) -> list[int]:
    retenus = []
    for indice in m.test_idx:
        indice = int(indice)
        verite = int(m.ds.y[indice])
        if choix == "Mutagènes" and verite != 1:
            continue
        if choix == "Non mutagènes" and verite != 0:
            continue
        if choix == "Les modèles se trompent":
            prediction = inf.predire(m, indice)
            rates = sum(prediction[c]["classe"] != verite for c in inf.ORDRE)
            if rates < 3:
                continue
        retenus.append(indice)
    return retenus


candidats = indices_filtres(filtre)

if not candidats:
    st.sidebar.warning("Aucune molécule ne correspond à ce filtre.")
    st.stop()

if st.sidebar.button("Molécule au hasard", use_container_width=True):
    import random
    st.session_state["choisie"] = random.choice(candidats)

if st.session_state.get("choisie") not in candidats:
    st.session_state["choisie"] = candidats[0]


def etiquette(indice: int) -> str:
    info = inf.resume_molecule(m, indice)
    classe = plotting.CLASS_NAMES[info["vraie_classe"]]
    return f"#{indice} — {info['atomes']} atomes — {classe}"


choisie = st.sidebar.selectbox(
    "Molécule", candidats, format_func=etiquette,
    index=candidats.index(st.session_state["choisie"]))
st.session_state["choisie"] = choisie


# --------------------------------------------------------------------------
# Page principale
# --------------------------------------------------------------------------

st.title("Cette molécule est-elle mutagène ?")
st.caption(
    "Quatre modèles entraînés sur 3 272 molécules de Mutagenicity répondent "
    "à la même question. Un kernel de graphes face à trois réseaux de "
    "neurones sur graphes.")

info = inf.resume_molecule(m, choisie)
prediction = inf.predire(m, choisie)

gauche, droite = st.columns([1, 1.15], gap="large")

with gauche:
    st.subheader(f"Molécule #{choisie}")
    st.pyplot(dessiner(choisie), use_container_width=True)
    a, b, c = st.columns(3)
    a.metric("Atomes", info["atomes"])
    b.metric("Liaisons", info["liaisons"])
    c.metric("Réponse attendue", plotting.CLASS_NAMES[info["vraie_classe"]])
    st.caption(f"Composition : {info['formule']}")

with droite:
    st.subheader("Ce que répondent les modèles")

    for cle in inf.ORDRE:
        resultat = prediction[cle]
        juste = resultat["classe"] == info["vraie_classe"]
        verdict = "✅" if juste else "❌"
        reponse = plotting.CLASS_NAMES[resultat["classe"]]

        titre, valeur = st.columns([2.4, 1])
        titre.markdown(f"**{inf.NOMS[cle]}** · *{inf.FAMILLES[cle]}*")
        valeur.markdown(f"{verdict} {reponse}")
        st.progress(resultat["proba"],
                    text=f"probabilité « mutagène » : {resultat['proba']:.0%}  "
                         f"· {resultat['ms']:.1f} ms")
        st.write("")

    st.divider()
    st.markdown("**Sur l'ensemble des molécules tenues à l'écart**")
    colonnes = st.columns(4)
    for colonne, cle in zip(colonnes, inf.ORDRE):
        colonne.metric(inf.NOMS[cle].replace(" Kernel + SVM", ""),
                       f"{globaux[cle]['accuracy']:.1%}",
                       f"{globaux[cle]['ms_moyen']:.1f} ms",
                       delta_color="off")


# --------------------------------------------------------------------------
# Les deux choses qu'il faut comprendre pour lire cette page
# --------------------------------------------------------------------------

with st.expander("Pourquoi seulement 404 molécules ?"):
    st.markdown(f"""
Une démonstration qui prédit sur ses propres molécules d'entraînement ne
montre pas une prédiction : elle montre une mémorisation.

Le projet découpe les 4 040 molécules en 10 paquets. Cette page fixe le
paquet n° {inf.PLI} : les quatre modèles ont appris sur les 3 272 molécules
d'entraînement de ce paquet, et les {len(m.test_idx)} molécules proposées
ici sont précisément celles qu'ils n'ont **jamais** vues. C'est la même règle
que dans les notebooks, appliquée à l'interface.

Les pourcentages ci-dessus portent donc sur un seul paquet. Les chiffres de
référence du projet restent les moyennes sur les 10 paquets, dans
`results/metrics.csv`.
""")

with st.expander("Pourquoi le modèle le plus précis est le plus coûteux à déployer"):
    ecart = globaux["wl"]["ms_moyen"] / max(globaux["gin"]["ms_moyen"], 1e-9)
    st.markdown(f"""
Le kernel WL est le modèle le plus précis du projet. Il est aussi celui qu'on
aurait le plus de mal à mettre en production, et cette page le montre en
chiffres.

Un GNN est **autonome** : ses ~26 000 poids suffisent, et prédire revient à
une passe avant. Le kernel WL, lui, n'a pas de représentation compacte : pour
juger une molécule, il doit la comparer à **chacune des 3 272 molécules
d'entraînement**. Il faut donc livrer tout le jeu d'entraînement avec le
modèle, et chaque prédiction coûte ici environ **{ecart:.0f} fois** le temps
d'un GIN.

C'est l'arbitrage classique entre précision et coût de service — et il
renverse le classement : le modèle qui gagne au tableau des scores est celui
qu'on choisirait en dernier pour une API.
""")

st.caption(
    "Projet de classification de graphes moléculaires · "
    "Mutagenicity (4 040 molécules connexes) · "
    "les scores de référence sont dans results/metrics.csv")
