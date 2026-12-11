"""Tableau de bord de démonstration du stage (étape O4).

Lancement, depuis la racine du projet : streamlit run app/app.py
Un onglet peut être ouvert directement avec ?onglet=synthese,
tarification, fraude, comparaison, equite ou lexique ; un exemple avec
?contrat=faible|médian|élevé et ?declaration=top5|non_suspecte|age_inconnu.
"""

import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
# Streamlit place le dossier du script (app/) en tête du chemin : « import
# app » trouverait alors ce fichier au lieu du paquet app/. On le retire.
sys.path = [p for p in sys.path
            if Path(p or ".").resolve() != Path(__file__).resolve().parent]
sys.path.insert(0, str(RACINE))

import streamlit as st  # noqa: E402

from app import (lexique, onglet_comparaison, onglet_equite,  # noqa: E402
                 onglet_fraude, onglet_synthese, onglet_tarification)
from app.style import CSS, paragraphe, pied_de_page  # noqa: E402

st.set_page_config(page_title="Risque et fraude, assurance automobile",
                   layout="wide", initial_sidebar_state="collapsed")
st.html(CSS)

ONGLETS = {"synthese": "Synthèse", "tarification": "Tarification",
           "fraude": "Fraude", "comparaison": "Comparaison des modèles",
           "equite": "Équité", "lexique": "Lexique"}

st.html(
    '<header class="entete"><div class="entete-titre" role="heading" '
    'aria-level="1">Évaluation du risque et détection de la fraude en '
    "assurance automobile par apprentissage automatique interprétable"
    '</div><p class="entete-question">L\'apprentissage automatique '
    "fait-il mieux que les modèles actuariels classiques, et à quel prix "
    "en interprétabilité et en équité ?</p></header>")

# Barre latérale : seulement ce qui est commun à tous les onglets.
st.sidebar.markdown("[Lexique des termes techniques](?onglet=lexique)")
st.sidebar.caption("Les réglages de chaque onglet sont en haut de "
                   "l'onglet.")

demande = st.query_params.get("onglet", "synthese")
onglets = st.tabs(list(ONGLETS.values()),
                  default=ONGLETS.get(demande, ONGLETS["synthese"]))
with onglets[0]:
    onglet_synthese.afficher()
with onglets[1]:
    onglet_tarification.afficher()
with onglets[2]:
    onglet_fraude.afficher()
with onglets[3]:
    onglet_comparaison.afficher()
with onglets[4]:
    onglet_equite.afficher()
with onglets[5]:
    st.subheader("Lexique")
    st.html(paragraphe(
        "Définitions techniques courtes. Les mêmes définitions s'affichent "
        "en infobulle sur les termes soulignés en pointillés ; le nom "
        "technique d'une variable s'affiche en infobulle sur son libellé."))
    st.html(lexique.lexique_html())

st.html(pied_de_page())
