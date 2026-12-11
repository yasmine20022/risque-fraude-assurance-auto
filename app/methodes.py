"""Un seul menu « Méthodes des intervalles » par onglet."""

import pandas as pd
import streamlit as st

from app.style import table_html

# (onglets, chiffre, méthode)
METHODES = [
    (("synthese", "comparaison"),
     "Déviance expliquée gagnée par M3 sur M2 ; part de cet écart comblée "
     "par l'indicateur bonus-malus hors grille ; écart de Gini",
     "Bootstrap apparié : 500 tirages avec remise des groupes de profil, "
     "intervalle percentile (notebook 05, section 3.4)."),
    (("synthese", "comparaison"),
     "Écarts d'AP et de rappel à 5 % entre B1 et L1 ; valeur de "
     "l'information de responsabilité",
     "Bootstrap apparié stratifié sur la cible : 1 000 tirages, intervalle "
     "percentile (notebook 06, sections 3.2 et 5.1)."),
    (("tarification",), "Fréquence prédite par M2",
     "Méthode delta sur le prédicteur linéaire : covariance des "
     "coefficients × φ (quasi-Poisson, φ de Pearson de M2), puis "
     "exponentielle ; intervalle de la fréquence moyenne du profil."),
    (("tarification", "fraude"), "Fréquence de M3 ; probabilités de L1 et B1",
     "Pas d'intervalle : aucune méthode justifiée n'a été mise en œuvre "
     "(boosting ; calibration non bootstrapée)."),
    (("equite",), "Rapport prédit / observé par classe d'âge (P4)",
     "Intervalle exact de Garwood sur les sinistres observés."),
    (("equite", "synthese"), "Rapports de taux de fausses alertes (P5)",
     "Bootstrap stratifié sur la cible : 1 000 tirages, intervalle "
     "percentile (notebook 07)."),
    (("equite",), "Groupe « âge inconnu » (présenté à part, D39-B)",
     "Intervalle de Wilson du taux de fausses alertes, divisé par le taux "
     "du groupe de référence : l'incertitude de la référence n'est pas "
     "prise en compte (approximation)."),
]


def afficher(onglet):
    lignes = [{"chiffre": c, "méthode": m}
              for onglets, c, m in METHODES if onglet in onglets]
    with st.expander("Méthodes des intervalles"):
        st.html(table_html(pd.DataFrame(lignes),
                           entetes={"chiffre": "Chiffre",
                                    "méthode": "Méthode"}))
