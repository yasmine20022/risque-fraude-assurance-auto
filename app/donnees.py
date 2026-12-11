"""Chargements mis en cache : st.cache_resource pour les modèles,
st.cache_data pour les données (colonnes utiles seulement)."""

import pandas as pd
import streamlit as st

from app import calculs
from src.config import PROCESSED_DIR


@st.cache_resource(show_spinner="Chargement des modèles de tarification…")
def modeles_tarif():
    return calculs.charger_modeles_tarif()


@st.cache_resource(show_spinner="Chargement des modèles de fraude…")
def modeles_fraude():
    return calculs.charger_modeles_fraude()


@st.cache_data(show_spinner="Chargement du test de tarification…")
def tarif_test():
    return calculs.charger_tarif_test()


@st.cache_data
def variables_tarif():
    return calculs.variables_tarif()


@st.cache_data
def predictions_tarif():
    return pd.read_parquet(
        PROCESSED_DIR / "predictions_freq_test.parquet",
        columns=["IDpol", "Exposure", "ClaimNb", "freq_M0", "freq_M2",
                 "freq_M3"])


@st.cache_data(show_spinner="Chargement des déclarations…")
def fraude_test():
    return calculs.charger_fraude_test()


@st.cache_data
def predictions_fraude():
    return pd.read_parquet(PROCESSED_DIR / "predictions_fraude_test.parquet")


@st.cache_data
def shap_fraude():
    return pd.read_parquet(PROCESSED_DIR / "shap_fraude_test.parquet")


@st.cache_data
def scores_fraude(version):
    modeles, calibrateurs, _ = modeles_fraude()
    test, _ = fraude_test()
    return calculs.scores_fraude(modeles, calibrateurs, test, version)


@st.cache_data
def seuils_fraude():
    return calculs.seuils_fraude()


@st.cache_data
def tableau(nom):
    return calculs.tableau(nom)


@st.cache_data
def lorenz():
    return calculs.courbes_lorenz(predictions_tarif())


@st.cache_data
def precision_rappel():
    return calculs.courbes_pr(predictions_fraude())


@st.cache_data
def exemples_tarif():
    return calculs.exemples_tarif(predictions_tarif())


@st.cache_data(show_spinner="Calcul de la base d'apprentissage de M2…")
def reference_tarif():
    """Moyennes d'apprentissage de la matrice de M2 (SHAP linéaires)."""
    return calculs.references_tarif()


@st.cache_data(show_spinner="Calcul de la base d'apprentissage de L1…")
def reference_fraude(version):
    """Moyennes d'apprentissage de la matrice de L1 (SHAP linéaires)."""
    return calculs.references_fraude(version)


@st.cache_data
def ecart_lorenz():
    return calculs.ecart_lorenz(predictions_tarif())
