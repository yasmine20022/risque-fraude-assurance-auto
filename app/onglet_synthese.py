"""Onglet Synthèse : les trois chiffres clés du stage et les décisions."""

import pandas as pd
import streamlit as st

from app import calculs, donnees, graphiques, methodes
from app.onglet_comparaison import match
from app.style import (bandeau, constat, lecture, mesure, nombre,
                       resultats)


def afficher():
    boot = donnees.tableau("o1_bootstrap_0").set_index("index_0")
    dev = boot.loc["écart de déviance expliquée M3 − M2 (points)"]
    part = boot.loc["part de l'écart de déviance comblée par l'indicateur"]
    bilan = donnees.tableau("c4_3").set_index("modèle")
    fraudes, n_alertes, total = calculs.fraudes_trouvees_5pct(
        donnees.predictions_fraude())
    interpretables = int(bilan.loc["L1", "comparaisons interprétables"])
    attendus = bilan.loc["L1", "faux signaux attendus (au plus)"]

    st.subheader("Synthèse")
    st.html(resultats(
        mesure(f"{nombre(dev['estimation (test)'] * 100, 2, signe=True)} pt",
               "de déviance expliquée gagnée par M3 (LightGBM) sur M2 (GLM, "
               "tarif retenu)", ton="principale",
               detail=f"IC 95 % : {nombre(dev['IC 95 % bas'] * 100, 2)} à "
                      f"{nombre(dev['IC 95 % haut'] * 100, 2)} pt "
                      "(bootstrap apparié)"),
        mesure(nombre(part["estimation (test)"], 0, True),
               "de cet écart comblé par l'indicateur bonus-malus hors "
               "grille (D23)",
               detail=f"IC 95 % : {nombre(part['IC 95 % bas'], 0, True)} à "
                      f"{nombre(part['IC 95 % haut'], 0, True)}"),
        mesure(str(int(bilan.loc["L1", "écarts signalés"])),
               "écart d'équité signalé pour l'outil de fraude retenu (L1, "
               "P5)",
               detail=f"sur {interpretables} comparaisons interprétables, "
                      f"le hasard seul produirait au plus "
                      f"{nombre(attendus, 1)} écart signalé")))

    st.html(constat(
        "Les deux intervalles excluent 0 : le gain de M3 et la part "
        "expliquée par l'indicateur sont significatifs"
        if dev["IC 95 % bas"] > 0 and part["IC 95 % bas"] > 0 else
        "Intervalles à 95 % des deux premiers chiffres clés"))
    table = pd.DataFrame([
        {"mesure": "Déviance expliquée, M3 − M2",
         "estimation": dev["estimation (test)"] * 100,
         "bas": dev["IC 95 % bas"] * 100, "haut": dev["IC 95 % haut"] * 100,
         "decimales": 2},
        {"mesure": "Part de l'écart comblée par l'indicateur",
         "estimation": part["estimation (test)"] * 100,
         "bas": part["IC 95 % bas"] * 100,
         "haut": part["IC 95 % haut"] * 100, "decimales": 0}])
    graphiques.montrer(graphiques.intervalles(
        table, {"Déviance expliquée, M3 − M2": "points de %",
                "Part de l'écart comblée par l'indicateur": "%"}))
    st.html(lecture(
        "le point est l'estimation sur le test, le trait l'intervalle à "
        "95 % (bootstrap apparié, 500 tirages), bornes écrites ; le trait "
        "vertical marque 0."))

    rap = match().set_index("mesure").loc["Rappel à 5 %"]
    rappel_significatif = rap["bas"] > 0 or rap["haut"] < 0
    st.html(constat("Ce que le stage conclut"))
    st.html(bandeau(
        "<strong>O1, tarification.</strong> M3 (LightGBM) gagne "
        f"{nombre(dev['estimation (test)'] * 100, 2)} point de déviance "
        "expliquée sur M2 (GLM de Poisson avec interaction) ; "
        f"{nombre(part['estimation (test)'], 0, True)} de cet écart vient "
        "de l'indicateur bonus-malus hors grille. M2 est retenu (D25) : "
        "relativités lisibles."))
    st.html(bandeau(
        f"<strong>O2, fraude.</strong> À 5 % d'inspection ({n_alertes} "
        f"déclarations du test), B1 trouve {fraudes['B1']} fraudes, L1 "
        f"{fraudes['L1']} et les règles R1 {fraudes['R1']}, sur {total} ; "
        "l'écart de rappel à 5 % entre B1 et L1 "
        + ("est" if rappel_significatif else "n'est pas")
        + " significatif. L1 est retenu (D38)."))
    st.html(bandeau(
        "<strong>O3, interprétabilité et équité.</strong> Les quatre modèles "
        "s'expliquent par des valeurs SHAP partant de la même base "
        "(moyenne d'apprentissage sur l'échelle du lien). Aucun écart P4 "
        "pour M2, aucun écart P5 pour L1 ; les variables substituts sont "
        "gardées (D39-A) ; les déclarations à âge inconnu passent par une "
        "vérification des données (D39-B)."))
    st.html(bandeau(
        "<strong>O4, application.</strong> Chaque onglet recalcule les "
        "prédictions avec les modèles figés ; les tableaux de résultats "
        "sont lus dans reports/tables, sans recalcul."))
    methodes.afficher("synthese")
