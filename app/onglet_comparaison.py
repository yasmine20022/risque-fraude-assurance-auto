"""Onglet Comparaison des modèles : match GLM contre IA, courbes, tableaux
finaux des étapes O1 et O2."""

import html
import math

import pandas as pd
import streamlit as st

from app import calculs, donnees, graphiques, lexique, methodes
from app.style import constat, lecture, nombre, paragraphe, table_html

UNITES = {"Déviance expliquée": "points de %", "Gini": "écart de Gini",
          "AP": "écart d'AP", "Rappel à 5 %": "points de %"}


def _ligne(table, colonne, libelle):
    return table[table[colonne] == libelle].iloc[0]


def match():
    """Lignes du match retenu contre challenger, depuis les bootstraps."""
    o1 = donnees.tableau("o1_0")
    boot1 = donnees.tableau("o1_bootstrap_0").set_index("index_0")
    o2 = donnees.tableau("o2_0")
    o2 = o2[o2["version"] == "principale"]
    boot2 = donnees.tableau("o2_bootstrap_0")
    m2 = _ligne(o1, "modèle", "M2 GLM + interaction")
    m3 = _ligne(o1, "modèle", "M3 LightGBM")
    l1 = _ligne(o2, "modèle", "L1 logistique")
    b1 = _ligne(o2, "modèle", "B1 LightGBM")
    dev = boot1.loc["écart de déviance expliquée M3 − M2 (points)"]
    gini = boot1.loc["écart de Gini M3 − M2"]
    b1l1 = boot2[boot2["comparaison"] == "B1 LightGBM − L1 logistique"]
    ap = b1l1[b1l1["mesure"] == "AP"].iloc[0]
    rap = b1l1[b1l1["mesure"] == "rappel à 5 %"].iloc[0]
    return pd.DataFrame([
        {"problème": "Tarification", "mesure": "Déviance expliquée",
         "retenu": nombre(m2["déviance expliquée"], 2, True),
         "challenger": nombre(m3["déviance expliquée"], 2, True),
         "estimation": dev["estimation (test)"] * 100,
         "bas": dev["IC 95 % bas"] * 100, "haut": dev["IC 95 % haut"] * 100},
        {"problème": "Tarification", "mesure": "Gini",
         "retenu": nombre(m2["Gini"], 3), "challenger": nombre(m3["Gini"], 3),
         "estimation": gini["estimation (test)"], "bas": gini["IC 95 % bas"],
         "haut": gini["IC 95 % haut"]},
        {"problème": "Fraude", "mesure": "AP",
         "retenu": nombre(l1["AP"], 3), "challenger": nombre(b1["AP"], 3),
         "estimation": ap["écart (test)"], "bas": ap["IC 95 % bas"],
         "haut": ap["IC 95 % haut"]},
        {"problème": "Fraude", "mesure": "Rappel à 5 %",
         "retenu": nombre(l1["rappel à 5 %"], 1, True),
         "challenger": nombre(b1["rappel à 5 %"], 1, True),
         "estimation": rap["écart (test)"] * 100,
         "bas": rap["IC 95 % bas"] * 100, "haut": rap["IC 95 % haut"] * 100}])


def _tableau_match(lignes):
    corps = []
    for _, r in lignes.iterrows():
        decimales = 2 if UNITES[r["mesure"]] == "points de %" else 3
        significatif = r["bas"] > 0 or r["haut"] < 0
        verdict = ('<span class="verdict-oui">challenger devant, écart '
                   'significatif</span>' if significatif else
                   '<span class="verdict-non">écart non significatif'
                   '</span>')
        corps.append(
            f"<tr><td>{r['problème']}</td><td>{html.escape(r['mesure'])}</td>"
            f"<td class='n'>{r['retenu']}</td>"
            f"<td class='n'>{r['challenger']}</td>"
            f"<td class='n'>{nombre(r['estimation'], decimales, signe=True)}"
            f"</td><td class='n'>{nombre(r['bas'], decimales)} à "
            f"{nombre(r['haut'], decimales)}</td>"
            f"<td>{html.escape(UNITES[r['mesure']])}</td>"
            f"<td>{verdict}</td></tr>")
    return (
        '<div class="tableau-conteneur"><table class="donnees"><thead><tr>'
        "<th>Problème</th><th>Mesure</th>"
        "<th title='M2 (tarification) ou L1 (fraude)'>Retenu</th>"
        "<th title='M3 (tarification) ou B1 (fraude)'>Challenger</th>"
        "<th>Écart challenger − retenu</th>"
        "<th title='Bootstrap apparié, intervalle percentile'>IC 95 %</th>"
        "<th>Unité de l'écart</th><th>Verdict</th></tr></thead><tbody>"
        + "".join(corps) + "</tbody></table></div>")


def afficher():
    lignes = match()
    lignes["decimales"] = [2 if UNITES[m] == "points de %" else 3
                           for m in lignes["mesure"]]
    fraudes, n_alertes, total = calculs.fraudes_trouvees_5pct(
        donnees.predictions_fraude())
    signif = (lignes["bas"] > 0) | (lignes["haut"] < 0)
    oui = lignes.loc[signif, "mesure"].tolist()
    non = lignes.loc[~signif, "mesure"].tolist()
    st.subheader("Retenu contre challenger")
    st.html(constat(
        f"Écart significatif en faveur du challenger : "
        f"{', '.join(oui) or 'aucun'} ; non significatif : "
        f"{', '.join(non) or 'aucun'}",
        "Écarts sur le test, intervalles à 95 % par bootstrap apparié"))
    st.html(lexique.avec_infobulles(_tableau_match(lignes)))
    graphiques.montrer(graphiques.intervalles(lignes, UNITES))
    st.html(lecture(
        "chaque ligne donne l'écart challenger − retenu (point) et son "
        "intervalle à 95 % (trait), bornes écrites ; le trait vertical "
        "marque 0. Un intervalle qui ne contient pas 0 est un écart "
        f"significatif. À 5 % d'inspection ({n_alertes} déclarations), B1 "
        f"trouve {fraudes['B1']} fraudes, L1 {fraudes['L1']} et R1 "
        f"{fraudes['R1']}, sur {total}."))

    # Lorenz et écart.
    o1 = donnees.tableau("o1_0").set_index("modèle")
    ginis = {"M0 modèle nul": o1.loc["M0 modèle nul", "Gini"],
             "M2 GLM (retenu)": o1.loc["M2 GLM + interaction", "Gini"],
             "M3 LightGBM (challenger)": o1.loc["M3 LightGBM", "Gini"]}
    legendes = {m: f"{m}, Gini {nombre(g, 3)}" for m, g in ginis.items()}
    ecart = donnees.ecart_lorenz()
    maxi = ecart.loc[ecart["écart"].idxmax()]
    st.html(constat(
        f"L'écart entre les courbes de Lorenz de M3 et de M2 atteint au plus "
        f"{nombre(maxi['écart'] * 100, 1)} point de part des sinistres, "
        f"vers {nombre(maxi['exposition'], 0, True)} de l'exposition",
        "Tarification, test"))
    gauche, droite = st.columns(2, gap="large")
    with gauche:
        graphiques.montrer(graphiques.lorenz(donnees.lorenz(), legendes))
    with droite:
        graphiques.montrer(graphiques.lorenz_ecart(ecart))
    st.html(lecture(
        "à gauche, part cumulée des sinistres observés selon la part "
        "cumulée de l'exposition, contrats triés du plus au moins risqué "
        "prédit ; plus la courbe est haute, mieux le modèle classe "
        "(Gini en légende). À droite, écart vertical M3 − M2 entre les deux "
        "courbes, en points : positif = M3 concentre plus de sinistres "
        "dans les contrats qu'il juge les plus risqués."))

    # Précision-rappel.
    o2 = donnees.tableau("o2_0")
    o2p = o2[o2["version"] == "principale"].set_index("modèle")
    aps = {"R1 règles": o2p.loc["R1 règles", "AP"],
           "L1 logistique": o2p.loc["L1 logistique", "AP"],
           "B1 LightGBM": o2p.loc["B1 LightGBM", "AP"]}
    legendes_pr = {m: f"{m}, AP {nombre(a, 3)}" for m, a in aps.items()}
    taux = donnees.predictions_fraude()[calculs.mfr.CIBLE].mean()
    st.html(constat(
        f"AP de {nombre(aps['B1 LightGBM'], 3)} pour B1, "
        f"{nombre(aps['L1 logistique'], 3)} pour L1 et "
        f"{nombre(aps['R1 règles'], 3)} pour les règles R1, contre "
        f"{nombre(taux, 3)} pour le hasard",
        "Fraude, version principale, test"))
    graphiques.montrer(graphiques.precision_rappel(
        donnees.precision_rappel(), taux, legendes_pr))
    st.html(lecture(
        "chaque point d'une courbe correspond à un seuil : rappel (part des "
        "fraudes trouvées) en abscisse, précision (part de fraudes parmi "
        "les alertes) en ordonnée ; la ligne pointillée est le taux de "
        f"fraude du test ({nombre(taux, 1, True)}), précision du hasard. "
        "L'AP résume la courbe."))

    # Tableaux finaux.
    st.html(constat("Tableau final, tarification (O1, test)"))
    st.html(table_html(
        donnees.tableau("o1_0"),
        formats={"déviance": lambda v: nombre(v, 4),
                 "déviance expliquée": lambda v: nombre(v, 2, True),
                 "Gini": lambda v: nombre(v, 3),
                 "équilibre (prédits / observés)": lambda v: nombre(v, 3),
                 "temps d'entraînement (s)": lambda v: nombre(v, 0)},
        entetes={"modèle": "Modèle", "usage": "Usage",
                 "déviance": "Déviance", "déviance expliquée":
                 "Dév. expliquée", "équilibre (prédits / observés)":
                 "Équilibre", "temps d'entraînement (s)": "Temps (s)",
                 "taille": "Taille", "interprétabilité": "Interprétabilité"},
        infobulles={"déviance": "Déviance de Poisson moyenne sur le test",
                    "déviance expliquée": "1 − D(modèle) / D(modèle nul)",
                    "Gini": "Gini de la courbe de Lorenz (test)",
                    "équilibre (prédits / observés)":
                        "Sinistres prédits / sinistres observés (test)",
                    "temps d'entraînement (s)":
                        "Temps d'entraînement, en secondes"},
        ligne_retenue=lambda r: r["modèle"] == "M2 GLM + interaction"))
    st.html(constat("Tableau final, fraude (O2, test)"))
    n_eval = math.ceil(0.05 * len(donnees.predictions_fraude()))
    o2 = o2.copy()
    o2["usage"] = o2["version"].map(
        {"principale": "comparaison principale",
         "secondaire": "borne haute : responsabilité non disponible à "
                       "l'arrivée du dossier"})
    colonnes = ["modèle", "usage", "AP", "rappel à 5 %", "précision à 5 %",
                "lift à 5 %", "ROC-AUC", "Brier", "interprétabilité"]
    st.html(table_html(
        o2[colonnes],
        formats={"AP": lambda v: nombre(v, 3),
                 "ROC-AUC": lambda v: nombre(v, 3),
                 "Brier": lambda v: nombre(v, 4),
                 "lift à 5 %": lambda v: nombre(v, 2),
                 "rappel à 5 %": lambda v: nombre(v, 1, True),
                 "précision à 5 %": lambda v: nombre(v, 1, True)},
        entetes={"modèle": "Modèle", "usage": "Usage",
                 "rappel à 5 %": "Rappel 5 %",
                 "précision à 5 %": "Précision 5 %", "lift à 5 %":
                 "Lift 5 %", "interprétabilité": "Interprétabilité"},
        infobulles={"AP": "Aire sous la courbe précision-rappel",
                    "rappel à 5 %": "Part des fraudes dans les 5 % de "
                                    "scores les plus élevés "
                                    f"({n_eval} déclarations)",
                    "précision à 5 %": "Part de fraudes parmi ces alertes",
                    "lift à 5 %": "Précision à 5 % / taux de fraude",
                    "ROC-AUC": "Aire sous la courbe ROC",
                    "Brier": "Erreur quadratique des probabilités "
                             "calibrées"},
        ligne_retenue=lambda r: (r["modèle"] == "L1 logistique"
                                 and r["usage"] == "comparaison principale")))
    st.html(paragraphe(
        "Ligne surlignée : modèle retenu (M2, D25 ; L1 version principale, "
        "D38)."))
    methodes.afficher("comparaison")
