"""Onglet Fraude : L1 (régression logistique, outil retenu, D38) et B1
(LightGBM, challenger)."""

import math

import numpy as np
import pandas as pd
import streamlit as st

from app import calculs, donnees, graphiques, methodes
from app import libelles as lb
from app.style import (bandeau, constat, lecture, mesure, nombre,
                       paragraphe, resultats, table_html)

MESSAGE_D39B = ("Âge inconnu : l'outil surestime le risque pour ce groupe "
                "(fausses alertes ×9). Vérifier les données avant toute "
                "enquête.")
VERSIONS = {
    "principale": "Principale : informations connues à l'arrivée du "
                  "dossier",
    "secondaire": "Secondaire : avec la responsabilité (borne haute)"}
RACCOURCIS = {
    "top5": "5 déclarations les plus suspectes selon L1",
    "non_suspecte": "Déclaration la moins suspecte",
    "age_inconnu": "Déclaration à âge inconnu (la plus suspecte)",
    "id": "Choisir par numéro de déclaration"}


def _sigmoide(x):
    return 1 / (1 + math.exp(-x))


def reglages():
    """Version, déclaration et N, en haut de l'onglet."""
    test, age_inconnu = donnees.fraude_test()
    a, b, c, d = st.columns([1.3, 1.3, 1, 1.1], gap="medium")
    version = a.selectbox(
        "Version des modèles", list(VERSIONS), format_func=VERSIONS.get,
        key="version",
        help="La responsabilité (Fault) n'est souvent pas connue à "
             "l'arrivée du dossier : la version principale s'en passe ; la "
             "secondaire l'utilise et donne une borne haute.")
    principaux = donnees.scores_fraude("principale")["L1"]["score"]
    ordre = np.argsort(-principaux, kind="stable")
    ids = test["id_ligne"].to_numpy()
    demande = st.query_params.get("declaration", "top5")
    raccourci = b.selectbox(
        "Déclaration", list(RACCOURCIS), format_func=RACCOURCIS.get,
        index=list(RACCOURCIS).index(demande) if demande in RACCOURCIS
        else 0, key="raccourci")
    if raccourci == "top5":
        id_ligne = c.selectbox(
            lb.libelle("id_ligne"), [int(ids[k]) for k in ordre[:5]],
            format_func=lambda i: f"n° {i}", key="top5",
            help=lb.infobulle("id_ligne"))
    elif raccourci == "non_suspecte":
        id_ligne = int(ids[ordre[-1]])
        c.markdown(f"Déclaration n° {id_ligne}")
    elif raccourci == "age_inconnu":
        id_ligne = [int(ids[k]) for k in ordre if age_inconnu.iloc[k]][0]
        c.markdown(f"Déclaration n° {id_ligne}")
    else:
        id_ligne = c.selectbox(
            lb.libelle("id_ligne"), sorted(int(i) for i in ids),
            format_func=lambda i: f"n° {i}", key="id_ligne",
            help=lb.infobulle("id_ligne"))
    N = d.select_slider(
        "N = coût d'une fraude manquée / coût d'une enquête",
        options=[5, 10, 20, 50], value=10, key="N",
        help="P2 : enquêter si la probabilité calibrée dépasse 1/N.")
    return id_ligne, version, N


def afficher():
    id_ligne, version, N = reglages()
    test, age_inconnu = donnees.fraude_test()
    modeles, _, regles = donnees.modeles_fraude()
    scores = donnees.scores_fraude(version)
    seuils = donnees.seuils_fraude()
    k = int(np.flatnonzero(test["id_ligne"].to_numpy() == id_ligne)[0])
    ligne = test.iloc[[k]]
    inconnu = bool(age_inconnu.iloc[k])
    proba_l1 = float(scores["L1"]["proba"][k])
    proba_b1 = float(scores["B1"]["proba"][k])
    rang = int(pd.Series(-scores["L1"]["score"]).rank(method="first")
               .iloc[k])
    seuil = seuils[f"L1_{version}"]["seuil_score_5pct"]
    au_dessus = bool(scores["L1"]["score"][k] >= seuil)
    n_alertes = int((scores["L1"]["score"] >= seuil).sum())
    n_eval = math.ceil(0.05 * len(test))

    st.subheader(f"Déclaration n° {id_ligne}, version {version}")
    if inconnu:
        st.html(bandeau(f"<strong>{MESSAGE_D39B}</strong> (D39-B)",
                        "alerte"))
        decision, ton = "Vérification des données d'abord", "hausse"
    elif au_dessus:
        decision, ton = "Enquête", "hausse"
    else:
        decision, ton = "Pas d'enquête", ""
    st.html(resultats(
        mesure(nombre(proba_l1, 1, pourcent=True), "Probabilité calibrée, "
               "L1 (outil retenu, D38)", ton="principale",
               detail="pas d'intervalle pour ce modèle"),
        mesure(nombre(proba_b1, 1, pourcent=True),
               "Probabilité calibrée, B1 (challenger)",
               detail="pas d'intervalle pour ce modèle"),
        mesure(f"{rang} / {nombre(len(test), 0)}", "Rang selon L1 dans le "
               "test", detail=f"parmi les {nombre(100 * rang / len(test), 1)}"
                              " % les plus suspectes"),
        mesure(decision, "Décision au seuil de 5 %", ton=ton,
               detail=("score au-dessus du seuil" if au_dessus
                       else "score sous le seuil"))))
    st.html(paragraphe(
        f"<strong>Seuil fixé sur l'apprentissage</strong> (95e centile des "
        f"scores hors pli, score L1 ≥ {nombre(seuil, 3)}) : {n_alertes} "
        f"alertes sur les {nombre(len(test), 0)} déclarations du test. "
        f"L'évaluation du stage (rappel à 5 %, onglets Synthèse et "
        f"Comparaison) retient exactement 5 % du test, soit {n_eval} "
        "déclarations : les deux nombres décrivent deux règles "
        "différentes."))

    # File des enquêteurs.
    probas = scores["L1"]["proba"]
    y = test[calculs.mfr.CIBLE].to_numpy()
    fraudes_alertes = int(y[scores["L1"]["score"] >= seuil].sum())
    st.html(constat(
        f"Les {n_alertes} alertes contiennent {fraudes_alertes} des "
        f"{int(y.sum())} fraudes du test ; cette déclaration est au rang "
        f"{rang}"))
    graphiques.montrer(graphiques.file_enqueteurs(probas, y, n_alertes, k))
    st.html(lecture(
        "les déclarations du test sont classées de la plus suspecte (à "
        "gauche) à la moins suspecte selon la probabilité calibrée de L1 ; "
        "un trait en bas = une fraude constatée ; la ligne pointillée "
        "sépare les alertes du reste."))

    # Explications : même base, même ordre, même axe.
    reference = donnees.reference_fraude(version)
    base_l1, base_b1, table = calculs.explications_fraude(
        modeles[("L1", version)], modeles[("B1", version)], ligne, reference)
    premiere = table.iloc[0]
    st.html(constat(
        f"La variable qui pèse le plus dans L1 est : {premiere['libellé']} "
        f"(×{nombre(np.exp(premiere['L1']), 2)} sur la cote)",
        "Valeurs SHAP de L1 (SHAP linéaires) et de B1 (TreeSHAP), en "
        "facteurs multiplicatifs sur la cote"))
    st.html(paragraphe(
        "<strong>Point de départ : score brut moyen d'apprentissage = "
        f"{nombre(_sigmoide(base_l1), 1, True)} (L1) et "
        f"{nombre(_sigmoide(base_b1), 1, True)} (B1).</strong> Moyenne sur "
        "l'échelle du log de la cote, avant calibration : elle diffère du "
        "taux de fraude de l'apprentissage et des probabilités calibrées "
        "affichées plus haut."))
    graphiques.montrer(graphiques.explications(
        table, {"L1": "L1, logistique (retenu)",
                "B1": "B1, LightGBM (challenger)"}, "la cote"))
    absentes = table.loc[table["B1"].isna(), "code"].map(lb.libelle).tolist()
    absentes_b1 = table.loc[table["L1"].isna(), "code"].map(
        lb.libelle).tolist()
    st.html(lecture(
        "chaque barre part de ×1 et donne le facteur exp(φ) par lequel la "
        "variable multiplie la cote, par rapport au point de départ ; même "
        "ordre pour les deux modèles (|φ| de L1 décroissant). Point de "
        "départ + somme des φ = logit du score brut : "
        f"{nombre(base_l1 + table['L1'].sum(), 3)} pour L1, "
        f"{nombre(base_b1 + table['B1'].sum(), 3)} pour B1 ; la calibration "
        "transforme ensuite ce score en probabilité. Variables propres à "
        f"L1 : {', '.join(absentes) or 'aucune'} ; propres à B1 : "
        f"{', '.join(absentes_b1) or 'aucune'}."))

    # Règles d'expert.
    actives, toutes = calculs.regles_declenchees(regles, ligne)
    st.html(constat(
        f"{len(actives)} règle{'s' if len(actives) > 1 else ''} d'expert "
        f"(R1, version principale) sur 5 s'applique"
        f"{'nt' if len(actives) > 1 else ''} à cette déclaration"))
    toutes = toutes.assign(appliquée=toutes["règle"].isin(actives["règle"]))
    st.html(table_html(
        toutes[["règle", "énoncé", "déclarations", "fraudes", "taux",
                "appliquée"]],
        formats={"taux": lambda v: nombre(v, 1, True),
                 "déclarations": lambda v: nombre(v, 0),
                 "fraudes": lambda v: nombre(v, 0)},
        entetes={"règle": "Règle", "énoncé": "Énoncé",
                 "déclarations": "Déclarations (apprentissage)",
                 "fraudes": "Fraudes", "taux": "Taux de fraude",
                 "appliquée": "S'applique ici"},
        ligne_retenue=lambda r: bool(r["appliquée"])))

    # Seuil par coût.
    resultat = calculs.resultat_cout(y, probas, N)
    if inconnu:
        decision_cout = "Vérification des données d'abord"
    else:
        decision_cout = "Enquête" if proba_l1 > 1 / N else "Pas d'enquête"
    cout = float(resultat["coût / meilleure stratégie simple"])
    st.html(constat(
        f"Avec N = {N}, la règle « enquêter si p > 1/{N} » coûte "
        f"{nombre(cout, 2)} fois la meilleure stratégie simple"
        + (" : économie" if cout < 1 else "")))
    st.html(resultats(
        mesure(f"1/{N} = {nombre(1 / N, 3)}", "Seuil P2 : enquêter si p > "
               "1/N"),
        mesure(decision_cout, "Décision pour cette déclaration",
               ton="hausse" if decision_cout != "Pas d'enquête" else ""),
        mesure(nombre(float(resultat["part des dossiers inspectés"]), 1,
                      pourcent=True), "Déclarations inspectées (test)"),
        mesure(nombre(cout, 2), "Coût relatif (< 1 = économie)")))
    st.html(paragraphe(
        "<strong>Coût relatif</strong> = (nombre d'enquêtes + N × fraudes "
        "manquées) / coût de la moins chère des deux stratégies « aucune "
        "enquête » (N × fraudes) et « tout inspecter » (une enquête par "
        "déclaration) ; < 1 = économie. Hypothèse optimiste : une enquête "
        "détecte toujours une fraude présente."))
    point = {"seuil": 1 / N, "coût relatif": cout, "texte": f"p > 1/{N}"}
    graphiques.montrer(graphiques.courbe_cout(
        calculs.courbe_cout(y, probas, N), point))
    st.html(lecture(
        "coût relatif selon le seuil de probabilité, sur les probabilités "
        f"calibrées de L1 (version {version}) du test ; la zone verte "
        "(< 1) est celle où l'outil fait mieux que les deux stratégies "
        "simples ; le losange est la règle P2."))

    methodes.afficher("fraude")
