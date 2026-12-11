"""Onglet Tarification : M2 (GLM de Poisson, tarif retenu, D25) et M3
(LightGBM, challenger)."""

import html

import numpy as np
import pandas as pd
import streamlit as st

from app import calculs, donnees, graphiques, methodes
from app import libelles as lb
from app.style import (bandeau, constat, facteur, lecture, mesure, nombre,
                       paragraphe, resultats, table_html)


def reglages():
    """Choix du contrat, en haut de l'onglet : contrat du test ou saisie.
    Renvoie les versions GLM et boosting d'une ligne et son origine."""
    glm_test, boost_test = donnees.tarif_test()
    origines = {"test": "Contrat du test", "saisie": "Contrat saisi"}
    gauche, droite = st.columns([1, 3], gap="large")
    with gauche:
        mode = st.radio("Origine du contrat", list(origines),
                        format_func=origines.get, key="mode_tarif",
                        horizontal=True)
    if mode == "saisie":
        variables = donnees.variables_tarif()
        modalites = calculs.modalites_saisie(variables, glm_test)
        bornes = {v: (int(np.nanmin(boost_test[v])),
                      int(np.nanmax(boost_test[v])))
                  for v in ("VehPower", "Density")}
        with droite:
            c = st.columns(4)
            saisie = {
                "DrivAge": c[0].number_input(
                    lb.libelle("DrivAge"), 18, 100, 45, key="DrivAge",
                    help=lb.infobulle("DrivAge")),
                "BonusMalus": c[1].number_input(
                    lb.libelle("BonusMalus"), 50, 230, 50, key="BonusMalus",
                    help=lb.infobulle("BonusMalus")),
                "VehPower": c[2].number_input(
                    lb.libelle("VehPower"), *bornes["VehPower"], 6,
                    key="VehPower", help=lb.infobulle("VehPower")),
                "VehAge": c[3].number_input(
                    f"{lb.libelle('VehAge')} (ans)", 0, 99, 5, key="VehAge",
                    help=lb.infobulle("VehAge") + " ; 100 ans ou plus : "
                    "inconnu (D4)."),
                "VehGas": c[0].selectbox(
                    lb.libelle("VehGas"),
                    list(glm_test["VehGas"].cat.categories), key="VehGas",
                    format_func=lambda g: lb.TRADUCTIONS.get(g, g),
                    help=lb.infobulle("VehGas")),
                "VehBrand": c[1].selectbox(
                    lb.libelle("VehBrand"), modalites["VehBrand"],
                    key="VehBrand", help=lb.infobulle("VehBrand")
                    + " ; codes anonymisés des données."),
                "Region": c[2].selectbox(
                    lb.libelle("Region"), modalites["Region"],
                    index=modalites["Region"].index("R24"), key="Region",
                    help=lb.infobulle("Region")
                    + " ; codes anonymisés des données."),
                "Density": c[3].number_input(
                    f"{lb.libelle('Density')} (hab./km²)",
                    *bornes["Density"], 1000, key="Density",
                    help=lb.infobulle("Density"))}
        glm, boost = calculs.encoder_saisie(pd.DataFrame([saisie]),
                                            variables, glm_test, boost_test)
        return glm, boost, "contrat saisi"

    exemples = donnees.exemples_tarif()
    options = list(exemples) + ["autre"]

    def libelle_exemple(code):
        if code == "autre":
            return "Autre contrat du test"
        return f"Exemple O3, risque {code} (contrat n° {exemples[code]})"

    with droite:
        a, b = st.columns([2, 1])
        demande = st.query_params.get("contrat", "élevé")
        choix = a.selectbox(
            "Contrat", options, format_func=libelle_exemple,
            index=options.index(demande) if demande in options else 0,
            key="exemple_tarif",
            help="Exemples de l'étape O3 : contrats d'un an au 1er centile, "
                 "à la médiane et au 99e centile du risque M3.")
        if choix == "autre":
            idpol = b.number_input(
                lb.libelle("IDpol"), min_value=int(glm_test["IDpol"].min()),
                max_value=int(glm_test["IDpol"].max()),
                value=int(glm_test["IDpol"].iloc[0]), step=1, key="idpol",
                help=lb.infobulle("IDpol"))
        else:
            idpol = exemples[choix]
    position = np.flatnonzero(glm_test["IDpol"].to_numpy() == idpol)
    if len(position) == 0:
        st.error(f"Le contrat n° {idpol} n'est pas dans le test : premier "
                 "contrat du test affiché.")
        position = [0]
    k = position[0]
    return (glm_test.iloc[[k]], boost_test.iloc[[k]],
            f"contrat n° {int(glm_test['IDpol'].iloc[k])} du test")


def afficher():
    glm, boost, origine = reglages()
    m2, m3 = donnees.modeles_tarif()
    p2, p3 = calculs.predire_tarif(m2, m3, glm, boost)
    p2, p3 = float(p2[0]), float(p3[0])
    portefeuille = calculs.FREQUENCE_PORTEFEUILLE
    phi = calculs.dispersion_m2()
    bas, haut = calculs.intervalle_m2(m2, glm, phi)
    bm = int(boost["BonusMalus"].iloc[0])
    statut = calculs.statut_bonus_malus(bm)

    st.subheader(f"Fréquence annuelle de sinistres, {origine}")
    st.html(resultats(
        mesure(nombre(p2, 2, pourcent=True), "M2, GLM de Poisson (tarif "
               "retenu, D25)", ton="principale",
               detail=f"IC 95 % : {nombre(bas, 2, True)} à "
                      f"{nombre(haut, 2, True)} (méthode delta, "
                      f"quasi-Poisson, φ = {nombre(phi, 2)})"),
        mesure(nombre(p3, 2, pourcent=True), "M3, LightGBM (challenger)",
               detail="pas d'intervalle pour ce modèle (aucune méthode "
                      "justifiée)"),
        mesure(facteur(p2 / portefeuille), "M2 rapporté à la fréquence "
               "du portefeuille",
               detail=f"fréquence du portefeuille : "
                      f"{nombre(portefeuille, 2, True)} (D9)")))
    st.html(paragraphe(
        "Prédiction pour une exposition d'un an ; la durée d'observation "
        "n'est pas connue à la souscription (D10)."))
    if calculs.divergence(p2, p3):
        st.html(bandeau(
            f"<strong>M2 et M3 divergent pour ce contrat</strong> (écart de "
            f"{nombre(abs(p3 / p2 - 1), 0, True)}) ; le tarif retenu est M2 "
            "(D25).", "alerte"))

    # Bonus-malus.
    if statut["malus"]:
        titre = f"Bonus-malus {bm} : malus, au-dessus de la grille"
        texte = ("au-dessus de 100, le conducteur est en malus ; "
                 "l'indicateur hors grille ne s'applique qu'en dessous de "
                 "100.")
    elif statut["hors_grille"]:
        titre = f"Bonus-malus {bm} : hors grille, sinistre récent probable"
        texte = ("une valeur inférieure à 100 absente de la grille légale "
                 "(baisse de 5 % par an depuis 100, arrondi par défaut) "
                 "signale un sinistre responsable passé (D23) ; M2 et M3 "
                 "reçoivent l'indicateur « bonus-malus hors grille = oui ».")
    else:
        titre = f"Bonus-malus {bm} : sur la grille légale"
        texte = ("le coefficient est l'une des marches de la grille "
                 "légale ; l'indicateur « bonus-malus hors grille » vaut "
                 "non.")
    st.html(constat(titre))
    graphiques.montrer(graphiques.echelle_bonus_malus(bm, statut))
    st.html(lecture(
        "chaque marche est le coefficient atteint après n années sans "
        f"sinistre responsable ; le losange place le client : {texte}"))

    # Explications : même base, même ordre, même axe.
    reference = donnees.reference_tarif()
    base2, base3, table = calculs.explications_tarif(m2, m3, glm, boost,
                                                     reference)
    premiere = table.iloc[0]
    st.html(constat(
        f"Pour ce contrat, la variable qui pèse le plus dans M2 est : "
        f"{premiere['libellé']} ({facteur(np.exp(premiere['M2']))} pour M2, "
        f"{facteur(np.exp(premiere['M3']))} pour M3)",
        "Valeurs SHAP de M2 (SHAP linéaires) et de M3 (TreeSHAP), en "
        "facteurs multiplicatifs sur la fréquence"))
    st.html(paragraphe(
        "<strong>Point de départ : prédiction moyenne d'apprentissage = "
        f"{nombre(np.exp(base2), 2, True)} (M2) et "
        f"{nombre(np.exp(base3), 2, True)} (M3).</strong> C'est une moyenne "
        "sur l'échelle log (moyenne géométrique des fréquences prédites), "
        "ce qui explique qu'elle soit inférieure à la fréquence du "
        f"portefeuille ({nombre(portefeuille, 2, True)})."))
    graphiques.montrer(graphiques.explications(
        table, {"M2": "M2, GLM (retenu)", "M3": "M3, LightGBM (challenger)"},
        "la fréquence"))
    st.html(lecture(
        "chaque barre part de ×1 et donne le facteur exp(φ) par lequel la "
        "variable multiplie la fréquence, par rapport au point de départ ; "
        "les variables sont dans le même ordre pour les deux modèles (|φ| "
        "de M2 décroissant). Point de départ × produit des facteurs = "
        f"prédiction : {nombre(np.exp(base2 + table['M2'].sum()), 2, True)} "
        f"pour M2, {nombre(np.exp(base3 + table['M3'].sum()), 2, True)} "
        "pour M3. L'interaction âge × bonus-malus de M2 est partagée entre "
        "l'âge et le bonus-malus (valeur de Shapley exacte)."))

    with st.expander("M2 : fréquence de référence × relativités"):
        decomposition = calculs.decomposition_m2(m2, glm)
        st.html(paragraphe(
            "<strong>Profil de référence</strong> (toutes les modalités de "
            "référence) : " + html.escape(" ; ".join(
                calculs.profil_reference(m2))) + ". Relativité 1,000 = "
            "client dans la classe de référence."))
        ligne_glm, ligne_boost = glm.iloc[0], boost.iloc[0]
        lignes = []
        for _, r in decomposition.iterrows():
            terme = r["terme"]
            if terme.startswith("fréquence de base"):
                nom = "Fréquence du profil de référence, exp(constante)"
            elif terme.startswith("interaction"):
                nom = (f"Interaction âge × bonus-malus (âge "
                       f"{ligne_glm['DrivAge_large']}, bonus-malus "
                       f"{ligne_glm['BonusMalus_large']})")
            else:
                origine_var = calculs.ex.ORIGINE_TARIF[terme]
                nom = lb.facteur(origine_var, lb.valeur_tarif(
                    origine_var, ligne_glm, ligne_boost))
            lignes.append({"terme": nom, "valeur": r["relativite"]})
        relativites = pd.DataFrame(lignes)
        produit = float(np.prod(decomposition["relativite"]))
        st.html(table_html(
            relativites,
            formats={"valeur": lambda v: nombre(v, 3)},
            entetes={"terme": "Terme", "valeur": "Relativité exp(β) "
                     "(1re ligne : fréquence)"}))
        st.html(lecture(
            "la fréquence du profil de référence multipliée par les "
            f"relativités redonne la prédiction : {nombre(produit, 4, True)} "
            f"(M2 : {nombre(p2, 4, True)}). Ce point de départ diffère de "
            "celui des valeurs SHAP : il décrit un contrat fictif, pas la "
            "moyenne de l'apprentissage."))

    methodes.afficher("tarification")
