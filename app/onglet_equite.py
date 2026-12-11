"""Onglet Équité : critères P4 (tarification) et P5 (fraude), fixés avant
les calculs."""

import pandas as pd
import streamlit as st

from app import donnees, graphiques, methodes
from app import libelles as lb
from app.onglet_fraude import MESSAGE_D39B
from app.style import (bandeau, constat, lecture, mesure, nombre,
                       resultats, table_html)

VARIABLES = {"classe d'âge": "Classe d'âge", "Sex": "Sexe",
             "Sex × grande classe d'âge": "Sexe × grande classe d'âge"}


def _groupe(texte):
    return lb.remplacer_codes(texte)


def audit_tarif():
    c1 = donnees.tableau("c1_0")
    lignes = []
    for modele in ("M2", "M3"):
        for _, r in c1.iterrows():
            lignes.append({"groupe": f"{r['groupe']} ans", "modèle": modele,
                           "rapport": r[f"rapport {modele}"],
                           "bas": r[f"IC bas {modele}"],
                           "haut": r[f"IC haut {modele}"],
                           "statut": ("écart signalé" if r[f"signalé {modele}"]
                                      else "dans la bande ou non concluant")})
    return pd.DataFrame(lignes)


def audit_fraude(variable):
    rapports = donnees.tableau("c3_9")
    principal = rapports[(rapports["critère"] == "taux de fausses alertes")
                         & (rapports["variable"] == variable)]
    lignes = []
    for _, r in principal.iterrows():
        lignes.append({
            "groupe": f"{_groupe(r['groupe'])} (réf. "
                      f"{_groupe(r['référence'])})",
            "modèle": r["modèle"], "rapport": max(r["rapport"], 1e-2),
            "bas": max(r["IC 95 % bas"], 1e-2), "haut": r["IC 95 % haut"],
            "statut": ("écart signalé" if r["écart signalé"]
                       else "dans la bande ou non concluant")})
    if variable == "classe d'âge":
        # Groupe « âge inconnu », présenté à part (D39-B) : taux de fausses
        # alertes et intervalle de Wilson, rapportés au groupe de référence.
        for modele, groupes, inconnu in (("L1", "c3_2", "c3_12"),
                                         ("B1", "c3_6", "c3_13")):
            table = donnees.tableau(groupes).set_index("groupe")
            reference = principal[principal["modèle"] == modele][
                "référence"].iloc[0]
            fa_ref = table.loc[reference, "taux de fausses alertes"]
            ind = donnees.tableau(inconnu).set_index("indicateur").loc[
                "taux de fausses alertes"]
            lignes.append({"groupe": f"âge inconnu (réf. {reference})",
                           "modèle": modele,
                           "rapport": ind["valeur"] / fa_ref,
                           "bas": ind["IC 95 % bas"] / fa_ref,
                           "haut": ind["IC 95 % haut"] / fa_ref,
                           "statut": "présenté à part (D39-B)"})
    return pd.DataFrame(lignes)


def afficher():
    st.subheader("Audit d'équité")
    st.html(bandeau(
        "<strong>Critères fixés avant tout calcul.</strong> "
        "<strong>Tarification (P4)</strong> : exactitude par classe "
        "d'âge ; une classe est signalée si le rapport sinistres prédits / "
        "observés sort de [0,90 ; 1,10] et si son intervalle à 95 % exclut "
        "1. <strong>Fraude (P5)</strong> : taux de fausses alertes par "
        "groupe, au seuil de 5 % ; un écart est signalé si le rapport au "
        "groupe le plus nombreux sort de [0,80 ; 1,25] et si son intervalle "
        "bootstrap exclut 1. Tous les critères ne peuvent pas être égalisés "
        "à la fois quand les taux de fraude diffèrent entre groupes."))

    bilan = donnees.tableau("c4_3").set_index("modèle")
    c1 = donnees.tableau("c1_0")
    interpretables = int(bilan.loc["L1", "comparaisons interprétables"])
    attendus = bilan.loc["L1", "faux signaux attendus (au plus)"]
    sans_l1 = int(bilan.loc["L1 sans substituts", "écarts signalés"])
    sans_b1 = int(bilan.loc["B1 sans substituts", "écarts signalés"])
    avec_l1 = int(bilan.loc["L1", "écarts signalés"])
    avec_b1 = int(bilan.loc["B1", "écarts signalés"])
    st.html(resultats(
        mesure(str(int(c1["signalé M2"].sum())), "classe d'âge signalée "
               "pour M2 (tarification, P4)", ton="principale",
               detail=f"sur {len(c1)} classes d'âge"),
        mesure(str(avec_l1), "écart signalé pour L1 (fraude, P5)",
               ton="principale",
               detail=f"sur {interpretables} comparaisons interprétables, le "
                      f"hasard seul produirait au plus "
                      f"{nombre(attendus, 1)} écart signalé"),
        mesure(f"{sans_l1} (L1) et {sans_b1} (B1)", "écarts signalés si "
               "l'on retire les variables substituts", ton="hausse",
               detail=f"contre {avec_l1} et {avec_b1} avec les substituts "
                      "(D39-A)")))

    # Tarification.
    tarif = audit_tarif()
    signales = tarif[tarif["statut"] == "écart signalé"]
    st.html(constat(
        "Tarification : aucune classe d'âge signalée, ni pour M2 ni pour M3"
        if signales.empty else
        f"Tarification : {len(signales)} classe(s) signalée(s)",
        "Sinistres prédits / observés par classe d'âge, test"))
    graphiques.montrer(graphiques.audit(
        tarif, (0.90, 1.10), "Sinistres prédits / observés (échelle log)",
        {"M2": "M2, GLM (retenu)", "M3": "M3, LightGBM (challenger)"}))
    st.html(lecture(
        "un point par classe d'âge, avec son intervalle à 95 % (Garwood) ; "
        "bande verte : [0,90 ; 1,10], zone d'acceptation de P4 ; ligne "
        "pointillée : 1 (prédits = observés). Une classe n'est signalée "
        "que si son point sort de la bande et si son intervalle exclut 1."))

    # Fraude.
    variable = st.radio("Groupes comparés (fraude)", list(VARIABLES),
                        format_func=VARIABLES.get, horizontal=True,
                        key="variable_equite",
                        help="Variables d'audit, jamais utilisées par les "
                             "modèles.")
    fraude = audit_fraude(variable)
    sig = fraude[fraude["statut"] == "écart signalé"]
    par_modele = {m: int((sig["modèle"] == m).sum()) for m in ("L1", "B1")}
    st.html(constat(
        f"Fraude ({VARIABLES[variable].lower()}) : {par_modele['L1']} écart "
        f"signalé pour L1, {par_modele['B1']} pour B1",
        "Rapport du taux de fausses alertes au groupe de référence, test"))
    graphiques.montrer(graphiques.audit(
        fraude, (0.80, 1.25), "Rapport au groupe de référence (échelle log)",
        {"L1": "L1, logistique (retenu)", "B1": "B1, LightGBM (challenger)"}))
    st.html(lecture(
        "un point par groupe, avec son intervalle à 95 % (bootstrap "
        "stratifié) ; bande verte : [0,80 ; 1,25], zone d'acceptation de "
        "P5 ; orange : écart signalé. En noir, « présenté à part (D39-B) » : "
        "le groupe à âge inconnu, hors critère P5, avec un intervalle de "
        "Wilson rapporté au taux du groupe de référence."))

    inconnu = donnees.tableau("c3_12").set_index("indicateur")
    connus = donnees.tableau("c3_2")
    taux_connus = connus["fraudes"].sum() / connus["déclarations"].sum()
    fausses = int(inconnu.loc["taux de fausses alertes", "numérateur"])
    alertes = int(inconnu.loc["taux d'alerte", "numérateur"])
    st.html(bandeau(
        f"<strong>{MESSAGE_D39B}</strong> Taux de fraude du groupe "
        f"comparable aux âges connus "
        f"({nombre(inconnu.loc['taux de fraude', 'valeur'], 1, True)} contre "
        f"{nombre(taux_connus, 1, True)}), mais {fausses} fausses alertes sur "
        f"{alertes} alertes pour L1. Ces déclarations passent d'abord par une "
        "vérification des données (D39-B).", "alerte"))

    st.html(constat("Conclusions"))
    c2 = donnees.tableau("c2_0").set_index("index_0")
    sous = c2[c2["rapport prédit / observé M2 sans âge"] < 1]
    sur = c2[c2["rapport prédit / observé M2 sans âge"] > 1]
    signale = c2[c2["signalé M2 sans âge (P4)"].astype(bool)]
    sous_txt = ", ".join(i for i in signale.index if i in sous.index)
    sur_txt = ", ".join(i for i in signale.index if i in sur.index)
    prix = donnees.tableau("c4_0").set_index("modèle")
    st.html(bandeau(
        "<strong>L'équité par omission ne fonctionne pas ici.</strong> "
        f"Sans l'âge, M2 sous-tarife les {sous_txt} ans et surtarife les "
        f"{sur_txt} ans (D26). Écarts signalés si l'on retire les variables "
        f"substituts : {sans_l1} (L1) et {sans_b1} (B1), contre {avec_l1} et "
        f"{avec_b1} avec elles, pour une perte d'AP de "
        f"{nombre(prix.loc['L1 sans substituts', 'AP perdue'], 3)} (L1) et "
        f"{nombre(prix.loc['B1 sans substituts', 'AP perdue'], 3)} (B1) "
        "(D39-A).", "conforme"))
    st.html(bandeau(
        "<strong>Un outil sans écart global peut être mal calibré pour un "
        "sous-groupe.</strong> L1 n'a aucun écart signalé selon P5, mais il "
        "surestime le risque des déclarations à âge inconnu ; seul l'audit "
        "par groupe l'a révélé (D39-B).", "conforme"))

    with st.expander("Tableau C1 : exactitude du tarif par classe d'âge"):
        st.html(table_html(
            c1, formats={c: (lambda v: nombre(v, 0)) for c in
                         ("exposition", "observés", "prédits M2",
                          "prédits M3")},
            entetes={"groupe": "Classe d'âge"}))
    with st.expander("Tableau C3 : rapports au groupe de référence"):
        rapports = donnees.tableau("c3_9")
        ordre = {"taux de fausses alertes": 0, "taux d'alerte": 1,
                 "rappel": 2, "précision": 3}
        rapports = rapports.assign(
            _o=rapports["critère"].map(ordre),
            variable=rapports["variable"].map(
                lambda v: VARIABLES.get(v, v))) \
            .sort_values(["modèle", "variable", "_o", "groupe"]) \
            .drop(columns="_o")
        st.html(table_html(
            rapports, formats={c: (lambda v: nombre(v, 2)) for c in
                               ("rapport", "IC 95 % bas", "IC 95 % haut")},
            entetes={"hors [0,80 ; 1,25]": "Hors bande",
                     "effectif suffisant": "Effectif suffisant",
                     "écart signalé": "Écart signalé",
                     "intervalle dégénéré": "IC dégénéré"},
            infobulles={"intervalle dégénéré": "Intervalle réduit à un "
                        "point (aucune alerte ou aucune fraude dans un "
                        "groupe) : non interprétable"}))
    with st.expander("Tableau C4 : avec et sans substituts"):
        st.html(table_html(
            donnees.tableau("c4_0"),
            formats={"AP": lambda v: nombre(v, 3),
                     "rappel à 5 %": lambda v: nombre(v, 1, True),
                     "AP perdue": lambda v: nombre(v, 3),
                     "rappel à 5 % perdu": lambda v: nombre(v, 1, True)}))
    with st.expander("Groupe « âge inconnu » et prix du véhicule"):
        st.html(table_html(
            donnees.tableau("c3_14"),
            formats={c: (lambda v: nombre(v, 1, True)) for c in
                     ("taux de fraude", "taux d'alerte",
                      "taux de fausses alertes", "rappel", "précision",
                      "fausses alertes IC bas", "fausses alertes IC haut")}))
    with st.expander("Comparaisons multiples"):
        st.html(table_html(bilan.reset_index(),
                           formats={"faux signaux attendus (au plus)":
                                    lambda v: nombre(v, 1)}))
    methodes.afficher("equite")
