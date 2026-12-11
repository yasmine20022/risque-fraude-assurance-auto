"""Graphiques Altair de l'application.

Explications : orange = augmente, bleu = diminue ; les deux teintes
diffèrent aussi par la luminosité, et le sens est porté par la direction
des barres et par un libellé signé (×1,59 ou ×0,76). Axes des
explications gradués en facteurs multiplicatifs, sur échelle log. Texte
des graphiques ≥ 13 px.
"""

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from app.style import (ACIER, BAISSE, CONFORME, ENCRE, FILET, HAUSSE,
                       ORANGE_TEXTE, ORANGE_TRAIT, PRINCIPAL)

POLICE = "SourceSans3"
POLICE_TITRE = "Barlow Semi Condensed"
TAILLE = 13
GRADUATIONS = [0.1, 0.2, 0.25, 0.33, 0.5, 0.67, 0.8, 1, 1.25, 1.5, 2, 3, 4,
               5, 10]
# Étiquette « ×0,5 » d'une graduation (Vega : format puis virgule).
ETIQUETTE_FACTEUR = ("'×' + replace(format(datum.value, '.2~f'), '.', ',')")
ETIQUETTE_POURCENT = ("replace(format(datum.value * 100, '.3~f'), '.', ',')"
                      " + ' %'")


def _theme(graphique, hauteur=None):
    if hauteur is not None:
        graphique = graphique.properties(height=hauteur)
    return (graphique
            .configure_axis(labelFont=POLICE, titleFont=POLICE,
                            labelColor=ENCRE, titleColor=ACIER,
                            labelFontSize=TAILLE, titleFontSize=TAILLE,
                            gridColor=FILET, domainColor=ACIER)
            .configure_legend(labelFont=POLICE, titleFont=POLICE,
                              labelFontSize=TAILLE, titleFontSize=TAILLE,
                              labelColor=ENCRE, titleColor=ACIER,
                              orient="bottom", labelLimit=420)
            .configure_title(font=POLICE_TITRE, fontSize=15, color=ENCRE,
                             anchor="start", fontWeight=600)
            .configure_header(labelFont=POLICE_TITRE, labelFontSize=15,
                              labelColor=ENCRE, titleFontSize=TAILLE)
            .configure_view(strokeWidth=0))


def montrer(graphique, **options):
    """Affiche un graphique avec son propre thème (le thème Streamlit
    réimposerait ses dimensions et ses polices)."""
    options.setdefault("width", "stretch")
    st.altair_chart(graphique, theme=None, **options)


def _fr(valeur, decimales=2):
    return f"{valeur:.{decimales}f}".replace(".", ",").replace("-", "−")


def axe_facteurs(mini, maxi, titre="facteur multiplicatif (échelle log)"):
    """Échelle log graduée en facteurs (×0,5 ; ×1 ; ×2…)."""
    valeurs = [v for v in GRADUATIONS if mini <= v <= maxi]
    return (alt.Scale(type="log", domain=[mini, maxi], nice=False),
            alt.Axis(values=valeurs, labelExpr=ETIQUETTE_FACTEUR,
                     title=titre))


def _domaine_facteurs(facteurs, marge=1.25):
    f = np.asarray([v for v in facteurs if v == v], dtype=float)
    if len(f) == 0:
        return 0.8, 1.25
    return (min(0.8, float(f.min()) / marge),
            max(1.25, float(f.max()) * marge))


# --------------------------------------------------------------------------
# Explications côte à côte (même base, même ordre, même axe)
# --------------------------------------------------------------------------
def explications(table, modeles, objet="la fréquence"):
    """Deux panneaux (modèle retenu, challenger) sur le même axe.

    Args:
        table: colonnes « libellé » (variable = valeur), « code », et une
            colonne φ par modèle (échelle du lien ; NaN = variable absente
            du modèle), dans l'ordre d'affichage.
        modeles: {colonne φ: titre du panneau}.
    """
    ordre = table["libellé"].tolist()
    lignes = []
    for colonne, titre in modeles.items():
        for _, r in table.iterrows():
            phi = r[colonne]
            absente = phi != phi
            f = 1.0 if absente else float(np.exp(phi))
            lignes.append({
                "libellé": r["libellé"], "code": r["code"], "modèle": titre,
                "facteur": f, "un": 1.0,
                "sens": ("absente du modèle" if absente else
                         f"augmente {objet}" if phi > 0 else
                         f"diminue {objet}"),
                "texte": "absente" if absente else f"×{_fr(f)}",
                "phi": None if absente else round(float(phi), 4)})
    donnees = pd.DataFrame(lignes)
    mini, maxi = _domaine_facteurs(donnees["facteur"], 1.35)
    echelle, axe = axe_facteurs(mini, maxi)
    couleurs = alt.Scale(domain=[f"augmente {objet}", f"diminue {objet}",
                                 "absente du modèle"],
                         range=[HAUSSE, BAISSE, FILET])
    hauteur = 30 * len(ordre) + 10
    panneaux = []
    for k, titre in enumerate(modeles.values()):
        sous = donnees[donnees["modèle"] == titre]
        y = alt.Y("libellé:N", sort=ordre, title=None,
                  axis=alt.Axis(labelLimit=330) if k == 0 else None)
        barres = alt.Chart(sous).mark_bar(height=15).encode(
            y=y, x=alt.X("facteur:Q", scale=echelle, axis=axe),
            x2="un:Q",
            color=alt.Color("sens:N", scale=couleurs, title=None),
            tooltip=[alt.Tooltip("libellé:N", title="Variable"),
                     alt.Tooltip("code:N", title="Nom technique"),
                     alt.Tooltip("phi:Q", title="φ (échelle log)"),
                     alt.Tooltip("texte:N", title="Facteur")])
        texte = alt.Chart(sous).mark_text(
            font=POLICE_TITRE, fontSize=TAILLE, color=ENCRE,
            align=alt.expr("datum.facteur >= 1 ? 'left' : 'right'"),
            dx=alt.expr("datum.facteur >= 1 ? 5 : -5")).encode(
            y=alt.Y("libellé:N", sort=ordre), x="facteur:Q", text="texte:N")
        un = alt.Chart(pd.DataFrame({"x": [1.0]})).mark_rule(
            color=ACIER).encode(x="x:Q")
        panneaux.append((barres + texte + un).properties(
            title=titre, height=hauteur, width=300 if k else 260))
    return _theme(alt.hconcat(*panneaux, spacing=24).resolve_scale(
        x="shared", y="shared"))


# --------------------------------------------------------------------------
# Tarification
# --------------------------------------------------------------------------
def echelle_bonus_malus(bm, statut):
    """L'échelle du bonus-malus : la grille légale (hypothèse D23) en
    marches, et le coefficient du client placé dessus."""
    grille = statut["grille"]
    marches = pd.DataFrame({"année": range(len(grille)),
                            "coefficient": grille})
    marches_fin = pd.concat([marches, pd.DataFrame(
        {"année": [len(grille)], "coefficient": [grille[-1]]})])
    escalier = alt.Chart(marches_fin).mark_line(
        interpolate="step-after", color=ACIER, strokeWidth=2).encode(
        x=alt.X("année:Q", title="Années sans sinistre responsable "
                "(baisse de 5 % par an, arrondi par défaut)",
                scale=alt.Scale(domain=[0, len(grille)]),
                axis=alt.Axis(tickMinStep=1, format="d")),
        y=alt.Y("coefficient:Q", title="Coefficient bonus-malus",
                scale=alt.Scale(domain=[45, max(105, bm + 8)])))
    etiquettes = alt.Chart(marches).mark_text(
        dy=-10, dx=14, font=POLICE_TITRE, fontSize=TAILLE,
        color=ACIER).encode(x="année:Q", y="coefficient:Q",
                            text="coefficient:Q")
    if statut["malus"]:
        x_client, couleur = 0.0, ORANGE_TRAIT
        texte = f"{bm} : malus (au-dessus de 100)"
    elif statut["hors_grille"]:
        au_dessus = max(i for i, g in enumerate(grille) if g > bm)
        x_client, couleur = au_dessus + 1.0, ORANGE_TRAIT
        texte = f"{bm} : hors grille"
    else:
        x_client, couleur = float(grille.index(bm)) + 0.5, PRINCIPAL
        texte = f"{bm} : sur la grille légale"
    client = pd.DataFrame({"année": [x_client], "coefficient": [bm],
                           "texte": [texte]})
    point = alt.Chart(client).mark_point(
        shape="diamond", size=260, filled=True, color=couleur,
        stroke="white", strokeWidth=1.5).encode(x="année:Q",
                                                y="coefficient:Q")
    a_droite = x_client < len(grille) / 2
    libelle = alt.Chart(client).mark_text(
        align="left" if a_droite else "right", dx=12 if a_droite else -12,
        dy=-30, font=POLICE, fontSize=14, fontWeight=600,
        color=ORANGE_TEXTE if couleur == ORANGE_TRAIT else couleur).encode(
        x="année:Q", y="coefficient:Q", text="texte")
    return _theme(escalier + etiquettes + point + libelle, 250)


# --------------------------------------------------------------------------
# Fraude
# --------------------------------------------------------------------------
def file_enqueteurs(probas, fraude, seuil_rang, choisi):
    """Les déclarations du test classées par probabilité L1, la ligne du
    seuil et la déclaration choisie."""
    ordre = np.argsort(-probas, kind="stable")
    table = pd.DataFrame({"rang": np.arange(1, len(probas) + 1),
                          "probabilité": probas[ordre],
                          "fraude": fraude[ordre]})
    rang_choisi = int(np.flatnonzero(ordre == choisi)[0]) + 1
    table["zéro"] = 0.0
    aire = alt.Chart(table).mark_area(
        color=PRINCIPAL, opacity=0.18, line={"color": PRINCIPAL,
                                             "strokeWidth": 1.2}).encode(
        x=alt.X("rang:Q", title="Rang dans la file (du plus suspect au "
                "moins suspect)", scale=alt.Scale(domain=[1, len(table)],
                                                  nice=False),
                axis=alt.Axis(format="d")),
        y=alt.Y("probabilité:Q", title="Probabilité calibrée (L1)",
                axis=alt.Axis(labelExpr=ETIQUETTE_POURCENT)))
    fraudes = alt.Chart(table[table["fraude"] == 1]).mark_tick(
        color=ENCRE, thickness=1, size=9, opacity=0.7).encode(
        x="rang:Q", y="zéro:Q")
    ligne = pd.DataFrame({"rang": [seuil_rang],
                          "probabilité": [float(probas.max()) * 0.55],
                          "texte": [f"seuil : {seuil_rang} alertes"]})
    seuil = alt.Chart(ligne).mark_rule(
        color=ENCRE, strokeDash=[4, 3]).encode(x="rang:Q")
    seuil_texte = alt.Chart(ligne).mark_text(
        align="left", dx=5, font=POLICE, fontSize=TAILLE,
        color=ENCRE).encode(x="rang:Q", y="probabilité:Q", text="texte:N")
    point = pd.DataFrame({"rang": [rang_choisi],
                          "probabilité": [probas[choisi]],
                          "texte": [f"déclaration choisie : rang "
                                    f"{rang_choisi}"]})
    marque = alt.Chart(point).mark_point(
        shape="diamond", size=220, filled=True, color=ORANGE_TRAIT,
        stroke="white").encode(x="rang:Q", y="probabilité:Q")
    marque_texte = alt.Chart(point).mark_text(
        align="left", dx=12, dy=4, font=POLICE, fontSize=14,
        fontWeight=600, color=ORANGE_TEXTE).encode(
        x="rang:Q", y="probabilité:Q", text="texte:N")
    return _theme(aire + fraudes + seuil + seuil_texte + marque
                  + marque_texte, 230)


def courbe_cout(table, point):
    """Coût relatif selon le seuil ; zone < 1 (économie) marquée ; règle
    t = 1/N (P2)."""
    bas = min(0.0, float(table["coût relatif"].min()) - 0.05)
    zone = alt.Chart(pd.DataFrame({"y": [bas], "y2": [1.0]})).mark_rect(
        color=CONFORME, opacity=0.10).encode(y="y:Q", y2="y2:Q")
    zone_texte = alt.Chart(pd.DataFrame(
        {"seuil": [float(table["seuil"].max())], "y": [bas + 0.04],
         "texte": ["coût relatif < 1 : économie"]})).mark_text(
        align="right", baseline="bottom", font=POLICE, fontSize=TAILLE,
        color=CONFORME, fontWeight=600).encode(x="seuil:Q", y="y:Q",
                                               text="texte:N")
    courbe = alt.Chart(table).mark_line(color=PRINCIPAL,
                                        strokeWidth=2).encode(
        x=alt.X("seuil:Q", title="Seuil de probabilité (enquêter si p > "
                "seuil)", axis=alt.Axis(labelExpr=ETIQUETTE_POURCENT)),
        y=alt.Y("coût relatif:Q", title="Coût relatif",
                scale=alt.Scale(domain=[bas, max(1.6, float(
                    table["coût relatif"].max()) + 0.05)], nice=False)))
    reference = alt.Chart(pd.DataFrame({"y": [1.0]})).mark_rule(
        color=ACIER, strokeDash=[3, 3]).encode(y="y:Q")
    marque = alt.Chart(pd.DataFrame([point])).mark_point(
        shape="diamond", size=200, filled=True, color=ORANGE_TRAIT).encode(
        x="seuil:Q", y="coût relatif:Q")
    texte = alt.Chart(pd.DataFrame([point])).mark_text(
        align="left", dx=10, dy=-8, font=POLICE, fontSize=14,
        fontWeight=600, color=ORANGE_TEXTE).encode(
        x="seuil:Q", y="coût relatif:Q", text="texte:N")
    return _theme(zone + zone_texte + courbe + reference + marque + texte,
                  260)


# --------------------------------------------------------------------------
# Comparaison
# --------------------------------------------------------------------------
def lorenz(table, legendes):
    """Courbes de Lorenz ; legendes = {modèle: libellé avec Gini}."""
    table = table.assign(légende=table["modèle"].map(legendes))
    domaine = list(legendes.values())
    couleurs = alt.Scale(domain=domaine,
                         range=[ACIER, PRINCIPAL, ORANGE_TRAIT][:len(domaine)])
    traits = alt.Scale(domain=domaine, range=[[4, 3], [1, 0], [1, 0]])
    courbes = alt.Chart(table).mark_line(strokeWidth=2).encode(
        x=alt.X("exposition:Q", title="Part cumulée de l'exposition "
                "(contrats du plus au moins risqué prédit)",
                axis=alt.Axis(format="%")),
        y=alt.Y("sinistres:Q", title="Part cumulée des sinistres",
                axis=alt.Axis(format="%")),
        color=alt.Color("légende:N", scale=couleurs, title=None,
                        legend=alt.Legend(columns=1)),
        strokeDash=alt.StrokeDash("légende:N", scale=traits, legend=None))
    return _theme(courbes, 300)


def lorenz_ecart(table):
    """Écart de courbe de Lorenz M3 − M2, en points de part des
    sinistres."""
    zero = alt.Chart(pd.DataFrame({"y": [0.0]})).mark_rule(
        color=ACIER).encode(y="y:Q")
    courbe = alt.Chart(table).mark_area(
        color=ORANGE_TRAIT, opacity=0.25,
        line={"color": ORANGE_TRAIT, "strokeWidth": 1.5}).encode(
        x=alt.X("exposition:Q", title="Part cumulée de l'exposition",
                axis=alt.Axis(format="%")),
        y=alt.Y("écart:Q", title="Écart M3 − M2 (points)",
                axis=alt.Axis(labelExpr="replace(format(datum.value * 100, "
                              "'.1f'), '.', ',')")))
    return _theme(zero + courbe, 300)


def precision_rappel(table, taux, legendes):
    table = table.assign(légende=table["modèle"].map(legendes))
    domaine = list(legendes.values())
    couleurs = alt.Scale(domain=domaine,
                         range=[ACIER, PRINCIPAL, ORANGE_TRAIT])
    courbes = alt.Chart(table).mark_line(strokeWidth=2,
                                         interpolate="step-after").encode(
        x=alt.X("rappel:Q", title="Rappel (part des fraudes trouvées)",
                axis=alt.Axis(format="%")),
        y=alt.Y("précision:Q", title="Précision (part de fraudes parmi "
                "les alertes)", axis=alt.Axis(format="%"),
                scale=alt.Scale(domain=[0, 0.6], clamp=True)),
        color=alt.Color("légende:N", scale=couleurs, title=None,
                        legend=alt.Legend(columns=1)))
    hasard = alt.Chart(pd.DataFrame({"y": [taux]})).mark_rule(
        color=ACIER, strokeDash=[4, 3]).encode(y="y:Q")
    return _theme(courbes + hasard, 300)


def intervalles(table, unite):
    """Écarts entre modèles avec leur intervalle à 95 % : un panneau par
    ligne, axe gradué, zéro repéré, bornes écrites.

    Colonnes : mesure, estimation, bas, haut (même unité `unite`), et
    decimales (facultatif) pour les bornes écrites.
    """
    panneaux = []
    for _, r in table.iterrows():
        etendue = max(abs(r["bas"]), abs(r["haut"]), abs(r["estimation"]))
        domaine = [min(0.0, r["bas"]) - 0.25 * etendue,
                   max(0.0, r["haut"]) + 0.25 * etendue]
        d = pd.DataFrame([r])
        x = alt.X("bas:Q", title=None, scale=alt.Scale(domain=domaine,
                                                       nice=False),
                  axis=alt.Axis(tickCount=5, labelExpr="replace(format("
                                f"datum.value, '.3~f'), '.', ',')"))
        zero = alt.Chart(pd.DataFrame({"x": [0.0], "t": ["0"]})).mark_rule(
            color=ENCRE, strokeWidth=1.5).encode(x="x:Q")
        trait = alt.Chart(d).mark_rule(strokeWidth=3,
                                       color=PRINCIPAL).encode(
            x=x, x2="haut:Q")
        point = alt.Chart(d).mark_point(filled=True, size=90,
                                        color=PRINCIPAL).encode(
            x="estimation:Q")
        d_ = int(r["decimales"]) if "decimales" in r else 2
        bornes = pd.DataFrame({"x": [r["bas"], r["haut"]],
                               "t": [_fr(r["bas"], d_), _fr(r["haut"], d_)]})
        textes = alt.Chart(bornes).mark_text(
            font=POLICE, fontSize=TAILLE, color=ENCRE, dy=-14).encode(
            x="x:Q", text="t:N")
        panneaux.append((zero + trait + point + textes).properties(
            title=f"{r['mesure']} ({unite[r['mesure']]})", height=38,
            width=520))
    return _theme(alt.vconcat(*panneaux, spacing=14))


# --------------------------------------------------------------------------
# Équité
# --------------------------------------------------------------------------
STATUTS = ["dans la bande ou non concluant", "écart signalé",
           "présenté à part (D39-B)"]


def audit(table, bornes, titre_x, modeles):
    """Forest plots : un panneau par modèle, point et IC 95 % de chaque
    groupe sur la bande d'acceptation. Colonnes : groupe, modèle, rapport,
    bas, haut, statut."""
    domaine = [min(table["bas"].min(), bornes[0]) * 0.85,
               max(table["haut"].max(), bornes[1]) * 1.15]
    ordre = list(dict.fromkeys(table["groupe"]))
    couleurs = alt.Scale(domain=STATUTS,
                         range=[PRINCIPAL, ORANGE_TRAIT, ENCRE])
    valeurs = [v for v in (0.05, 0.1, 0.2, 0.5, 0.8, 0.9, 1, 1.1, 1.25, 2,
                           5, 10) if domaine[0] <= v <= domaine[1]]
    echelle = alt.Scale(type="log", domain=domaine, nice=False)
    hauteur = max(420, 46 * len(ordre))
    panneaux = []
    for k, (code, titre) in enumerate(modeles.items()):
        sous = table[table["modèle"] == code]
        bande = alt.Chart(pd.DataFrame({"bas": [bornes[0]],
                                        "haut": [bornes[1]]})).mark_rect(
            color=CONFORME, opacity=0.16).encode(x="bas:Q", x2="haut:Q")
        bords = alt.Chart(pd.DataFrame({"x": list(bornes)})).mark_rule(
            color=CONFORME, strokeWidth=1.5).encode(x="x:Q")
        un = alt.Chart(pd.DataFrame({"x": [1.0]})).mark_rule(
            color=ACIER, strokeDash=[3, 3]).encode(x="x:Q")
        y = alt.Y("groupe:N", sort=ordre, title=None,
                  axis=alt.Axis(labelLimit=260) if k == 0 else None)
        traits = alt.Chart(sous).mark_rule(strokeWidth=2.5).encode(
            y=y, x=alt.X("bas:Q", title=titre_x, scale=echelle,
                         axis=alt.Axis(values=valeurs, labelExpr=(
                             "replace(format(datum.value, '.2~f'), '.', "
                             "',')"))),
            x2="haut:Q", color=alt.Color("statut:N", scale=couleurs,
                                         title=None))
        points = alt.Chart(sous).mark_point(filled=True, size=90).encode(
            y=alt.Y("groupe:N", sort=ordre), x="rapport:Q",
            color=alt.Color("statut:N", scale=couleurs, title=None),
            tooltip=["groupe",
                     alt.Tooltip("rapport:Q", format=".2f"),
                     alt.Tooltip("bas:Q", format=".2f", title="IC 95 % bas"),
                     alt.Tooltip("haut:Q", format=".2f",
                                 title="IC 95 % haut")])
        panneaux.append((bande + bords + un + traits + points).properties(
            title=titre, height=hauteur, width=300))
    return _theme(alt.hconcat(*panneaux, spacing=20).resolve_scale(
        y="shared"))
