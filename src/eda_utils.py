"""Fonctions réutilisables pour l'étude exploratoire des données.

Ces fonctions décrivent les données sans jamais les modifier : les classes et
les tableaux sont calculés sur des copies. Aucune ne construit de modèle.

Règle de calcul : une fréquence de sinistres vaut toujours
somme(ClaimNb) / somme(Exposure), et jamais la moyenne de ClaimNb, car les
contrats n'ont pas tous la même durée d'observation.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
from scipy.stats import chi2_contingency

from src.config import FIGURES_DIR

# Couleurs : une teinte par série, encre et grille discrètes.
BLEU = "#2a78d6"
BLEU_CLAIR = "#9ec5f4"
ORANGE = "#eb6834"
ENCRE = "#52514e"
ENCRE_FORTE = "#0b0b0b"
GRILLE = "#e1e0d9"
GRISE_PEU_FIABLE = "#c3c2b7"

# Classes des variables numériques : bornes (classe = ]borne_i, borne_i+1])
# et libellés. Elles servent aux graphiques de risque et au V de Cramér.
CLASSES = {
    "DrivAge": ([17, 20, 25, 30, 40, 50, 60, 70, 100],
                ["18-20", "21-25", "26-30", "31-40", "41-50", "51-60",
                 "61-70", "71+"]),
    "VehAge": ([-1, 0, 2, 5, 10, 15, 20, 100],
               ["0", "1-2", "3-5", "6-10", "11-15", "16-20", "21+"]),
    "VehPower": ([3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15],
                 ["4", "5", "6", "7", "8", "9", "10", "11", "12", "13-15"]),
    "BonusMalus": ([49, 50, 60, 70, 80, 90, 100, 125, 230],
                   ["50", "51-60", "61-70", "71-80", "81-90", "91-100",
                    "101-125", "126+"]),
    "Density": ([0, 10, 50, 100, 500, 1000, 5000, 27000],
                ["1-10", "11-50", "51-100", "101-500", "501-1 000",
                 "1 001-5 000", "5 001+"]),
}

# Classes larges, pour les croisements de variables (cartes de chaleur et
# segments) : moins de classes, donc plus d'exposition dans chaque case.
CLASSES_LARGES = {
    "DrivAge": ([17, 25, 30, 50, 70, 100],
                ["18-25", "26-30", "31-50", "51-70", "71+"]),
    "VehAge": ([-1, 0, 5, 10, 15, 100],
               ["0", "1-5", "6-10", "11-15", "16+"]),
    "VehPower": ([3, 5, 7, 9, 15], ["4-5", "6-7", "8-9", "10-15"]),
    "BonusMalus": ([49, 50, 75, 100, 230],
                   ["50", "51-75", "76-100", "101+"]),
    "Density": ([0, 50, 200, 1000, 5000, 27000],
                ["1-50", "51-200", "201-1 000", "1 001-5 000", "5 001+"]),
}

# Classes de durée d'observation (Exposure, en années).
CLASSES_EXPOSITION = (
    [0, 1 / 12, 0.25, 0.5, 0.75, 0.99, 1.0, 2.1],
    ["≤ 1 mois", "1-3 mois", "3-6 mois", "6-9 mois", "9-12 mois", "1 an",
     "> 1 an"],
)

# Codes INSEE des anciennes régions (avant 2016), pour l'affichage seulement.
NOMS_REGIONS = {
    "R11": "Île-de-France", "R21": "Champagne-Ardenne", "R22": "Picardie",
    "R23": "Haute-Normandie", "R24": "Centre", "R25": "Basse-Normandie",
    "R26": "Bourgogne", "R31": "Nord-Pas-de-Calais", "R41": "Lorraine",
    "R42": "Alsace", "R43": "Franche-Comté", "R52": "Pays de la Loire",
    "R53": "Bretagne", "R54": "Poitou-Charentes", "R72": "Aquitaine",
    "R73": "Midi-Pyrénées", "R74": "Limousin", "R82": "Rhône-Alpes",
    "R83": "Auvergne", "R91": "Languedoc-Roussillon",
    "R93": "Provence-Alpes-Côte d'Azur", "R94": "Corse",
}

# Libellés des séries des graphiques de risque.
LIBELLE_COMPLET = "Fichier complet"
LIBELLE_SANS_TETE = "Sans le bloc de tête (lecture de contrôle)"


def configurer_graphiques():
    """Applique un style sobre et commun à toutes les figures."""
    plt.rcParams.update({
        "figure.figsize": (9, 4),
        "figure.dpi": 100,
        "savefig.dpi": 150,
        "font.size": 10,
        "axes.edgecolor": GRILLE,
        "axes.labelcolor": ENCRE,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlecolor": ENCRE_FORTE,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRILLE,
        "grid.linewidth": 0.7,
        "xtick.color": ENCRE,
        "ytick.color": ENCRE,
        "legend.frameon": False,
    })


# --------------------------------------------------------------------------
# Calculs
# --------------------------------------------------------------------------

def frequence(df):
    """Fréquence annuelle de sinistres : somme(ClaimNb) / somme(Exposure)."""
    return df["ClaimNb"].sum() / df["Exposure"].sum()


def resume_qualite(df):
    """Type, valeurs manquantes, valeurs distinctes et plage de chaque colonne.

    Le minimum et le maximum ne sont donnés que pour les colonnes numériques.
    """
    numeriques = df.select_dtypes("number")
    return pd.DataFrame({
        "type": df.dtypes.astype(str),
        "manquants": df.isna().sum(),
        "valeurs distinctes": df.nunique(),
        "minimum": numeriques.min(),
        "maximum": numeriques.max(),
    })


def taille_bloc_de_tete(df):
    """Nombre de lignes, en tête de fichier, qui précèdent le premier contrat
    sans sinistre (ClaimNb = 0)."""
    return int((df["ClaimNb"] == 0).to_numpy().argmax())


def part_sinistres_par_bloc(df, taille_bloc):
    """Part des contrats sinistrés par bloc de lignes consécutives.

    Si le fichier était dans un ordre quelconque, cette part serait à peu près
    stable d'un bloc à l'autre.

    Returns:
        Une série indexée par la position de la première ligne de chaque bloc.
    """
    numero = np.arange(len(df)) // taille_bloc
    part = (df["ClaimNb"] > 0).groupby(numero).mean()
    part.index = part.index * taille_bloc
    return part


def variance_sur_moyenne(df, groupe):
    """Rapport variance / moyenne de ClaimNb dans chaque groupe.

    Pour une loi de Poisson, la variance égale la moyenne : le rapport vaut 1.
    Un rapport nettement supérieur à 1 signale une sur-dispersion. Le calcul
    est fait par groupe de durée d'observation comparable, car mélanger des
    durées différentes gonfle artificiellement la variance.

    Returns:
        Un tableau avec le nombre de contrats, la moyenne, la variance et
        leur rapport, par groupe.
    """
    table = df.groupby(groupe, observed=True)["ClaimNb"].agg(
        contrats="size", moyenne="mean", variance="var"
    )
    table["variance / moyenne"] = table["variance"] / table["moyenne"]
    return table


def bonus_minimum_theorique(age, age_permis=18):
    """Coefficient bonus-malus le plus bas qu'un conducteur peut avoir à un âge
    donné, selon la règle standard française.

    Hypothèses : permis obtenu à age_permis ans, départ au coefficient 100,
    aucun sinistre responsable, réduction de 5 % par an avec arrondi à
    l'entier inférieur, plancher de 50 (atteint après 13 ans).

    Args:
        age: série des âges des conducteurs.
        age_permis: âge supposé d'obtention du permis.

    Returns:
        Une série du coefficient minimal atteignable, alignée sur age.
    """
    grille = [100]
    while grille[-1] > 50:
        grille.append(max(50, int(grille[-1] * 0.95)))
    annees = (age - age_permis).clip(lower=0, upper=len(grille) - 1)
    return annees.map(lambda n: grille[n])


def decouper(serie, bornes, etiquettes):
    """Regroupe une variable numérique en classes ordonnées.

    Args:
        serie: valeurs numériques.
        bornes: bornes des classes ; chaque classe est ]borne_i, borne_i+1].
        etiquettes: libellés des classes, un de moins que de bornes.

    Returns:
        Une série catégorielle ordonnée ; la série d'origine est inchangée.
    """
    return pd.cut(serie, bins=bornes, labels=etiquettes, ordered=True)


def table_frequence(df, groupe):
    """Exposition, sinistres et fréquence par modalité.

    Args:
        df: le jeu de données.
        groupe: nom de colonne, ou série alignée sur df (par exemple des
            classes calculées avec decouper).

    Returns:
        Un tableau indexé par modalité, avec le nombre de contrats,
        l'exposition, sa part, le nombre de sinistres et la fréquence.
    """
    table = df.groupby(groupe, observed=True).agg(
        contrats=("ClaimNb", "size"),
        exposition=("Exposure", "sum"),
        sinistres=("ClaimNb", "sum"),
    )
    table["part_exposition"] = table["exposition"] / table["exposition"].sum()
    table["frequence"] = table["sinistres"] / table["exposition"]
    return table


def ecart_relatif(table, frequence_reference):
    """Mesure l'influence d'une variable sur la fréquence.

    C'est l'écart-type des fréquences par modalité, pondéré par l'exposition,
    rapporté à la fréquence de référence. Il vaut 0 si toutes les modalités
    ont la même fréquence ; 0,30 signifie qu'une modalité s'écarte en moyenne
    de 30 % de la fréquence de référence.
    """
    poids = table["exposition"] / table["exposition"].sum()
    variance = (poids * (table["frequence"] - frequence_reference) ** 2).sum()
    return np.sqrt(variance) / frequence_reference


def v_cramer(x, y, corrige=False):
    """V de Cramér entre deux variables qualitatives (de 0 à 1).

    Avec corrige=True, applique la correction de biais de Bergsma (2013) :
    sur un petit échantillon, une variable à nombreuses modalités rares
    obtient sinon un V gonflé par le seul hasard.
    """
    contingence = pd.crosstab(x, y)
    chi2 = chi2_contingency(contingence, correction=False)[0]
    n = contingence.to_numpy().sum()
    lignes, colonnes = contingence.shape
    if not corrige:
        return np.sqrt(chi2 / (n * (min(lignes, colonnes) - 1)))
    phi2 = max(0.0, chi2 / n - (lignes - 1) * (colonnes - 1) / (n - 1))
    lignes_c = lignes - (lignes - 1) ** 2 / (n - 1)
    colonnes_c = colonnes - (colonnes - 1) ** 2 / (n - 1)
    return np.sqrt(phi2 / max(min(lignes_c, colonnes_c) - 1, 1e-12))


def croiser_frequence(df, groupe_ligne, groupe_colonne):
    """Fréquence, exposition et écart à l'effet multiplicatif (2 variables).

    L'écart compare la fréquence observée de chaque case à celle qu'on
    attendrait si les deux effets se multipliaient simplement :
    attendu = fréquence de la ligne × fréquence de la colonne / fréquence
    globale. Un rapport de 1,3 signifie que la case est 30 % plus risquée que
    ce que chaque variable seule laisserait penser.

    Args:
        df: le jeu de données.
        groupe_ligne, groupe_colonne: séries de classes alignées sur df.

    Returns:
        Trois tableaux croisés (lignes × colonnes) : fréquence, exposition
        et rapport observé / attendu.
    """
    cles = [groupe_ligne.rename("ligne"), groupe_colonne.rename("colonne")]
    agregat = df.groupby(cles, observed=True)[["ClaimNb", "Exposure"]].sum()
    exposition = agregat["Exposure"].unstack()
    frequence_case = (agregat["ClaimNb"] / agregat["Exposure"]).unstack()

    globale = frequence(df)
    par_ligne = table_frequence(df, groupe_ligne)["frequence"]
    par_colonne = table_frequence(df, groupe_colonne)["frequence"]
    attendu = np.outer(par_ligne.reindex(frequence_case.index),
                       par_colonne.reindex(frequence_case.columns)) / globale
    rapport = frequence_case / attendu
    return frequence_case, exposition, rapport


def indice_interaction(rapport, exposition, exposition_min=500):
    """Force de l'interaction entre deux variables (0 : aucune).

    C'est l'écart moyen, en logarithme et pondéré par l'exposition, entre la
    fréquence observée et l'effet multiplicatif attendu, sur les cases assez
    exposées. Un indice de 0,10 correspond à un écart moyen d'environ 10 %.
    """
    fiable = exposition >= exposition_min
    poids = exposition.where(fiable)
    ecart = np.abs(np.log(rapport.where(fiable)))
    return float((ecart * poids).sum().sum() / poids.sum().sum())


def chercher_segments(df, groupes, taille_max=3, exposition_min=1000):
    """Calcule la fréquence de tous les segments de 2 à taille_max variables.

    Un segment est une combinaison de modalités, par exemple
    « DrivAge = 18-25 et BonusMalus = 76-100 ». Seuls les segments dont
    l'exposition atteint exposition_min années-contrat sont gardés, pour que
    leur fréquence soit assez précise.

    Args:
        df: le jeu de données.
        groupes: tableau des variables en classes, aligné sur df.
        taille_max: nombre maximal de variables combinées.
        exposition_min: exposition minimale d'un segment, en années.

    Returns:
        Un tableau avec la description du segment, ses conditions, le nombre
        de contrats, l'exposition, les sinistres, la fréquence et son
        intervalle de confiance à 95 % (approximation de Poisson).
    """
    from itertools import combinations

    lignes = []
    for taille in range(2, taille_max + 1):
        for variables in combinations(groupes.columns, taille):
            agregat = df.groupby(
                [groupes[v] for v in variables], observed=True
            ).agg(contrats=("ClaimNb", "size"),
                  exposition=("Exposure", "sum"),
                  sinistres=("ClaimNb", "sum"))
            agregat = agregat[agregat["exposition"] >= exposition_min]
            for modalites, valeurs in agregat.iterrows():
                conditions = frozenset(zip(variables, map(str, modalites)))
                lignes.append({
                    "segment": " et ".join(f"{v} = {m}"
                                           for v, m in sorted(conditions)),
                    "conditions": conditions,
                    **valeurs.to_dict(),
                })
    segments = pd.DataFrame(lignes)
    segments["frequence"] = segments["sinistres"] / segments["exposition"]
    marge = 1.96 * np.sqrt(segments["sinistres"]) / segments["exposition"]
    segments["borne_basse"] = segments["frequence"] - marge
    segments["borne_haute"] = segments["frequence"] + marge
    return segments


def selectionner_segments(segments, n=5, plus_risques=True,
                          colonne="frequence"):
    """Choisit les n segments les plus (ou les moins) risqués, sans doublon.

    Un segment est écarté s'il partage une condition avec un segment déjà
    retenu : on évite ainsi de lister cinq variantes du même groupe de
    contrats (par exemple cinq segments « BonusMalus = 101+ et ... »).

    Args:
        segments: tableau avec une colonne « conditions » (frozenset).
        n: nombre de segments à retenir.
        plus_risques: True pour les valeurs les plus élevées de colonne.
        colonne: indicateur de classement (« frequence » ou « taux »).
    """
    ordre = segments.sort_values(colonne, ascending=not plus_risques)
    retenus = []
    for _, segment in ordre.iterrows():
        if all(segment["conditions"].isdisjoint(autre["conditions"])
               for autre in retenus):
            retenus.append(segment)
        if len(retenus) == n:
            break
    return pd.DataFrame(retenus).drop(columns="conditions")


def matrice_v_cramer(df, corrige=False):
    """Matrice symétrique des V de Cramér entre toutes les colonnes de df.

    Avec corrige=True, chaque V est corrigé du biais (voir v_cramer).
    """
    colonnes = list(df.columns)
    matrice = pd.DataFrame(1.0, index=colonnes, columns=colonnes)
    for i, a in enumerate(colonnes):
        for b in colonnes[i + 1:]:
            matrice.loc[a, b] = matrice.loc[b, a] = v_cramer(
                df[a], df[b], corrige=corrige)
    return matrice


# --------------------------------------------------------------------------
# Graphiques
# --------------------------------------------------------------------------

def format_milliers(ax, axe="y"):
    """Affiche les grands nombres avec une espace comme séparateur."""
    formateur = FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", " "))
    (ax.yaxis if axe == "y" else ax.xaxis).set_major_formatter(formateur)


def format_pourcent(ax, decimales=0):
    """Affiche l'axe des ordonnées en pourcentage."""
    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda v, _: f"{v:.{decimales}%}".replace(".", ","))
    )


def tracer_barres(valeurs, titre, xlabel, ylabel, rotation=0,
                  horizontal=False, figsize=None):
    """Diagramme en barres simple d'une distribution.

    Args:
        valeurs: série indexée par modalité (effectifs ou parts).
        titre: titre, qui énonce la conclusion du graphique.
        xlabel, ylabel: libellés des axes.
        rotation: rotation des libellés de l'axe des abscisses.
        horizontal: barres horizontales (utile pour de nombreuses modalités).
        figsize: taille de la figure.

    Returns:
        La figure et l'axe matplotlib.
    """
    fig, ax = plt.subplots(figsize=figsize)
    positions = np.arange(len(valeurs))
    if horizontal:
        ax.barh(positions, valeurs.to_numpy(), color=BLEU, height=0.75)
        ax.set_yticks(positions, valeurs.index.astype(str))
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        format_milliers(ax, axe="x")
    else:
        ax.bar(positions, valeurs.to_numpy(), color=BLEU, width=0.75)
        ax.set_xticks(positions, valeurs.index.astype(str), rotation=rotation)
        ax.grid(axis="x", visible=False)
        format_milliers(ax)
    ax.set_title(titre)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.tight_layout()
    return fig, ax


def tracer_effectifs_numeriques(effectifs, titre, xlabel, ylabel, xlim=None,
                                figsize=None):
    """Barres d'effectifs pour une variable numérique discrète (un pas = 1).

    Args:
        effectifs: série indexée par valeur numérique (value_counts trié).
        titre: titre, qui énonce la conclusion du graphique.
        xlabel, ylabel: libellés des axes.
        xlim: bornes affichées en abscisse ; les valeurs au-delà ne sont pas
            représentées (à signaler dans le commentaire).
        figsize: taille de la figure.

    Returns:
        La figure et l'axe matplotlib.
    """
    fig, ax = plt.subplots(figsize=figsize)
    ax.bar(effectifs.index, effectifs.to_numpy(), color=BLEU, width=0.85)
    if xlim is not None:
        ax.set_xlim(*xlim)
    ax.set_title(titre)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)
    format_milliers(ax)
    fig.tight_layout()
    return fig, ax


def tracer_courbe(x, y, titre, xlabel, ylabel, figsize=None):
    """Courbe simple, avec l'axe des ordonnées en pourcentage.

    Returns:
        La figure et l'axe matplotlib.
    """
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(x, y, color=BLEU, linewidth=2)
    ax.set_ylim(0, max(y) * 1.1)
    format_pourcent(ax)
    ax.set_title(titre)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.tight_layout()
    return fig, ax


def tracer_histogramme_log(serie, titre, xlabel, ylabel, nb_classes=40,
                           figsize=None):
    """Histogramme sur une échelle logarithmique (classes égales en log).

    Args:
        serie: valeurs strictement positives.
        titre: titre, qui énonce la conclusion du graphique.
        xlabel, ylabel: libellés des axes.
        nb_classes: nombre de classes de l'histogramme.
        figsize: taille de la figure.

    Returns:
        La figure et l'axe matplotlib.
    """
    bornes = np.logspace(np.log10(serie.min()), np.log10(serie.max()),
                         nb_classes + 1)
    # Bornes extrêmes fixées exactement : l'arrondi de logspace pourrait
    # exclure la valeur maximale de l'histogramme.
    bornes[0], bornes[-1] = serie.min(), serie.max()
    fig, ax = plt.subplots(figsize=figsize)
    ax.hist(serie, bins=bornes, color=BLEU, edgecolor="white", linewidth=0.6)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(
        FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", " "))
    )
    ax.set_title(titre)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)
    format_milliers(ax)
    fig.tight_layout()
    return fig, ax


def tracer_risque(table, table_controle, frequence_reference, titre, xlabel,
                  libelles=(LIBELLE_COMPLET, LIBELLE_SANS_TETE),
                  nom_reference="Référence", rotation=0, figsize=(9, 5.2)):
    """Fréquence de sinistres (courbe) et exposition (barres) par modalité.

    Les deux mesures n'ont pas la même échelle : elles sont tracées dans deux
    panneaux superposés qui partagent l'axe des abscisses, plutôt que sur un
    graphique à deux axes verticaux, qui suggérerait un lien artificiel.

    Args:
        table: résultat de table_frequence pour la lecture principale ; ses
            barres d'exposition sont tracées dans le panneau du bas.
        table_controle: idem pour la lecture de contrôle (même index), ou
            None.
        frequence_reference: fréquence tracée en ligne de référence.
        titre: titre, qui énonce la conclusion du graphique.
        xlabel: libellé de l'axe des abscisses.
        libelles: noms de la courbe principale et de la courbe de contrôle.
        nom_reference: nom affiché à côté de la ligne de référence.
        rotation: rotation des libellés des modalités.
        figsize: taille de la figure.

    Returns:
        La figure matplotlib.
    """
    fig, (ax_freq, ax_expo) = plt.subplots(
        2, 1, sharex=True, figsize=figsize,
        gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.08},
    )
    positions = np.arange(len(table))
    frequence_globale = frequence_reference

    # Panneau du haut : fréquence de sinistres.
    ax_freq.plot(positions, table["frequence"], color=BLEU, linewidth=2,
                 marker="o", markersize=6, label=libelles[0])
    if table_controle is not None:
        controle = table_controle.reindex(table.index)
        ax_freq.plot(positions, controle["frequence"], color=ORANGE,
                     linewidth=2, linestyle="--", marker="o", markersize=5,
                     label=libelles[1])
    ax_freq.axhline(frequence_globale, color=ENCRE, linewidth=1, linestyle=":")
    ax_freq.annotate(
        f"{nom_reference} : {frequence_globale:.1%}".replace(".", ","),
        xy=(1, frequence_globale), xycoords=("axes fraction", "data"),
        xytext=(0, 4), textcoords="offset points", ha="right", va="bottom",
        color=ENCRE, fontsize=9,
    )
    # Marge en haut pour que l'étiquette du portefeuille reste lisible.
    haut = max(table["frequence"].max(), frequence_globale)
    if table_controle is not None:
        haut = max(haut, table_controle["frequence"].max())
    ax_freq.set_ylim(0, haut * 1.12)
    ax_freq.set_ylabel("Fréquence annuelle")
    format_pourcent(ax_freq)
    # Légende entre le titre et le graphique, pour ne masquer aucun point.
    ax_freq.set_title(titre, pad=26)
    ax_freq.legend(loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=9,
                   ncol=2, borderaxespad=0.2, handlelength=2.5)
    ax_freq.grid(axis="x", visible=False)

    # Panneau du bas : exposition, qui indique la fiabilité de chaque point.
    ax_expo.bar(positions, table["part_exposition"], color=BLEU_CLAIR,
                width=0.75)
    ax_expo.set_ylabel("Part de\nl'exposition")
    format_pourcent(ax_expo)
    ax_expo.set_xticks(positions, table.index.astype(str), rotation=rotation,
                       ha="right" if rotation else "center")
    ax_expo.set_xlabel(xlabel)
    ax_expo.grid(axis="x", visible=False)

    fig.align_ylabels([ax_freq, ax_expo])
    fig.subplots_adjust(left=0.1, right=0.98, top=0.88,
                        bottom=0.24 if rotation else 0.14)
    return fig


def tracer_matrice(matrice, titre, figsize=(7.5, 6.2), taille_texte=8.5,
                   seuil_annotation=0.0):
    """Carte de chaleur annotée d'une matrice symétrique entre 0 et 1.

    Args:
        matrice: matrice carrée de valeurs entre 0 et 1.
        titre: titre, qui énonce le constat.
        figsize: taille de la figure.
        taille_texte: taille des valeurs écrites dans les cases.
        seuil_annotation: seules les valeurs au moins égales sont écrites,
            pour garder lisible une grande matrice. Au-delà de 0, la
            diagonale (toujours égale à 1) n'est pas écrite non plus.
    """
    fig, ax = plt.subplots(figsize=figsize)
    image = ax.imshow(matrice.to_numpy(), cmap="Blues", vmin=0, vmax=1)
    n = len(matrice)
    ax.set_xticks(range(n), matrice.columns, rotation=45, ha="right")
    ax.set_yticks(range(n), matrice.index)
    for i in range(n):
        for j in range(n):
            valeur = matrice.iat[i, j]
            if seuil_annotation > 0 and (i == j or valeur < seuil_annotation):
                continue
            ax.text(j, i, f"{valeur:.2f}".replace(".", ","), ha="center",
                    va="center", fontsize=taille_texte,
                    color="white" if valeur > 0.55 else ENCRE_FORTE)
    ax.grid(False)
    for cote in ax.spines.values():
        cote.set_visible(False)
    barre = fig.colorbar(image, ax=ax, fraction=0.04, pad=0.03)
    barre.set_label("V de Cramér")
    barre.outline.set_visible(False)
    ax.set_title(titre)
    fig.tight_layout()
    return fig


def tracer_carte_frequence(frequence_case, exposition, titre, ylabel, xlabel,
                           exposition_min=500, figsize=(8, 5), unite="ans",
                           libelle_barre="Fréquence annuelle",
                           legende=None):
    """Carte de chaleur des fréquences, avec l'exposition dans chaque case.

    Les cases dont l'exposition est inférieure à exposition_min sont
    grisées : leur valeur repose sur trop peu de données. La fonction sert
    aussi aux taux de fraude : il suffit de passer les taux, les effectifs,
    unite="décl." et les libellés adaptés.

    Args:
        frequence_case, exposition: tableaux croisés de même forme (valeur
            à colorer, et volume qui la fonde).
        titre: titre, qui énonce le constat.
        ylabel, xlabel: libellés des axes (lignes, puis colonnes).
        exposition_min: seuil sous lequel une case est jugée peu fiable.
        figsize: taille de la figure.
        unite: unité du volume affiché dans chaque case.
        libelle_barre: libellé de l'échelle de couleur.
        legende: note de bas de figure ; une note par défaut sinon.

    Returns:
        La figure matplotlib.
    """
    if legende is None:
        legende = ("Chaque case : fréquence et exposition (années-contrat). "
                   f"Cases grises : moins de {exposition_min} "
                   "années-contrat.")
    fiable = exposition >= exposition_min
    valeurs = frequence_case.where(fiable)
    fig, ax = plt.subplots(figsize=figsize)
    carte = plt.get_cmap("Blues").copy()
    carte.set_bad(GRILLE)
    image = ax.imshow(valeurs.to_numpy(dtype=float), cmap=carte, vmin=0,
                      aspect="auto")
    maximum = np.nanmax(valeurs.to_numpy(dtype=float))
    for i in range(valeurs.shape[0]):
        for j in range(valeurs.shape[1]):
            expo = exposition.iat[i, j]
            if np.isnan(expo):
                continue
            freq = frequence_case.iat[i, j]
            # Nombres au format français ; l'unité est ajoutée ensuite pour
            # ne pas transformer son point éventuel (« décl. »).
            nombres = (f"{freq:.1%}\n{expo:,.0f}".replace(",", " ")
                       .replace(".", ","))
            texte = f"{nombres} {unite}"
            fonce = fiable.iat[i, j] and freq > 0.6 * maximum
            ax.text(j, i, texte, ha="center", va="center", fontsize=8,
                    color="white" if fonce else ENCRE_FORTE)
    ax.set_xticks(range(valeurs.shape[1]), valeurs.columns.astype(str))
    ax.set_yticks(range(valeurs.shape[0]), valeurs.index.astype(str))
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(False)
    for cote in ax.spines.values():
        cote.set_visible(False)
    barre = fig.colorbar(image, ax=ax, fraction=0.04, pad=0.03)
    barre.set_label(libelle_barre)
    barre.ax.yaxis.set_major_formatter(
        FuncFormatter(lambda v, _: f"{v:.0%}"))
    barre.outline.set_visible(False)
    ax.set_title(titre)
    fig.text(0.01, 0.01, legende, fontsize=8, color=ENCRE)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def tracer_segments(segments, frequence_reference, titre, figsize=(9, 5.5),
                    colonne="frequence", colonne_libelle="segment",
                    xlabel="Fréquence annuelle", nom_reference="Fréquence",
                    nom_element="Segments", legende_dehors=False):
    """Barres horizontales par segment, avec intervalle de confiance à 95 %.

    Args:
        segments: tableau issu de selectionner_segments (une ou deux listes
            concaténées), avec une colonne « groupe » (« Plus risqués » ou
            « Moins risqués ») et les colonnes borne_basse et borne_haute.
        frequence_reference: valeur moyenne, tracée en ligne verticale.
        titre: titre, qui énonce le constat.
        figsize: taille de la figure.
        colonne: valeur tracée (« frequence » ou « taux »).
        colonne_libelle: colonne qui décrit chaque segment.
        xlabel: libellé de l'axe horizontal.
        nom_reference: nom de la valeur de référence dans la légende.
        nom_element: nom des éléments dans la légende (« Segments »,
            « Profils »…).
        legende_dehors: place la légende à droite du graphique, pour ne
            masquer aucune barre.

    Returns:
        La figure matplotlib.
    """
    fig, ax = plt.subplots(figsize=figsize)
    positions = np.arange(len(segments))
    couleurs = [ORANGE if g == "Plus risqués" else BLEU
                for g in segments["groupe"]]
    ax.barh(positions, segments[colonne], color=couleurs, height=0.7)
    ax.errorbar(segments[colonne], positions,
                xerr=[segments[colonne] - segments["borne_basse"],
                      segments["borne_haute"] - segments[colonne]],
                fmt="none", ecolor=ENCRE, elinewidth=1, capsize=3)
    ax.axvline(frequence_reference, color=ENCRE, linewidth=1, linestyle=":")
    ax.set_yticks(positions, segments[colonne_libelle], fontsize=8.5)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel(f"{xlabel} (trait : intervalle de confiance à 95 %)")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(left=0)
    # Légende construite à la main : un élément par groupe présent.
    elements = [Patch(color=couleur, label=f"{nom_element} les {texte}")
                for groupe, couleur, texte in (
                    ("Plus risqués", ORANGE, "plus risqués"),
                    ("Moins risqués", BLEU, "moins risqués"))
                if groupe in set(segments["groupe"])]
    elements.append(Line2D([], [], color=ENCRE, linestyle=":",
                           label=f"{nom_reference} de référence"))
    if legende_dehors:
        ax.legend(handles=elements, loc="upper left",
                  bbox_to_anchor=(1.01, 1), fontsize=9)
    else:
        ax.legend(handles=elements, loc="lower right", fontsize=9)
    ax.set_title(titre)
    fig.tight_layout()
    return fig


def enregistrer(fig, nom):
    """Enregistre une figure dans reports/figures/ au format PNG.

    Args:
        fig: la figure matplotlib.
        nom: nom du fichier sans extension, par exemple « freq_01_claimnb ».

    Returns:
        Le chemin du fichier écrit.
    """
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    chemin = FIGURES_DIR / f"{nom}.png"
    fig.savefig(chemin, bbox_inches="tight", facecolor="white")
    return chemin


# --------------------------------------------------------------------------
# Cible binaire (fraude) : taux par modalité, croisements et profils
# --------------------------------------------------------------------------

MOIS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct",
        "Nov", "Dec"]
JOURS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday",
         "Sunday"]

# Ordre naturel des modalités de fraud_oracle : elles sont stockées en
# texte, et seraient sinon triées par ordre alphabétique.
ORDRES_FRAUDE = {
    "Month": MOIS,
    "MonthClaimed": MOIS,
    "DayOfWeek": JOURS,
    "DayOfWeekClaimed": JOURS,
    "VehiclePrice": ["less than 20000", "20000 to 29000", "30000 to 39000",
                     "40000 to 59000", "60000 to 69000", "more than 69000"],
    "AgeOfVehicle": ["new", "2 years", "3 years", "4 years", "5 years",
                     "6 years", "7 years", "more than 7"],
    "AgeOfPolicyHolder": ["16 to 17", "18 to 20", "21 to 25", "26 to 30",
                          "31 to 35", "36 to 40", "41 to 50", "51 to 65",
                          "over 65"],
    "PastNumberOfClaims": ["none", "1", "2 to 4", "more than 4"],
    "NumberOfSuppliments": ["none", "1 to 2", "3 to 5", "more than 5"],
    "AddressChange_Claim": ["under 6 months", "1 year", "2 to 3 years",
                            "4 to 8 years", "no change"],
    "NumberOfCars": ["1 vehicle", "2 vehicles", "3 to 4", "5 to 8",
                     "more than 8"],
    "Days_Policy_Accident": ["none", "1 to 7", "8 to 15", "15 to 30",
                             "more than 30"],
    "Days_Policy_Claim": ["none", "8 to 15", "15 to 30", "more than 30"],
}


def taux_par_modalite(df, groupe, cible="FraudFound_P", effectif_min=30,
                      ordre=None):
    """Nombre de déclarations, de fraudes et taux de fraude par modalité.

    Args:
        df: le jeu de données.
        groupe: nom de colonne, ou série alignée sur df.
        cible: colonne binaire (1 = fraude constatée).
        effectif_min: en dessous, la modalité est signalée comme peu fiable.
        ordre: ordre d'affichage des modalités ; sinon, ordre de l'index.

    Returns:
        Un tableau indexé par modalité : déclarations, fraudes, taux, part
        des fraudes totales et indicateur de fiabilité.
    """
    table = df.groupby(groupe, observed=True)[cible].agg(
        declarations="size", fraudes="sum")
    if ordre is not None:
        table = table.reindex([m for m in ordre if m in table.index]
                              + [m for m in table.index if m not in ordre])
    table["taux"] = table["fraudes"] / table["declarations"]
    table["part_des_fraudes"] = table["fraudes"] / df[cible].sum()
    table["fiable"] = table["declarations"] >= effectif_min
    return table


def quasi_constantes(df, colonnes, seuil=0.95):
    """Variables dont la modalité la plus fréquente dépasse le seuil.

    Returns:
        Un tableau : modalité dominante et sa part, par part décroissante.
    """
    lignes = []
    for colonne in colonnes:
        parts = df[colonne].value_counts(normalize=True)
        if parts.iloc[0] > seuil:
            lignes.append({"variable": colonne,
                           "modalité dominante": parts.index[0],
                           "part": parts.iloc[0]})
    return pd.DataFrame(lignes).sort_values("part", ascending=False)


def croiser_taux(df, groupe_ligne, groupe_colonne, cible="FraudFound_P"):
    """Taux de fraude et effectifs pour deux variables croisées.

    Returns:
        Deux tableaux croisés (lignes × colonnes) : taux et effectifs.
    """
    cles = [groupe_ligne.rename("ligne"), groupe_colonne.rename("colonne")]
    agregat = df.groupby(cles, observed=True)[cible].agg(["mean", "size"])
    return agregat["mean"].unstack(), agregat["size"].unstack()


def chercher_profils(df, groupes, cible="FraudFound_P", taille_max=3,
                     effectif_min=100):
    """Taux de fraude de toutes les combinaisons de 2 à taille_max variables.

    Seuls les profils d'au moins effectif_min déclarations sont gardés.
    L'intervalle de confiance à 95 % est celui de Wilson, adapté aux
    proportions faibles.

    Returns:
        Un tableau : profil, conditions, déclarations, fraudes, taux, part
        des fraudes totales et bornes de l'intervalle de confiance.
    """
    from itertools import combinations

    lignes = []
    for taille in range(2, taille_max + 1):
        for variables in combinations(groupes.columns, taille):
            agregat = df.groupby([groupes[v] for v in variables],
                                 observed=True)[cible].agg(
                declarations="size", fraudes="sum")
            agregat = agregat[agregat["declarations"] >= effectif_min]
            for modalites, valeurs in agregat.iterrows():
                conditions = frozenset(zip(variables, map(str, modalites)))
                lignes.append({
                    "profil": " et ".join(f"{v} = {m}"
                                          for v, m in sorted(conditions)),
                    "conditions": conditions,
                    "declarations": valeurs["declarations"],
                    "fraudes": valeurs["fraudes"],
                })
    profils = pd.DataFrame(lignes)
    n = profils["declarations"]
    p = profils["fraudes"] / n
    profils["taux"] = p
    profils["part_des_fraudes"] = profils["fraudes"] / df[cible].sum()
    z = 1.96
    centre = (p + z ** 2 / (2 * n)) / (1 + z ** 2 / n)
    marge = (z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2))
             / (1 + z ** 2 / n))
    profils["borne_basse"] = centre - marge
    profils["borne_haute"] = centre + marge
    return profils


def score_par_profils(df, groupes, cible="FraudFound_P", taille_max=3,
                      effectif_min=100):
    """Score descriptif de suspicion de chaque déclaration.

    Le score est le taux de fraude le plus élevé parmi tous les profils
    (combinaisons de 2 à taille_max variables, d'au moins effectif_min
    déclarations) auxquels la déclaration appartient. Ce n'est pas un
    modèle : les taux sont mesurés sur les données mêmes qu'on évalue, ce
    qui rend toute mesure de performance optimiste.
    """
    from itertools import combinations

    score = pd.Series(0.0, index=df.index)
    for taille in range(2, taille_max + 1):
        for variables in combinations(groupes.columns, taille):
            groupe = df.groupby([groupes[v] for v in variables],
                                observed=True)[cible]
            taux = groupe.transform("mean")
            effectif = groupe.transform("size")
            score = np.fmax(score, taux.where(effectif >= effectif_min, 0.0))
    return score


def tracer_courbe_capture(score, cible, part_marquee=0.05, titre="",
                          figsize=(7, 5)):
    """Part des fraudes trouvées selon la part des dossiers inspectés.

    Les dossiers sont inspectés du score le plus élevé au plus faible. La
    diagonale correspond à une inspection au hasard.

    Args:
        score: score de suspicion de chaque dossier.
        cible: série binaire (1 = fraude), alignée sur score.
        part_marquee: part de dossiers inspectés mise en évidence.
        titre: titre, qui énonce le constat.
        figsize: taille de la figure.

    Returns:
        La figure, et la part des fraudes trouvée à part_marquee.
    """
    ordre = score.sort_values(ascending=False, kind="stable").index
    trouvees = cible.loc[ordre].cumsum().to_numpy() / cible.sum()
    inspectes = np.arange(1, len(ordre) + 1) / len(ordre)
    capture = trouvees[int(np.ceil(part_marquee * len(ordre))) - 1]

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(inspectes, trouvees, color=BLEU, linewidth=2,
            label="Dossiers classés selon les profils")
    ax.plot([0, 1], [0, 1], color=ENCRE, linewidth=1, linestyle=":",
            label="Inspection au hasard")
    ax.plot([part_marquee], [capture], "o", color=ORANGE, markersize=8)
    ax.annotate(f"{part_marquee:.0%} des dossiers → {capture:.0%} des "
                "fraudes".replace(".", ","), (part_marquee, capture),
                xytext=(14, -18), textcoords="offset points", color=ENCRE,
                fontsize=9)
    for axe in (ax.xaxis, ax.yaxis):
        axe.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Part des dossiers inspectés")
    ax.set_ylabel("Part des fraudes trouvées")
    ax.legend(loc="lower right", fontsize=9)
    ax.set_title(titre)
    fig.tight_layout()
    return fig, capture


def tracer_grille_barres(tables, colonne, titres, titre_figure,
                         reference=None, effectif_min=30, ncols=2,
                         format_valeur="{:.1%}"):
    """Petits graphiques en barres horizontales, un par variable.

    Chaque barre porte sa valeur et son effectif. Les modalités de moins de
    effectif_min déclarations sont grisées et marquées « peu fiable ».

    Args:
        tables: dictionnaire {variable: tableau} avec les colonnes
            « declarations » et colonne.
        colonne: valeur à tracer (« part » ou « taux »).
        titres: dictionnaire {variable: titre court qui énonce le constat}.
        titre_figure: titre général de la figure.
        reference: valeur tracée en ligne verticale (taux moyen), ou None.
        effectif_min: seuil de fiabilité.
        ncols: nombre de colonnes de la grille.
        format_valeur: format d'affichage de la valeur.

    Returns:
        La figure matplotlib.
    """
    variables = list(tables)
    nrows = int(np.ceil(len(variables) / ncols))
    modalites = [max(len(tables[v]) for v in variables[i * ncols:
                                                         (i + 1) * ncols])
                 for i in range(nrows)]
    fig, axes = plt.subplots(
        nrows, ncols, squeeze=False,
        figsize=(6.4 * ncols, sum(0.3 * m + 1.2 for m in modalites)),
        gridspec_kw={"height_ratios": [m + 3 for m in modalites]})
    maximum = max(t[colonne].max() for t in tables.values())
    for ax, variable in zip(axes.flat, variables):
        table = tables[variable]
        positions = np.arange(len(table))
        fiable = table["declarations"] >= effectif_min
        ax.barh(positions, table[colonne],
                color=[BLEU if f else GRISE_PEU_FIABLE for f in fiable],
                height=0.7)
        for position, (valeur, n, ok) in enumerate(
                zip(table[colonne], table["declarations"], fiable)):
            texte = (format_valeur.format(valeur).replace(".", ",")
                     + f"  (n = {n:,.0f}".replace(",", " ")
                     + (", peu fiable)" if not ok else ")"))
            ax.text(valeur + maximum * 0.015, position, texte, va="center",
                    fontsize=7.5, color=ENCRE)
        if reference is not None:
            ax.axvline(reference, color=ENCRE, linewidth=1, linestyle=":")
        ax.set_yticks(positions, table.index.astype(str), fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, maximum * 1.6)
        # Une part ne dépasse jamais 100 % : pas de graduation au-delà
        # (l'espace à droite ne sert qu'aux étiquettes).
        graduations = [g for g in ax.get_xticks() if 0 <= g <= 1 + 1e-9]
        ax.set_xticks(graduations)
        ax.set_xlim(0, maximum * 1.6)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{variable} : {titres[variable]}", fontsize=9.5,
                     fontweight="bold", loc="left")
    for ax in list(axes.flat)[len(variables):]:
        ax.set_visible(False)
    fig.suptitle(titre_figure, x=0.01, ha="left", fontsize=13,
                 fontweight="bold", color=ENCRE_FORTE)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    return fig


# --------------------------------------------------------------------------
# Analyses complémentaires : recoupement, groupes et tests
# --------------------------------------------------------------------------

# Profil tarifaire de freMTPL2freq : toutes les caractéristiques du risque.
VARIABLES_PROFIL = ["Area", "VehPower", "VehAge", "DrivAge", "BonusMalus",
                    "VehBrand", "VehGas", "Density", "Region"]


def sinistres_par_contrat(freq, sev):
    """Nombre de sinistres de freMTPL2sev pour chaque ligne de freMTPL2freq.

    Returns:
        Une série alignée sur freq (0 si le contrat est absent de sev).
    """
    compte = sev.groupby("IDpol").size()
    return freq["IDpol"].astype(int).map(compte).fillna(0).astype(int)


def concordance_sinistres(claimnb, n_sev):
    """Classe chaque contrat selon l'accord entre ClaimNb et freMTPL2sev.

    Args:
        claimnb: nombre de sinistres déclaré dans freMTPL2freq.
        n_sev: nombre de sinistres trouvés dans freMTPL2sev (même index).

    Returns:
        Une série de libellés : accord, désaccord ou absence dans sev.
    """
    conditions = [
        (claimnb == 0) & (n_sev == 0),
        (claimnb > 0) & (n_sev == 0),
        claimnb == n_sev,
        claimnb > n_sev,
        claimnb < n_sev,
    ]
    libelles = [
        "non sinistré, absent de sev",
        "sinistré, absent de sev",
        "ClaimNb = sev",
        "ClaimNb > sev (présent dans sev)",
        "ClaimNb < sev",
    ]
    return pd.Series(np.select(conditions, libelles, default="autre"),
                     index=claimnb.index)


def identifiant_groupe(df, variables=None):
    """Numéro de groupe : lignes ayant exactement le même profil tarifaire."""
    variables = VARIABLES_PROFIL if variables is None else variables
    return df.groupby(variables, sort=False, observed=True).ngroup()


def independance_conditionnelle(df, variable, cible, strates):
    """Test du khi-deux de l'indépendance entre variable et cible, à strates
    égales (somme des khi-deux calculés dans chaque strate).

    Il répond à la question : « variable apporte-t-elle une information sur
    la cible au-delà de ce que disent déjà les strates ? ». Les strates où
    la variable ou la cible ne varie pas sont ignorées.

    Returns:
        Le khi-deux total, ses degrés de liberté et la p-valeur.
    """
    from scipy.stats import chi2, chi2_contingency

    total, degres = 0.0, 0
    for _, strate in df.groupby(strates, observed=True):
        table = pd.crosstab(strate[variable], strate[cible])
        if table.shape[0] > 1 and table.shape[1] > 1:
            khi2, _, ddl, _ = chi2_contingency(table, correction=False)
            total, degres = total + khi2, degres + ddl
    return total, degres, chi2.sf(total, degres)
