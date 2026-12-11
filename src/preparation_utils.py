"""Fonctions communes à la préparation des données.

Règle R3 : tout choix qui dépend des données (bornes de classes, modalités
rares, modalité de référence) est calculé sur l'apprentissage seul, puis
appliqué tel quel au test. Les fonctions « apprendre_* » renvoient donc une
règle (bornes, correspondance de modalités), et les fonctions « appliquer_* »
l'appliquent à n'importe quel jeu.
"""

import json

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR


# --------------------------------------------------------------------------
# Classes de variables numériques
# --------------------------------------------------------------------------

def libelles_classes(bornes):
    """Libellés lisibles des classes ]b_i, b_i+1] d'une variable entière.

    Exemple : bornes [17, 20, 25, inf] -> ["18-20", "21-25", "26+"].
    """
    libelles = []
    for bas, haut in zip(bornes[:-1], bornes[1:]):
        debut = int(bas) + 1
        if np.isinf(haut):
            libelles.append(f"{debut}+")
        elif debut == int(haut):
            libelles.append(str(debut))
        else:
            libelles.append(f"{debut}-{int(haut)}")
    return libelles


def apprendre_bornes(valeurs, sinistres, bornes_proposees, min_sinistres):
    """Fusionne les classes proposées qui comptent trop peu de sinistres.

    Tant qu'une classe compte moins de min_sinistres sinistres dans
    l'apprentissage, elle est fusionnée avec sa voisine la moins fournie
    (une seule voisine pour la première et la dernière classe).

    Args:
        valeurs: variable numérique (apprentissage).
        sinistres: nombre de sinistres de chaque ligne (apprentissage).
        bornes_proposees: bornes de départ, issues de l'étude exploratoire.
        min_sinistres: nombre minimal de sinistres par classe.

    Returns:
        La liste des bornes retenues.
    """
    bornes = list(bornes_proposees)
    while len(bornes) > 2:
        classes = pd.cut(valeurs, bornes, labels=False)
        par_classe = (sinistres.groupby(classes).sum()
                      .reindex(range(len(bornes) - 1), fill_value=0))
        faible = int(par_classe.idxmin())
        if par_classe.iloc[faible] >= min_sinistres:
            break
        if faible == 0:
            voisine = 1
        elif faible == len(par_classe) - 1:
            voisine = faible - 1
        else:
            voisine = (faible - 1 if par_classe.iloc[faible - 1]
                       <= par_classe.iloc[faible + 1] else faible + 1)
        # Supprimer la borne qui sépare la classe faible de sa voisine.
        del bornes[max(faible, voisine)]
    return bornes


def appliquer_bornes(valeurs, bornes):
    """Découpe une variable selon des bornes, en catégorie ordonnée."""
    return pd.cut(valeurs, bornes, labels=libelles_classes(bornes),
                  ordered=True)


# --------------------------------------------------------------------------
# Modalités rares
# --------------------------------------------------------------------------

def apprendre_regroupement(serie, seuil, nom_autres="autre"):
    """Correspondance qui regroupe les modalités rares d'une variable nominale.

    Une modalité est rare si son effectif (seuil entier) ou sa part (seuil
    inférieur à 1) dans l'apprentissage est sous le seuil. Les modalités
    rares sont réunies en une seule. S'il n'y en a qu'une, elle est réunie
    à la modalité non rare la moins fréquente, pour qu'un regroupement ait
    lieu réellement.

    Args:
        serie: variable nominale (apprentissage).
        seuil: effectif minimal (entier) ou part minimale (réel < 1).
        nom_autres: libellé du groupe s'il réunit plus de trois modalités.

    Returns:
        Un dictionnaire {modalité d'origine: modalité regroupée} couvrant
        toutes les modalités de l'apprentissage.
    """
    comptes = serie.value_counts()
    mesure = comptes / comptes.sum() if seuil < 1 else comptes
    rares = list(mesure[mesure < seuil].index)
    if len(rares) == 1 and len(comptes) > 2:
        rares.append(comptes.drop(rares).idxmin())
    if len(rares) <= 1:
        return {m: m for m in comptes.index}
    libelle = ("+".join(sorted(map(str, rares))) if len(rares) <= 3
               else nom_autres)
    return {m: (libelle if m in rares else m) for m in comptes.index}


def appliquer_regroupement(serie, correspondance, inconnue="autre"):
    """Applique une correspondance ; une modalité absente de l'apprentissage
    rejoint le groupe des modalités rares (ou « inconnue » s'il n'y en a pas).
    """
    groupes_rares = [v for k, v in correspondance.items() if k != v]
    defaut = groupes_rares[0] if groupes_rares else inconnue
    return serie.map(lambda m: correspondance.get(m, defaut)
                     if pd.notna(m) else m)


def apprendre_fusion_ordinale(serie, ordre, effectif_min):
    """Fusionne les modalités ordonnées rares avec leur voisine.

    Contrairement à un groupe « autre », la fusion avec une voisine garde
    l'ordre des tranches (D8). Une modalité rare est fusionnée avec sa
    voisine la moins fréquente, jusqu'à ce que toutes atteignent le seuil.

    Returns:
        Un dictionnaire {modalité d'origine: modalité fusionnée} et l'ordre
        des modalités fusionnées.
    """
    blocs = [[m] for m in ordre]
    comptes = serie.value_counts()

    def effectif(bloc):
        return int(sum(comptes.get(m, 0) for m in bloc))

    while len(blocs) > 1:
        effectifs = [effectif(b) for b in blocs]
        faible = int(np.argmin(effectifs))
        if effectifs[faible] >= effectif_min:
            break
        if faible == 0:
            voisine = 1
        elif faible == len(blocs) - 1:
            voisine = faible - 1
        else:
            voisine = (faible - 1 if effectifs[faible - 1]
                       <= effectifs[faible + 1] else faible + 1)
        premier, second = sorted((faible, voisine))
        blocs[premier] = blocs[premier] + blocs[second]
        del blocs[second]
    libelles = [b[0] if len(b) == 1 else f"{b[0]} à {b[-1]}" for b in blocs]
    correspondance = {m: lib for b, lib in zip(blocs, libelles) for m in b}
    return correspondance, libelles


# --------------------------------------------------------------------------
# Modalités de référence et écriture
# --------------------------------------------------------------------------

def mettre_reference_en_tete(serie, reference, ordonnee=False):
    """Catégorie dont la première modalité est la référence."""
    autres = [m for m in serie.cat.categories if m != reference]
    return serie.cat.set_categories([reference] + autres, ordered=ordonnee)


def ecrire_json(donnees, nom):
    """Écrit un dictionnaire en JSON lisible dans data/processed/."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    chemin = PROCESSED_DIR / nom
    chemin.write_text(json.dumps(donnees, ensure_ascii=False, indent=2,
                                 default=str), encoding="utf-8")
    return chemin


def ecrire_parquet(df, nom):
    """Écrit un tableau au format parquet dans data/processed/."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    chemin = PROCESSED_DIR / nom
    df.to_parquet(chemin, index=False)
    return chemin
