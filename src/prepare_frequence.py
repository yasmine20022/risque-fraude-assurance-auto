"""Préparation de freMTPL2freq pour la modélisation de la fréquence.

Commande (depuis la racine du projet) : python -m src.prepare_frequence

Chaque traitement cite la décision du journal qu'il applique
(reports/conclusion_freMTPL2freq.md, mis à jour par
reports/analyse_complementaire.md). Les règles transversales R1 à R7 sont
rappelées dans reports/preparation.md.

Sorties dans data/processed/ :
- freq_glm_train.parquet, freq_glm_test.parquet : version GLM ;
- freq_boost_train.parquet, freq_boost_test.parquet : version boosting ;
- freq_variables.json : listes de variables, règles apprises, découpage.
"""

import os

# Un seul fil de calcul pour numpy : limite la mémoire réservée au démarrage.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

from src.config import SEED  # noqa: E402
from src.data_loader import load_fremtpl2freq, load_fremtpl2sev  # noqa: E402
from src.eda_utils import VARIABLES_PROFIL  # noqa: E402
from src.preparation_utils import (  # noqa: E402
    appliquer_bornes,
    appliquer_regroupement,
    apprendre_bornes,
    apprendre_regroupement,
    ecrire_json,
    ecrire_parquet,
    libelles_classes,
)

INF = np.inf

# Valeurs attendues après la correction de la cible (analyse complémentaire).
SINISTRES_ATTENDUS = 26_444
FREQUENCE_ATTENDUE = 0.0738

# Bornes proposées pour les classes du GLM (D13, D4, D11), issues des
# graphiques de l'étude exploratoire (section 5). Chaque classe ]b_i, b_i+1]
# doit compter au moins MIN_SINISTRES sinistres dans l'apprentissage, sinon
# elle est fusionnée avec sa voisine (R3).
BORNES_PROPOSEES = {
    # Forte baisse jusqu'à 30-40 ans, puis plateau.
    "DrivAge": [17, 20, 25, 30, 40, 50, 60, 70, INF],
    # Paliers de la grille bonus-malus ; regroupement au-delà de 125 (D13).
    "BonusMalus": [49, 50, 60, 70, 80, 90, 100, 125, INF],
    # Véhicules neufs, puis tranches ; regroupement au-delà de 20 ans (D11).
    "VehAge": [-1, 0, 2, 5, 10, 15, 20, INF],
    # Une classe par puissance ; regroupement au-delà de 12 (D11).
    "VehPower": [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, INF],
}
MIN_SINISTRES = 100

# Classes larges pour l'interaction âge × bonus-malus (D16), reprises de
# l'étude (section 6).
BORNES_LARGES = {
    "DrivAge": [17, 25, 30, 50, 70, INF],
    "BonusMalus": [49, 50, 75, 100, INF],
}

# Modalités rares : moins de 1 % des contrats de l'apprentissage (D11).
SEUIL_RARE = 0.01

# Colonnes de diagnostic : stockées, jamais variables explicatives (R5).
DIAGNOSTIC = ["IDpol", "ClaimNb_brut", "Exposure_brut", "VehAge_brut",
              "bloc_tete", "groupe_id", "fold"]


# --------------------------------------------------------------------------
# Étapes A1 à A5 : correction, groupes, nettoyage, découpage
# --------------------------------------------------------------------------

def charger_et_corriger():
    """A1 et A2 : cible corrigée par freMTPL2sev, bloc de tête, groupes."""
    df = load_fremtpl2freq()
    sev = load_fremtpl2sev()

    # D3 (mise à jour) : ClaimNb remplacé par le nombre de sinistres de
    # freMTPL2sev ; la valeur d'origine est gardée pour traçabilité (R5).
    df["ClaimNb_brut"] = df["ClaimNb"]
    sinistres_sev = sev.groupby("IDpol").size()
    df["ClaimNb"] = (df["IDpol"].astype(int).map(sinistres_sev)
                     .fillna(0).astype(int))
    frequence = df["ClaimNb"].sum() / df["Exposure"].sum()
    assert df["ClaimNb"].sum() == SINISTRES_ATTENDUS, df["ClaimNb"].sum()
    assert round(frequence, 4) == FREQUENCE_ATTENDUE, frequence

    # D3 : indicatrice du bloc de tête (diagnostic uniquement, R5). Le bloc
    # est formé des lignes qui précèdent le premier ClaimNb_brut nul.
    n_tete = int((df["ClaimNb_brut"] == 0).to_numpy().argmax())
    df["bloc_tete"] = (np.arange(len(df)) < n_tete).astype(int)

    # D7 : groupe de profil, calculé sur les valeurs brutes des 9 variables,
    # avant toute transformation.
    df["groupe_id"] = df.groupby(VARIABLES_PROFIL, sort=True).ngroup()
    return df


def nettoyer(df):
    """A3 et A4 : nettoyage et variables écartées."""
    df = df.copy()
    # D1 : normalisation des libellés de VehGas ('Diesel' -> Diesel).
    df["VehGas"] = df["VehGas"].str.strip("'")

    # D5 : plafonnement de Exposure à 1 an et de ClaimNb à 4, après la
    # correction de la cible (A1).
    df["Exposure_brut"] = df["Exposure"]
    df["Exposure"] = df["Exposure"].clip(upper=1.0)
    df["ClaimNb"] = df["ClaimNb"].clip(upper=4)

    # D4 : VehAge de 100 ans ou plus = valeur inconnue.
    df["VehAge_brut"] = df["VehAge"]
    df["VehAge"] = df["VehAge"].where(df["VehAge"] < 100).astype("float64")

    # D2 : IDpol n'est pas une variable (gardé en diagnostic) ;
    # D18 : Area est écartée (découpage de Density).
    return df.drop(columns=["Area"])


def decouper(df):
    """A5 (D7) : découpage 80/20 par groupes, puis plis de validation.

    StratifiedGroupKFold en 5 parties, stratifié sur ClaimNb > 0, groupes =
    groupe_id : la partie 0 devient le test. Sur l'apprentissage, le même
    procédé attribue à chaque ligne un pli (0 à 4) pour la validation croisée.
    """
    sinistre = (df["ClaimNb"] > 0).astype(int)
    decoupage = StratifiedGroupKFold(n_splits=5, shuffle=True,
                                     random_state=SEED)
    index_app, index_test = next(
        decoupage.split(df, sinistre, groups=df["groupe_id"]))
    train = df.iloc[index_app].copy()
    test = df.iloc[index_test].copy()

    train["fold"] = -1
    sinistre_app = (train["ClaimNb"] > 0).astype(int)
    for pli, (_, index_pli) in enumerate(decoupage.split(
            train, sinistre_app, groups=train["groupe_id"])):
        train.iloc[index_pli, train.columns.get_loc("fold")] = pli
    test["fold"] = -1  # le test n'appartient à aucun pli
    return train, test


# --------------------------------------------------------------------------
# Étapes A6 et A7 : versions GLM et boosting
# --------------------------------------------------------------------------

def apprendre_regles(train):
    """Règles dépendant des données, apprises sur l'apprentissage seul (R3)."""
    regles = {"bornes": {}, "regroupements": {}, "references": {}}

    # A6 : bornes de classes (D13, D4, D11). VehAge inconnu est placé dans
    # la classe la plus ancienne (D4) : il est remplacé par +inf.
    for variable, bornes in BORNES_PROPOSEES.items():
        valeurs = train[variable].fillna(INF)
        regles["bornes"][variable] = apprendre_bornes(
            valeurs, train["ClaimNb"], bornes, MIN_SINISTRES)

    # A6 : regroupement des régions (D11, D19) et des marques (D11) rares.
    regles["regroupements"]["Region"] = apprendre_regroupement(
        train["Region"], SEUIL_RARE, nom_autres="Autres régions")
    regles["regroupements"]["VehBrand"] = apprendre_regroupement(
        train["VehBrand"], SEUIL_RARE, nom_autres="Autres marques")
    return regles


def construire_glm(df, regles):
    """A6 : version GLM (classes, logarithmes, regroupements)."""
    glm = df[DIAGNOSTIC + ["ClaimNb", "Exposure", "DrivAge", "BonusMalus",
                           "VehAge", "VehPower", "Density"]].copy()
    # D13, D4, D11 : classes apprises sur l'apprentissage.
    for variable, bornes in regles["bornes"].items():
        glm[f"{variable}_cl"] = appliquer_bornes(df[variable].fillna(INF),
                                                 bornes)
    # D16 : classes larges pour l'interaction âge × bonus-malus.
    for variable, bornes in BORNES_LARGES.items():
        glm[f"{variable}_large"] = appliquer_bornes(df[variable], bornes)
    # D12 : log(Density) en continu.
    glm["log_Density"] = np.log(df["Density"])
    # D11, D19 : régions et marques rares regroupées.
    glm["Region_grp"] = appliquer_regroupement(
        df["Region"], regles["regroupements"]["Region"]).astype("category")
    glm["VehBrand_grp"] = appliquer_regroupement(
        df["VehBrand"], regles["regroupements"]["VehBrand"]).astype("category")
    glm["VehGas"] = df["VehGas"].astype("category")
    # D10 : log(Exposure), prêt pour l'offset.
    glm["log_Exposure"] = np.log(df["Exposure"])
    return glm


def construire_boost(df, regles):
    """A7 : version boosting (R6 : même information, autre encodage).

    Variables continues après plafonnement, VehAge inconnu en NaN, variables
    catégorielles en type category avec les regroupements de A6.
    """
    boost = df[DIAGNOSTIC + ["ClaimNb", "Exposure", "DrivAge", "BonusMalus",
                             "VehAge", "VehPower", "Density"]].copy()
    boost["Region_grp"] = appliquer_regroupement(
        df["Region"], regles["regroupements"]["Region"]).astype("category")
    boost["VehBrand_grp"] = appliquer_regroupement(
        df["VehBrand"], regles["regroupements"]["VehBrand"]).astype("category")
    boost["VehGas"] = df["VehGas"].astype("category")
    return boost


def aligner_categories(train, test, colonnes):
    """Donne au test exactement les catégories de l'apprentissage."""
    for colonne in colonnes:
        categories = train[colonne].cat.categories
        ordonnee = train[colonne].cat.ordered
        test[colonne] = pd.Categorical(test[colonne], categories=categories,
                                       ordered=ordonnee)
    return test


def references(train, colonnes):
    """Modalité de référence : la plus exposée dans l'apprentissage (R3)."""
    return {c: str(train.groupby(c, observed=True)["Exposure"].sum().idxmax())
            for c in colonnes}


# --------------------------------------------------------------------------
# Encodage d'un contrat saisi (application, étape O4)
# --------------------------------------------------------------------------

def regles_enregistrees(variables, glm_reference):
    """Règles R3 relues dans freq_variables.json, au format de
    apprendre_regles (une borne nulle dans le JSON vaut +inf).

    Le JSON ne garde que les modalités regroupées ; les modalités
    conservées telles quelles sont lues dans les catégories de la table
    préparée (Region_grp, VehBrand_grp), ce qui redonne la correspondance
    complète de la préparation.
    """
    regles = variables["regles_apprises_R3"]
    regroupements = {}
    for variable, correspondance in regles["regroupements"].items():
        complete = dict(correspondance)
        groupes = set(correspondance.values())
        for modalite in glm_reference[f"{variable}_grp"].cat.categories:
            if modalite not in groupes:
                complete[modalite] = modalite
        regroupements[variable] = complete
    return {"bornes": {v: [INF if b is None else b for b in bornes]
                       for v, bornes in regles["bornes"].items()},
            "regroupements": regroupements}


def encoder_contrats(brut, variables, glm_reference, boost_reference):
    """Versions GLM et boosting de contrats décrits par leurs valeurs
    brutes, avec exactement les étapes et les règles de la préparation.

    Args:
        brut: tableau avec DrivAge, BonusMalus, VehPower, VehAge, VehGas,
            VehBrand, Region, Density (valeurs du fichier d'origine).
        variables: contenu de freq_variables.json (règles R3 enregistrées).
        glm_reference, boost_reference: tables préparées dont on reprend
            les catégories (par exemple le test), sans rien réapprendre.

    Returns:
        (version GLM, version boosting), pour une exposition d'un an.
    """
    df = brut.copy()
    df["VehGas"] = df["VehGas"].astype(str)
    df["Exposure"], df["ClaimNb"], df["Area"] = 1.0, 0, "inconnue"
    df = nettoyer(df)
    for colonne in DIAGNOSTIC:
        if colonne not in df:
            df[colonne] = 0
    regles = regles_enregistrees(variables, glm_reference)
    glm = construire_glm(df, regles)
    boost = construire_boost(df, regles)
    for version, reference in ((glm, glm_reference), (boost, boost_reference)):
        categorielles = [c for c in reference.columns
                         if c in version.columns and isinstance(
                             reference[c].dtype, pd.CategoricalDtype)]
        aligner_categories(reference, version, categorielles)
    return glm, boost


# --------------------------------------------------------------------------
# Programme principal
# --------------------------------------------------------------------------

def main():
    """Relance toute la préparation de freMTPL2freq, de zéro (R2)."""
    print("1/5 Chargement et correction de la cible (D3)")
    df = charger_et_corriger()
    df = nettoyer(df)

    print("2/5 Découpage par groupes (D7), environ 4 minutes")
    train, test = decouper(df)

    print("3/5 Règles apprises sur l'apprentissage (R3)")
    regles = apprendre_regles(train)

    print("4/5 Versions GLM et boosting")
    glm_train, glm_test = construire_glm(train, regles), \
        construire_glm(test, regles)
    boost_train, boost_test = construire_boost(train, regles), \
        construire_boost(test, regles)

    classes = [f"{v}_cl" for v in BORNES_PROPOSEES]
    larges = [f"{v}_large" for v in BORNES_LARGES]
    categorielles_glm = classes + larges + ["Region_grp", "VehBrand_grp",
                                            "VehGas"]
    categorielles_boost = ["Region_grp", "VehBrand_grp", "VehGas"]
    glm_test = aligner_categories(glm_train, glm_test, categorielles_glm)
    boost_test = aligner_categories(boost_train, boost_test,
                                    categorielles_boost)
    regles["references"] = references(
        glm_train, classes + ["Region_grp", "VehBrand_grp", "VehGas"])

    print("5/5 Écriture dans data/processed/")
    ecrire_parquet(glm_train, "freq_glm_train.parquet")
    ecrire_parquet(glm_test, "freq_glm_test.parquet")
    ecrire_parquet(boost_train, "freq_boost_train.parquet")
    ecrire_parquet(boost_test, "freq_boost_test.parquet")

    variables = {
        "cible": "ClaimNb",
        "exposition": "Exposure",
        "glm": {
            "variables": classes + ["log_Density", "Region_grp",
                                    "VehBrand_grp", "VehGas"],
            "interaction_D16": larges,
            "offset_D10": "log_Exposure",
            "references": regles["references"],
        },
        "boosting": {
            "variables": ["DrivAge", "BonusMalus", "VehAge", "VehPower",
                          "Density", "Region_grp", "VehBrand_grp", "VehGas"],
            "categorielles": categorielles_boost,
            "exposition": "Exposure",
        },
        "diagnostic_R5": DIAGNOSTIC,
        "robustesse_P3": {
            "filtre": "bloc_tete == 0",
            "commentaire": "mêmes données et même découpage, lignes du bloc "
                           "de tête retirées par filtre (pas de nouveau "
                           "découpage)",
        },
        "regles_apprises_R3": {
            "bornes": {v: [None if np.isinf(b) else b for b in bornes]
                       for v, bornes in regles["bornes"].items()},
            "libelles": {v: libelles_classes(b)
                         for v, b in regles["bornes"].items()},
            "regroupements": {
                v: {k: m for k, m in c.items() if k != m}
                for v, c in regles["regroupements"].items()},
            "min_sinistres_par_classe": MIN_SINISTRES,
            "seuil_modalite_rare": SEUIL_RARE,
        },
        "decoupage_D7": {
            "methode": "StratifiedGroupKFold(n_splits=5, shuffle=True, "
                       f"random_state={SEED}), partie 0 = test",
            "stratification": "ClaimNb > 0",
            "groupes": "groupe_id",
            "lignes_apprentissage": len(glm_train),
            "lignes_test": len(glm_test),
        },
    }
    ecrire_json(variables, "freq_variables.json")

    for nom, partie in (("apprentissage", glm_train), ("test", glm_test)):
        frequence = partie["ClaimNb"].sum() / partie["Exposure"].sum()
        print(f"  {nom:13} : {len(partie):>7,} lignes, fréquence "
              f"{frequence:.2%}")
    print("Terminé.")


if __name__ == "__main__":
    main()
