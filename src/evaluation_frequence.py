"""Évaluation des modèles de fréquence sur le test (sections 3 à 5 du
notebook 05).

Le test n'est chargé que par `charger_test`, appelée une seule fois, après
que tous les choix ont été figés sur l'apprentissage. Aucune fonction de ce
module n'apprend quoi que ce soit sur le test : elles mesurent seulement.
"""

import numpy as np
import pandas as pd
from scipy.stats import chi2

from src import eda_utils as eu
from src import modeles_frequence as mf
from src.config import PROCESSED_DIR, SEED

N_TIRAGES = 500  # bootstrap apparié, rééchantillonnage par groupe_id

# Segments de contrôle D21, version recalculée sur la donnée corrigée
# (reports/analyse_complementaire.md, A2.3). Classes larges de l'étude
# exploratoire (eu.CLASSES_LARGES).
SEGMENTS_CONTROLE = {
    "Plus risqués": [
        {"BonusMalus": "101+", "Density": "1 001-5 000"},
        {"DrivAge": "18-25", "Region": "R82"},
        {"BonusMalus": "76-100", "DrivAge": "51-70", "VehAge": "6-10"},
        {"BonusMalus": "51-75", "DrivAge": "71+", "VehPower": "6-7"},
        {"Density": "201-1 000", "Region": "R91", "VehBrand": "B1"},
    ],
    "Moins risqués": [
        {"BonusMalus": "50", "VehAge": "16+", "VehBrand": "B3"},
        {"BonusMalus": "51-75", "Density": "1-50", "DrivAge": "26-30"},
        {"Region": "R73", "VehBrand": "B12", "VehGas": "Regular"},
        {"DrivAge": "51-70", "Region": "R41", "VehPower": "6-7"},
        {"DrivAge": "71+", "Density": "51-200", "VehPower": "4-5"},
    ],
}


def charger_test(glm_apprentissage, boost_apprentissage):
    """Versions GLM et boosting du test (ouverture unique du test).

    Vérifie que les modalités des variables qualitatives sont celles de
    l'apprentissage (sinon les colonnes du GLM ne correspondraient pas) et
    ajoute BM_hors_grille, qui ne dépend que de BonusMalus.
    """
    glm = pd.read_parquet(PROCESSED_DIR / "freq_glm_test.parquet")
    boost = pd.read_parquet(PROCESSED_DIR / "freq_boost_test.parquet")
    assert glm["IDpol"].equals(boost["IDpol"])
    for test, app in ((glm, glm_apprentissage), (boost, boost_apprentissage)):
        for colonne in test.columns:
            if isinstance(test[colonne].dtype, pd.CategoricalDtype):
                assert list(test[colonne].cat.categories) == list(
                    app[colonne].cat.categories), colonne
    assert not set(glm["groupe_id"]) & set(glm_apprentissage["groupe_id"]), \
        "un groupe de profil est partagé entre apprentissage et test"
    return mf.ajouter_bm_hors_grille(glm), mf.ajouter_bm_hors_grille(boost)


# --------------------------------------------------------------------------
# Mesures
# --------------------------------------------------------------------------
def termes_deviance(df, frequence_predite):
    """Contribution de chaque contrat à la déviance pondérée :
    Exposure × déviance unitaire de Poisson de la fréquence."""
    y = mf.frequence_observee(df).to_numpy()
    mu = np.asarray(frequence_predite, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_terme = np.where(y > 0, y * np.log(y / mu), 0.0)
    return df["Exposure"].to_numpy() * 2 * (log_terme - (y - mu))


def _preparer_gini(frequence_predite):
    """Ordre décroissant des prédictions et numéro de chaque ex aequo."""
    prediction = np.asarray(frequence_predite, dtype=float)
    valeurs, inverse = np.unique(-prediction, return_inverse=True)
    return inverse, len(valeurs)


def gini(frequence_predite, exposition, sinistres, poids=None,
         preparation=None):
    """Indice de Gini de la courbe de Lorenz (concentration des sinistres).

    Les contrats sont classés du plus risqué au moins risqué selon la
    prédiction ; on cumule la part de l'exposition (x) et la part des
    sinistres (y). Gini = 2 × aire sous la courbe − 1 : 0 pour un modèle qui
    ne classe pas (M0), plus grand pour un meilleur classement. Les
    prédictions ex aequo sont regroupées, pour que le résultat ne dépende pas
    de l'ordre des lignes.
    """
    inverse, n = preparation or _preparer_gini(frequence_predite)
    w = np.ones(len(inverse)) if poids is None else poids
    expo = np.bincount(inverse, weights=w * np.asarray(exposition),
                       minlength=n)
    sin = np.bincount(inverse, weights=w * np.asarray(sinistres), minlength=n)
    x = np.concatenate([[0.0], np.cumsum(expo) / expo.sum()])
    y = np.concatenate([[0.0], np.cumsum(sin) / sin.sum()])
    return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1])) - 1)


def courbe_lorenz(frequence_predite, exposition, sinistres):
    """Points (x, y) de la courbe de Lorenz, ex aequo regroupés."""
    inverse, n = _preparer_gini(frequence_predite)
    expo = np.bincount(inverse, weights=np.asarray(exposition), minlength=n)
    sin = np.bincount(inverse, weights=np.asarray(sinistres), minlength=n)
    return (np.concatenate([[0.0], np.cumsum(expo) / expo.sum()]),
            np.concatenate([[0.0], np.cumsum(sin) / sin.sum()]))


def mesures(df, frequence_predite, frequence_nulle):
    """Déviance, déviance expliquée par rapport à M0, Gini et équilibre."""
    dev = mf.deviance(df, frequence_predite)
    dev_nulle = mf.deviance(df, np.full(len(df), frequence_nulle))
    attendus = np.asarray(frequence_predite) * df["Exposure"].to_numpy()
    return {"déviance": dev,
            "déviance expliquée": 1 - dev / dev_nulle,
            "Gini": gini(frequence_predite, df["Exposure"], df["ClaimNb"]),
            "équilibre (prédits / observés)":
                attendus.sum() / df["ClaimNb"].sum()}


def calibration_deciles(df, frequence_predite, n=10):
    """Fréquences observée et prédite par décile de prédiction.

    Les déciles sont des tranches de même exposition, du moins au plus
    risqué selon le modèle.
    """
    prediction = np.asarray(frequence_predite, dtype=float)
    ordre = np.argsort(prediction, kind="stable")
    expo_cumulee = np.cumsum(df["Exposure"].to_numpy()[ordre])
    rang = np.minimum((expo_cumulee / expo_cumulee[-1] * n).astype(int),
                      n - 1)
    decile = np.empty(len(df), dtype=int)
    decile[ordre] = rang + 1
    table = pd.DataFrame({
        "decile": decile, "exposition": df["Exposure"].to_numpy(),
        "sinistres": df["ClaimNb"].to_numpy(),
        "attendus": prediction * df["Exposure"].to_numpy()}).groupby(
        "decile").sum()
    table["frequence observée"] = table["sinistres"] / table["exposition"]
    table["frequence prédite"] = table["attendus"] / table["exposition"]
    table["écart relatif"] = (table["frequence prédite"]
                              / table["frequence observée"] - 1)
    return table


# --------------------------------------------------------------------------
# Bootstrap apparié
# --------------------------------------------------------------------------
def bootstrap_apparie(df, predictions, n_tirages=N_TIRAGES, seed=SEED):
    """Déviance et Gini de plusieurs modèles sur les mêmes tirages.

    Chaque tirage rééchantillonne les groupes de profil (groupe_id) avec
    remise : les contrats d'un même groupe restent ensemble. Tous les modèles
    sont évalués sur le même tirage, ce qui rend leurs écarts appariés.

    Args:
        df: jeu évalué (ClaimNb, Exposure, groupe_id).
        predictions: dictionnaire {nom du modèle: fréquence prédite}.

    Returns:
        Un tableau d'une ligne par tirage, avec les colonnes
        « déviance <modèle> » et « Gini <modèle> ».
    """
    rng = np.random.default_rng(seed)
    codes, groupes = pd.factorize(df["groupe_id"])
    n_groupes = len(groupes)
    exposition = df["Exposure"].to_numpy()
    sinistres = df["ClaimNb"].to_numpy()
    termes = {nom: termes_deviance(df, p) for nom, p in predictions.items()}
    preparations = {nom: _preparer_gini(p) for nom, p in predictions.items()}
    lignes = []
    for _ in range(n_tirages):
        tirage = rng.integers(0, n_groupes, n_groupes)
        poids = np.bincount(tirage, minlength=n_groupes)[codes].astype(float)
        expo_tiree = poids @ exposition
        ligne = {}
        for nom in predictions:
            ligne[f"déviance {nom}"] = (poids @ termes[nom]) / expo_tiree
            ligne[f"Gini {nom}"] = gini(None, exposition, sinistres, poids,
                                        preparation=preparations[nom])
        lignes.append(ligne)
    return pd.DataFrame(lignes)


def intervalle(valeurs, niveau=0.95):
    """Intervalle percentile du bootstrap."""
    alpha = (1 - niveau) / 2
    return (float(np.quantile(valeurs, alpha)),
            float(np.quantile(valeurs, 1 - alpha)))


# --------------------------------------------------------------------------
# Contrôles
# --------------------------------------------------------------------------
def classes_segments(boost):
    """Variables en classes larges de l'étude exploratoire, pour les
    segments de contrôle. VehAge_brut redonne le classement de l'étude (les
    âges de 100 ans ou plus y étaient dans la classe la plus ancienne)."""
    sources = {"DrivAge": boost["DrivAge"], "BonusMalus": boost["BonusMalus"],
               "VehAge": boost["VehAge_brut"], "VehPower": boost["VehPower"],
               "Density": boost["Density"]}
    classes = pd.DataFrame(index=boost.index)
    for variable, (bornes, etiquettes) in eu.CLASSES_LARGES.items():
        classes[variable] = eu.decouper(sources[variable], bornes,
                                        etiquettes).astype(str)
    # Region et VehBrand : les modalités des segments ne sont pas regroupées
    # par la préparation (R73, R82, R91, R41, R24 ; B1, B3, B12).
    classes["Region"] = boost["Region_grp"].astype(str)
    classes["VehBrand"] = boost["VehBrand_grp"].astype(str)
    classes["VehGas"] = boost["VehGas"].astype(str)
    return classes


def ic_garwood(sinistres, exposition, niveau=0.95):
    """Intervalle exact (Garwood) d'une fréquence de Poisson."""
    alpha = 1 - niveau
    bas = chi2.ppf(alpha / 2, 2 * sinistres) / 2 if sinistres > 0 else 0.0
    haut = chi2.ppf(1 - alpha / 2, 2 * (sinistres + 1)) / 2
    return bas / exposition, haut / exposition


def controle_segments(boost, predictions):
    """Fréquence observée et prédite de chaque segment de contrôle (D21)."""
    classes = classes_segments(boost)
    lignes = []
    for groupe, segments in SEGMENTS_CONTROLE.items():
        for conditions in segments:
            masque = np.ones(len(boost), dtype=bool)
            for variable, modalite in conditions.items():
                masque &= (classes[variable] == modalite).to_numpy()
            expo = boost.loc[masque, "Exposure"].sum()
            sin = boost.loc[masque, "ClaimNb"].sum()
            bas, haut = ic_garwood(sin, expo)
            ligne = {"groupe": groupe,
                     "segment": " et ".join(f"{v} = {m}" for v, m in
                                            sorted(conditions.items())),
                     "contrats": int(masque.sum()), "exposition": expo,
                     "sinistres": int(sin), "observée": sin / expo,
                     "IC bas": bas, "IC haut": haut}
            for nom, prediction in predictions.items():
                attendus = (np.asarray(prediction)[masque]
                            * boost.loc[masque, "Exposure"].to_numpy())
                ligne[nom] = attendus.sum() / expo
            lignes.append(ligne)
    return pd.DataFrame(lignes)


def relativites_glm(modele, phi):
    """Relativités exp(β) d'un GLMPoisson, IC 95 % quasi-Poisson."""
    params = modele.resultat.params
    es = modele.resultat.bse * np.sqrt(max(phi, 1.0))
    return pd.DataFrame({
        "coefficient": params, "e.s. quasi-Poisson": es,
        "relativité": np.exp(params),
        "IC bas": np.exp(params - 1.96 * es),
        "IC haut": np.exp(params + 1.96 * es)})


def relativites_observees(glm, variable, reference):
    """Relativité marginale observée sur l'apprentissage : fréquence de la
    modalité / fréquence de la référence (sans ajustement sur les autres
    variables), pour comparer le sens des effets avec l'étude."""
    table = glm.groupby(variable, observed=True).agg(
        exposition=("Exposure", "sum"), sinistres=("ClaimNb", "sum"))
    frequence = table["sinistres"] / table["exposition"]
    return frequence / frequence.loc[reference]
