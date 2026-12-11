"""Évaluation des modèles de fraude sur le test (sections 3 à 5 du
notebook 06).

Le test principal n'est chargé que par `charger_test`, appelée une seule
fois, après que tous les choix ont été figés. Aucune fonction de ce module
n'apprend quoi que ce soit sur le test : elles mesurent seulement.
"""

import math

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_auc_score

from src import modeles_fraude as mfr
from src.config import PROCESSED_DIR, SEED

N_TIRAGES = 1000  # bootstrap apparié stratifié
PARTS_ALERTE = (0.05, 0.10, 0.20)
RAPPORTS_COUT = (5, 10, 20, 50)  # N = coût d'une fraude manquée / enquête


def _verifier(test, app):
    """Mêmes modalités qu'à l'apprentissage, aucune ligne commune."""
    for colonne in test.columns:
        if isinstance(test[colonne].dtype, pd.CategoricalDtype):
            assert list(test[colonne].cat.categories) == list(
                app[colonne].cat.categories), colonne
    assert not set(test["id_ligne"]) & set(app["id_ligne"])


def charger_test(apprentissage):
    """Test du découpage principal (ouverture unique)."""
    test = pd.read_parquet(PROCESSED_DIR / "fraude_test.parquet")
    _verifier(test, apprentissage)
    return test


def charger_temporel():
    """Découpage temporel (D11) : apprentissage 1994-1995, test 1996."""
    app = pd.read_parquet(PROCESSED_DIR / "fraude_temporel_train.parquet")
    test = pd.read_parquet(PROCESSED_DIR / "fraude_temporel_test.parquet")
    _verifier(test, app)
    assert app["Year"].max() <= 1995 and test["Year"].min() == 1996
    return app, test


# --------------------------------------------------------------------------
# Mesures
# --------------------------------------------------------------------------
def mesures(y, score, probabilite=None, seed=SEED):
    """AP, ROC-AUC, rappel, précision et lift à 5 %, rappel à 10 % et
    20 %, score de Brier des probabilités (si fournies)."""
    y = np.asarray(y)
    resultat = {"AP": mfr.average_precision(y, score),
                "ROC-AUC": float(roc_auc_score(y, score))}
    alerte = mfr.mesures_alerte(y, score, 0.05, seed)
    resultat.update({"rappel à 5 %": alerte["rappel"],
                     "précision à 5 %": alerte["précision"],
                     "lift à 5 %": alerte["lift"]})
    for part in PARTS_ALERTE[1:]:
        resultat[f"rappel à {round(part * 100)} %"] = mfr.mesures_alerte(
            y, score, part, seed)["rappel"]
    resultat["Brier"] = (mfr.brier(y, probabilite)
                         if probabilite is not None else np.nan)
    return resultat


def mesures_hasard(y):
    """Référence analytique R0 : un score tiré au hasard."""
    taux = float(np.mean(y))
    return {"AP": taux, "ROC-AUC": 0.5, "rappel à 5 %": 0.05,
            "précision à 5 %": taux, "lift à 5 %": 1.0,
            "rappel à 10 %": 0.10, "rappel à 20 %": 0.20,
            "Brier": taux * (1 - taux)}


def courbe_capture(y, score, seed=SEED):
    """Part des fraudes trouvées selon la part des dossiers inspectés."""
    y = np.asarray(y)
    ordre = mfr.ordre_aleatoire(score, seed)
    trouvees = np.concatenate([[0], np.cumsum(y[ordre])]) / y.sum()
    inspectes = np.arange(len(y) + 1) / len(y)
    return inspectes, trouvees


def courbe_pr(y, score):
    """Courbe précision-rappel."""
    precision, rappel, _ = precision_recall_curve(y, score)
    return rappel, precision


# --------------------------------------------------------------------------
# Bootstrap apparié stratifié
# --------------------------------------------------------------------------
def bootstrap_apparie(y, scores, n_tirages=N_TIRAGES, seed=SEED):
    """AP et rappel à 5 % de plusieurs modèles sur les mêmes tirages.

    Chaque tirage rééchantillonne avec remise les fraudes et les
    non-fraudes séparément (stratification), ce qui garde le nombre de
    fraudes du test. Tous les modèles sont évalués sur le même tirage.

    Returns:
        Un tableau d'une ligne par tirage : « AP <modèle> » et
        « rappel <modèle> ».
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    positifs, negatifs = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    lignes = []
    for t in range(n_tirages):
        indices = np.concatenate([rng.choice(positifs, len(positifs)),
                                  rng.choice(negatifs, len(negatifs))])
        yt = y[indices]
        ligne = {}
        for nom, score in scores.items():
            st = np.asarray(score)[indices]
            ligne[f"AP {nom}"] = mfr.average_precision(yt, st)
            ligne[f"rappel {nom}"] = mfr.mesures_alerte(
                yt, st, 0.05, seed + t)["rappel"]
        lignes.append(ligne)
    return pd.DataFrame(lignes)


def intervalle(valeurs, niveau=0.95):
    """Intervalle percentile du bootstrap."""
    alpha = (1 - niveau) / 2
    return (float(np.quantile(valeurs, alpha)),
            float(np.quantile(valeurs, 1 - alpha)))


# --------------------------------------------------------------------------
# Seuil optimisé par coût (P2)
# --------------------------------------------------------------------------
def seuil_par_cout(y, probabilite, rapports=RAPPORTS_COUT):
    """Règle « enquêter si p > 1/N » pour chaque rapport N.

    Coût total relatif, en nombre d'enquêtes : enquêtes + N × fraudes
    manquées. HYPOTHÈSE : une enquête détecte toujours une fraude présente.
    Les stratégies « aucune enquête » (coût N × fraudes) et « tout
    inspecter » (coût = nombre de dossiers) servent de références.
    """
    y = np.asarray(y)
    p = np.asarray(probabilite)
    n, fraudes = len(y), int(y.sum())
    lignes = []
    for N in rapports:
        seuil = 1 / N
        enquete = p > seuil
        trouvees = int(y[enquete].sum())
        cout = int(enquete.sum()) + N * (fraudes - trouvees)
        cout_aucune, cout_tout = N * fraudes, n
        lignes.append({
            "N": N, "seuil 1/N": seuil,
            "part des dossiers inspectés": enquete.mean(),
            "enquêtes": int(enquete.sum()),
            "rappel": trouvees / fraudes,
            "précision": (trouvees / enquete.sum() if enquete.any()
                          else np.nan),
            "coût total relatif": cout,
            "coût « aucune enquête »": cout_aucune,
            "coût « tout inspecter »": cout_tout,
            "coût / meilleure stratégie simple":
                cout / min(cout_aucune, cout_tout)})
    return pd.DataFrame(lignes)


def n_alertes(n, part):
    """Nombre de dossiers inspectés pour une part donnée."""
    return math.ceil(part * n)
