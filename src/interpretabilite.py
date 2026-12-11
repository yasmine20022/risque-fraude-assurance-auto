"""Interprétabilité des modèles retenus et de leurs challengers (étape O3).

Tarification : M2 (GLM de Poisson, retenu, D25) et M3 (LightGBM,
challenger). Fraude : L1 (régression logistique, retenue, D38) et B1
(LightGBM, challenger). Aucun modèle n'est modifié ici : ces fonctions
lisent les modèles figés de models/ et les décomposent.

Valeurs SHAP : contributions natives de LightGBM
(`predict(pred_contrib=True)`), exactes pour les arbres, sur l'échelle
brute du modèle (log de la fréquence pour M3, log de la cote pour B1).
Valeurs d'interaction SHAP : bibliothèque `shap` (TreeExplainer), sur un
échantillon. Les variables catégorielles natives de LightGBM demandent un
contournement (voir `explicateur_interactions`).
"""

import copy

import numpy as np
import pandas as pd

from src.config import SEED


# --------------------------------------------------------------------------
# Valeurs SHAP de LightGBM
# --------------------------------------------------------------------------
def shap_lightgbm(modele, df):
    """Valeurs SHAP natives d'un modèle `Boosting` (fréquence) ou
    `ModeleBoosting` (fraude) LightGBM.

    Returns:
        Un tableau aligné sur df : une colonne par variable, plus
        « base » (valeur moyenne du modèle). La somme d'une ligne est la
        prédiction brute (log de la fréquence ou log de la cote).
    """
    x = modele._x(df)
    contributions = modele.modele.predict(x, pred_contrib=True)
    return pd.DataFrame(contributions, index=df.index,
                        columns=list(x.columns) + ["base"])


def codes_categoriels(x, booster, decalage=0):
    """Remplace les colonnes catégorielles par leurs codes entiers, dans
    l'ordre des modalités vu par LightGBM à l'apprentissage (plus
    `decalage`, voir `explicateur_interactions`)."""
    x = x.copy()
    categories = booster.pandas_categorical or []
    colonnes = [c for c in x.columns
                if isinstance(x[c].dtype, pd.CategoricalDtype)]
    for colonne, modalites in zip(colonnes, categories):
        assert list(x[colonne].cat.categories) == list(modalites), colonne
        x[colonne] = (x[colonne].cat.codes.replace(-1, np.nan).astype(float)
                      + decalage)
    return x


def _decaler_categories(noeud):
    """Ajoute 1 aux codes de modalité des nœuds catégoriels d'un arbre."""
    if "split_index" in noeud:
        if isinstance(noeud["threshold"], str):
            noeud["threshold"] = "||".join(
                str(int(c) + 1) for c in noeud["threshold"].split("||"))
        _decaler_categories(noeud["left_child"])
        _decaler_categories(noeud["right_child"])


def explicateur_interactions(booster):
    """TreeExplainer de `shap` pour un LightGBM à variables catégorielles.

    `shap` (0.54) code l'ensemble des modalités d'un nœud catégoriel par la
    somme des 2^(code - 1) : la modalité de code 0 vaut 0,5 et disparaît à
    la conversion en entier. Contournement : les codes sont décalés de +1
    dans les nœuds de l'arbre (ici) et dans les données
    (`codes_categoriels(..., decalage=1)`). La cohérence avec les
    contributions natives de LightGBM est vérifiée par les appelants.
    """
    import shap

    vidage = copy.deepcopy(booster.dump_model())
    for arbre in vidage["tree_info"]:
        _decaler_categories(arbre["tree_structure"])
    booster.dump_model = lambda *args, **kwargs: vidage
    try:
        return shap.TreeExplainer(booster)
    finally:
        del booster.dump_model  # rétablit la méthode d'origine


def interactions_lightgbm(modele, df, n=None, seed=SEED):
    """Valeurs d'interaction SHAP sur un échantillon de n lignes.

    Returns:
        (tableau (n, p, p) des interactions, index des lignes, noms des
        variables). La diagonale est l'effet propre de chaque variable ;
        la somme sur la dernière dimension redonne les valeurs SHAP.
    """
    echantillon = df if n is None or n >= len(df) else df.sample(
        n, random_state=seed)
    x = modele._x(echantillon)
    booster = modele.modele.booster_
    valeurs = np.asarray(explicateur_interactions(booster)
                         .shap_interaction_values(
                             codes_categoriels(x, booster, decalage=1)))
    natives = modele.modele.predict(x, pred_contrib=True)[:, :-1]
    assert np.allclose(valeurs.sum(axis=2), natives, atol=1e-6), (
        "interactions SHAP incohérentes avec les contributions natives")
    return valeurs, echantillon.index, list(x.columns)


def classer_interactions(valeurs, noms, n=10):
    """Interactions les plus fortes : moyenne de |φ_ij| + |φ_ji| sur les
    lignes, pour chaque paire de variables distinctes."""
    moyenne = np.abs(valeurs).mean(axis=0)
    lignes = []
    for i in range(len(noms)):
        for j in range(i + 1, len(noms)):
            lignes.append({"variable 1": noms[i], "variable 2": noms[j],
                           "interaction moyenne |SHAP|":
                               moyenne[i, j] + moyenne[j, i]})
    effets = pd.Series(np.diag(moyenne), index=noms)
    table = pd.DataFrame(lignes).sort_values("interaction moyenne |SHAP|",
                                             ascending=False)
    return table.head(n).reset_index(drop=True), effets


def importance(shap_valeurs):
    """Importance globale : moyenne de |SHAP| par variable."""
    return shap_valeurs.drop(columns="base").abs().mean().sort_values(
        ascending=False)


# --------------------------------------------------------------------------
# Effets du GLM M2
# --------------------------------------------------------------------------
def effet_glm(modele, df, variable):
    """Log-relativité de M2 pour une variable, contrat par contrat.

    Pour une variable qualitative, coefficient de la modalité (0 pour la
    référence) ; pour log_Density, β × log_Density ; pour BM_hors_grille,
    β × indicateur. Les termes d'interaction ne sont pas inclus.
    """
    params = modele.resultat.params
    if variable in ("log_Density", "BM_hors_grille"):
        return params[variable] * df[variable].to_numpy(float)
    modalites = df[variable].astype(str)
    return modalites.map(lambda m: params.get(f"{variable}[{m}]", 0.0)) \
        .to_numpy(float)


def effet_interaction_glm(modele, df):
    """Log-relativité de l'interaction âge × bonus-malus de M2."""
    params = modele.resultat.params
    colonnes = [c for c in params.index if "×" in c]
    matrice = modele._matrice(df)
    return matrice[colonnes].to_numpy() @ params[colonnes].to_numpy()


def decomposition_glm(modele, ligne):
    """Décomposition d'une prédiction de M2 : fréquence de base ×
    relativités. `ligne` est un tableau d'une ligne (version GLM).

    Returns:
        Un tableau : terme, coefficient (échelle log), relativité.
    """
    params = modele.resultat.params
    matrice = modele._matrice(ligne).iloc[0]
    termes = [{"terme": "fréquence de base (exp(constante))",
               "log": params["constante"]}]
    groupes = {}
    for colonne, valeur in matrice.items():
        if colonne == "constante" or valeur == 0:
            continue
        nom = ("interaction âge × bonus-malus" if "×" in colonne
               else colonne.split("[")[0])
        groupes[nom] = groupes.get(nom, 0.0) + params[colonne] * valeur
    for variable in modele.variables:
        if variable not in groupes:
            groupes[variable] = 0.0  # modalité de référence
    for nom, valeur in groupes.items():
        termes.append({"terme": nom, "log": valeur})
    table = pd.DataFrame(termes)
    table["relativité"] = np.exp(table["log"])
    return table


# --------------------------------------------------------------------------
# Dépendance partielle
# --------------------------------------------------------------------------
def dependance_partielle(modele, df, variable, valeurs, n=5000, seed=SEED):
    """Dépendance partielle d'un modèle `Boosting` sur l'échelle brute
    (log de la fréquence) : pour chaque valeur, moyenne de la prédiction
    brute quand la variable est fixée à cette valeur sur un échantillon."""
    echantillon = df.sample(min(n, len(df)), random_state=seed)
    resultats = []
    for valeur in valeurs:
        modifie = echantillon.copy()
        if isinstance(modifie[variable].dtype, pd.CategoricalDtype):
            modifie[variable] = pd.Categorical(
                [valeur] * len(modifie),
                categories=modifie[variable].cat.categories)
        else:
            modifie[variable] = valeur
        brut = modele.modele.predict(modele._x(modifie), raw_score=True)
        resultats.append(float(np.mean(brut)))
    return pd.Series(resultats, index=valeurs)


# --------------------------------------------------------------------------
# Régression logistique : contributions
# --------------------------------------------------------------------------
def contributions_logistique(modele, df, agreger=True):
    """Contributions β_j × x_j de L1 au log de la cote, par déclaration.

    Args:
        agreger: True pour additionner les colonnes d'une même variable
            (modalités one-hot, interaction comptée à part).

    Returns:
        Un tableau aligné sur df, plus la colonne « constante ».
    """
    x = modele.encodage.transform(df)
    contributions = x * modele.coefficients.reindex(x.columns).to_numpy()
    if agreger:
        noms = {c: ("BasePolicy × Fault" if "×" in c
                    else c.split("[")[0].replace(" (standardisée)", ""))
                for c in contributions.columns}
        contributions = contributions.T.groupby(noms).sum().T
    contributions["constante"] = float(modele.modele.intercept_[0])
    return contributions


# --------------------------------------------------------------------------
# Graphiques
# --------------------------------------------------------------------------
def tracer_essaim(ax, shap_valeurs, x, n_max=10, n_points=4000,
                  seed=SEED, couleurs=("#2a78d6", "#eb6834")):
    """Graphique en essaim (beeswarm) des valeurs SHAP.

    Une ligne par variable (les plus importantes en haut) ; chaque point
    est une déclaration ou un contrat, placé selon sa valeur SHAP et
    coloré selon la valeur de la variable (rang dans l'échantillon : bleu
    = faible, orange = élevée ; pour une variable nominale, ordre des
    codes de modalité).
    """
    from matplotlib.colors import LinearSegmentedColormap

    rng = np.random.default_rng(seed)
    carte = LinearSegmentedColormap.from_list("essaim", list(couleurs))
    ordre = importance(shap_valeurs).index[:n_max][::-1]
    lignes = rng.choice(len(shap_valeurs), min(n_points, len(shap_valeurs)),
                        replace=False)
    for position, variable in enumerate(ordre):
        valeurs = shap_valeurs[variable].to_numpy()[lignes]
        brut = x[variable].iloc[lignes]
        if isinstance(brut.dtype, pd.CategoricalDtype):
            brut = brut.cat.codes.replace(-1, np.nan)
        rang = pd.Series(np.asarray(brut, dtype=float)).rank(pct=True)
        ax.scatter(valeurs, position + rng.uniform(-0.3, 0.3, len(valeurs)),
                   c=rang.fillna(0.5), cmap=carte, s=4, alpha=0.6,
                   linewidths=0)
    ax.axvline(0, color="#c3c2b7", linewidth=1)
    ax.set_yticks(range(len(ordre)))
    ax.set_yticklabels(ordre)
    return ax


def tracer_cascade(ax, contributions, base, titre, n_max=8, echelle="log"):
    """Cascade (waterfall) : de la valeur de base à la prédiction, terme
    par terme (les n_max plus grands en valeur absolue, le reste groupé).
    """
    contributions = pd.Series(contributions).astype(float)
    principales = contributions.reindex(
        contributions.abs().sort_values(ascending=False).index[:n_max])
    reste = contributions.sum() - principales.sum()
    if abs(reste) > 1e-12:
        principales[f"autres ({len(contributions) - n_max})"] = reste
    position = base
    for k, (nom, valeur) in enumerate(principales.items()):
        couleur = "#eb6834" if valeur > 0 else "#2a78d6"
        ax.barh(k, valeur, left=position, color=couleur, height=0.6)
        ax.text(position + valeur, k, f" {valeur:+.2f}", va="center",
                ha="left" if valeur > 0 else "right", fontsize=7)
        position += valeur
    ax.axvline(base, color="#c3c2b7", linewidth=1, linestyle=":")
    ax.axvline(position, color="#0b0b0b", linewidth=1)
    ax.set_yticks(range(len(principales)))
    ax.set_yticklabels(principales.index, fontsize=7)
    ax.invert_yaxis()
    ax.set_title(titre, fontsize=9)
    ax.set_xlabel(f"Échelle {echelle} (base {base:.2f} → prédiction "
                  f"{position:.2f})", fontsize=8)
    return position


# --------------------------------------------------------------------------
# Commande : interactions SHAP de M3 sur l'échantillon du notebook 07
# --------------------------------------------------------------------------
TAILLE_ECHANTILLON = 5000
FICHIER_INTERACTIONS_M3 = "shap_interactions_m3_echantillon.npz"


def main_interactions(taille_paquet=250):
    """Calcule et met en cache les valeurs d'interaction SHAP de M3 sur
    l'échantillon de 5 000 contrats du test utilisé par le notebook 07
    (même tirage : np.random.default_rng(SEED).choice). Le calcul (environ
    25 minutes) est fait une fois ; le notebook relit le fichier."""
    import time

    import joblib

    from src import evaluation_frequence as ev
    from src import modeles_frequence as mf
    from src.config import PROCESSED_DIR

    glm, boost, _ = mf.charger_apprentissage()
    glm, boost = mf.ajouter_bm_hors_grille(glm), mf.ajouter_bm_hors_grille(
        boost)
    _, boost_test = ev.charger_test(glm, boost)
    del glm, boost
    m3 = joblib.load(mf.MODELS_DIR / "freq_M3.joblib")
    positions = np.random.default_rng(SEED).choice(
        len(boost_test), TAILLE_ECHANTILLON, replace=False)
    echantillon = boost_test.iloc[positions]
    x = m3._x(echantillon)
    booster = m3.modele.booster_
    explicateur = explicateur_interactions(booster)
    x_codes = codes_categoriels(x, booster, decalage=1)
    morceaux, debut = [], time.perf_counter()
    for k in range(0, len(x_codes), taille_paquet):
        morceaux.append(np.asarray(explicateur.shap_interaction_values(
            x_codes.iloc[k:k + taille_paquet])))
        print(f"{k + taille_paquet} / {len(x_codes)} contrats, "
              f"{time.perf_counter() - debut:.0f} s", flush=True)
    valeurs = np.concatenate(morceaux)
    natives = m3.modele.predict(x, pred_contrib=True)[:, :-1]
    ecart = np.abs(valeurs.sum(axis=2) - natives).max()
    print(f"Écart maximal avec les contributions natives : {ecart:.2e}")
    assert ecart < 1e-6
    np.savez_compressed(PROCESSED_DIR / FICHIER_INTERACTIONS_M3,
                        valeurs=valeurs,
                        noms=np.array(list(x.columns)),
                        index=np.asarray(echantillon.index))
    print("Enregistré :", FICHIER_INTERACTIONS_M3)


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["interactions"]:
        main_interactions()
    else:
        print(__doc__)
