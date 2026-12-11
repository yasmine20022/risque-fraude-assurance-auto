"""Base commune des explications des quatre modèles (application, O4).

Les quatre explications partent du même point : la moyenne, sur
l'apprentissage, du prédicteur sur l'échelle du lien (log de la fréquence
en tarification, log de la cote en fraude). Elles se lisent de la même
façon : base + somme des contributions = prédicteur du contrat ou de la
déclaration.

- M2 (GLM de Poisson) et L1 (logistique) : valeurs SHAP exactes d'un
  modèle linéaire, φ_j = β_j·(x_j − moyenne d'apprentissage de x_j), pour
  chaque colonne de la matrice de régression (ce que calcule
  shap.LinearExplainer, perturbation « interventional »). Les indicatrices
  d'une même variable sont additionnées : une ligne par variable d'origine.
  Un terme d'interaction z = a·b (a ne dépend que d'une variable, b que
  d'une autre) est réparti entre ses deux variables par sa valeur de
  Shapley exacte à deux joueurs, avec l'apprentissage comme fond :
      φ_a = β/2·[(a·E[b] − E[ab]) + (a·b − E[a]·b)],
      φ_b = β/2·[(E[a]·b − E[ab]) + (a·b − a·E[b])],
  si bien que φ_a + φ_b = β·(a·b − E[ab]), la valeur de LinearExplainer.
- M3 et B1 (LightGBM) : valeurs SHAP natives (TreeSHAP,
  pred_contrib) ; leur base est la moyenne du score brut des arbres
  pondérée par les effectifs d'apprentissage des feuilles.

Aucun modèle n'est modifié : ces fonctions lisent les modèles figés et les
données préparées.
"""

import numpy as np
import pandas as pd

from src import modeles_frequence as mf
from src.config import PROCESSED_DIR

TAILLE_PAQUET = 100_000

# Variable d'origine de chaque colonne de modèle (une ligne par variable).
ORIGINE_TARIF = {
    "DrivAge_cl": "DrivAge", "BonusMalus_cl": "BonusMalus",
    "VehAge_cl": "VehAge", "VehPower_cl": "VehPower",
    "log_Density": "Density", "Region_grp": "Region",
    "VehBrand_grp": "VehBrand", "VehGas": "VehGas",
    "BM_hors_grille": "BM_hors_grille",
    # Colonnes de M3.
    "DrivAge": "DrivAge", "BonusMalus": "BonusMalus", "VehAge": "VehAge",
    "VehPower": "VehPower", "Density": "Density"}
COLONNES_TRAIN_M2 = ["DrivAge_cl", "BonusMalus_cl", "VehAge_cl",
                     "VehPower_cl", "log_Density", "Region_grp",
                     "VehBrand_grp", "VehGas", "DrivAge_large",
                     "BonusMalus_large", "BonusMalus"]


def origine_fraude(colonne):
    """Variable d'origine d'une colonne de L1 ou de B1 (« Make[Honda] »
    -> « Make », « WeekOfMonth (standardisée) » -> « WeekOfMonth »)."""
    nom = colonne.split("[")[0].replace(" (standardisée)", "")
    # Même indicateur, codé NaN -> 0 pour la logistique (D24).
    if nom == "souscription_recente_lr":
        return "souscription_recente"
    return nom


# --------------------------------------------------------------------------
# Interactions : facteurs a et b de chaque colonne z = a·b
# --------------------------------------------------------------------------
def facteurs_interaction_m2(m2, df):
    """Pour chaque colonne d'interaction de M2 : (a, b), indicatrices de
    la classe d'âge large et du niveau de bonus-malus large."""
    age = df["DrivAge_large"].astype(str)
    niveau_bm = df["BonusMalus_large"].astype(str)
    facteurs = {}
    for niveau, blocs in m2.interaction["groupes"].items():
        if niveau == m2.interaction["reference_bm"]:
            continue
        for bloc in blocs:
            if m2.interaction["reference_age"] in bloc:
                continue
            nom = f"DrivAge[{'+'.join(bloc)}]×BonusMalus[{niveau}]"
            facteurs[nom] = (age.isin(bloc).to_numpy(float),
                             (niveau_bm == niveau).to_numpy(float),
                             "DrivAge", "BonusMalus")
    return facteurs


def facteurs_interaction_l1(l1, df):
    """Pour chaque colonne BasePolicy[bp]×Fault[f] de L1 : (a, b)."""
    if not l1.interaction:
        return {}
    complet = l1.encodage._imputer(df)
    facteurs = {}
    for colonne in l1.colonnes_:
        if "×" not in colonne:
            continue
        gauche, droite = colonne.split("×")
        bp = gauche[len("BasePolicy["):-1]
        f = droite[len("Fault["):-1]
        facteurs[colonne] = ((complet["BasePolicy"] == bp).to_numpy(float),
                             (complet["Fault"] == f).to_numpy(float),
                             "BasePolicy", "Fault")
    return facteurs


# --------------------------------------------------------------------------
# Référence d'apprentissage d'un modèle linéaire
# --------------------------------------------------------------------------
def reference_lineaire(matrice, facteurs, df, coefficients, constante,
                       taille=TAILLE_PAQUET):
    """Moyennes d'apprentissage nécessaires aux SHAP linéaires.

    Args:
        matrice: fonction df -> matrice de régression (sans la constante
            si `constante` est donnée à part).
        facteurs: fonction df -> {colonne: (a, b, var_a, var_b)}.
        df: apprentissage.
        coefficients: β, indexés par colonne de la matrice.
        constante: ordonnée à l'origine (0 si elle est dans la matrice).

    Returns:
        Un dictionnaire : moyennes des colonnes, E[a] et E[b] de chaque
        interaction, base = constante + β·moyennes (moyenne du prédicteur
        linéaire sur l'apprentissage).
    """
    somme, somme_a, somme_b = None, {}, {}
    for debut in range(0, len(df), taille):
        paquet = df.iloc[debut:debut + taille]
        s = matrice(paquet).sum()
        somme = s if somme is None else somme + s
        for colonne, (a, b, _, _) in facteurs(paquet).items():
            somme_a[colonne] = somme_a.get(colonne, 0.0) + a.sum()
            somme_b[colonne] = somme_b.get(colonne, 0.0) + b.sum()
    n = len(df)
    moyennes = somme / n
    beta = coefficients.reindex(moyennes.index).fillna(0.0)
    return {"moyennes": moyennes,
            "E_a": {c: v / n for c, v in somme_a.items()},
            "E_b": {c: v / n for c, v in somme_b.items()},
            "base": float(constante + moyennes @ beta), "n": n}


def shap_lineaire(matrice, facteurs, ligne, coefficients, reference,
                  origine):
    """Valeurs SHAP exactes d'un modèle linéaire pour une ligne.

    Returns:
        (base, φ par variable d'origine, φ par colonne de la matrice). La
        base plus la somme des φ redonne le prédicteur linéaire.
    """
    x = matrice(ligne).iloc[0]
    moyennes = reference["moyennes"].reindex(x.index)
    beta = coefficients.reindex(x.index).fillna(0.0)
    phi_colonnes = beta * (x - moyennes)
    if "constante" in phi_colonnes.index:
        phi_colonnes = phi_colonnes.drop("constante")
    interactions = facteurs(ligne)
    par_variable = {}
    for colonne, valeur in phi_colonnes.items():
        if colonne in interactions:
            a, b, var_a, var_b = interactions[colonne]
            a, b = float(a[0]), float(b[0])
            ea, eb = reference["E_a"][colonne], reference["E_b"][colonne]
            eab = float(reference["moyennes"][colonne])
            coef = float(beta[colonne])
            part_a = coef / 2 * ((a * eb - eab) + (a * b - ea * b))
            part_b = coef / 2 * ((ea * b - eab) + (a * b - a * eb))
            par_variable[var_a] = par_variable.get(var_a, 0.0) + part_a
            par_variable[var_b] = par_variable.get(var_b, 0.0) + part_b
        else:
            nom = origine(colonne)
            par_variable[nom] = par_variable.get(nom, 0.0) + float(valeur)
    return reference["base"], pd.Series(par_variable), phi_colonnes


# --------------------------------------------------------------------------
# Tarification : M2 et M3
# --------------------------------------------------------------------------
def charger_train_m2():
    """Apprentissage de M2, colonnes de la matrice seulement."""
    return mf.ajouter_bm_hors_grille(pd.read_parquet(
        PROCESSED_DIR / "freq_glm_train.parquet",
        columns=COLONNES_TRAIN_M2))


def _matrice_m2(m2):
    return m2._matrice


def _origine_m2(colonne):
    return ORIGINE_TARIF[colonne.split("[")[0]]


def reference_m2(m2, train):
    return reference_lineaire(
        _matrice_m2(m2), lambda d: facteurs_interaction_m2(m2, d), train,
        m2.resultat.params, 0.0)


def shap_m2(m2, ligne_glm, reference):
    """SHAP linéaires de M2 (log de la fréquence), une ligne par
    variable d'origine."""
    return shap_lineaire(_matrice_m2(m2),
                         lambda d: facteurs_interaction_m2(m2, d),
                         ligne_glm, m2.resultat.params, reference,
                         _origine_m2)


def shap_arbres(modele, ligne, origine=None):
    """SHAP natives de LightGBM (M3 ou B1) : (base, φ par variable)."""
    x = modele._x(ligne)
    valeurs = modele.modele.predict(x, pred_contrib=True)[0]
    phi = pd.Series(valeurs[:-1], index=list(x.columns))
    if origine is not None:
        phi = phi.groupby(origine).sum()
    return float(valeurs[-1]), phi


def shap_m3(m3, ligne_boost):
    return shap_arbres(m3, ligne_boost,
                       lambda c: ORIGINE_TARIF.get(c, c.replace("_grp", "")))


# --------------------------------------------------------------------------
# Fraude : L1 et B1
# --------------------------------------------------------------------------
def reference_l1(l1, train):
    return reference_lineaire(
        l1.encodage.transform, lambda d: facteurs_interaction_l1(l1, d),
        train, l1.coefficients, float(l1.modele.intercept_[0]))


def shap_l1(l1, ligne, reference):
    """SHAP linéaires de L1 (log de la cote du score brut)."""
    return shap_lineaire(l1.encodage.transform,
                         lambda d: facteurs_interaction_l1(l1, d), ligne,
                         l1.coefficients, reference, origine_fraude)


def shap_b1(b1, ligne):
    return shap_arbres(b1, ligne)


def logit(p):
    p = np.asarray(p, dtype=float)
    return np.log(p) - np.log1p(-p)


def aligner(phi_retenu, phi_challenger):
    """Même ordre de variables pour les deux modèles d'un problème : ordre
    décroissant de |φ| du modèle retenu, puis variables propres au
    challenger. Une variable absente d'un modèle vaut NaN."""
    ordre = list(phi_retenu.abs().sort_values(ascending=False).index)
    ordre += [v for v in phi_challenger.abs().sort_values(
        ascending=False).index if v not in ordre]
    return pd.DataFrame({"retenu": phi_retenu.reindex(ordre),
                         "challenger": phi_challenger.reindex(ordre)})
