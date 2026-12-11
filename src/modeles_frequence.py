"""Modèles de fréquence des sinistres (objectif O1 : tarification).

Tous les modèles prédisent la même cible : la fréquence ClaimNb / Exposure,
avec Exposure comme poids. Pour la loi de Poisson, c'est équivalent à un
offset log(Exposure) ; les GLM statsmodels utilisent directement cet offset.
Tous les modèles sont donc comparés avec la même déviance de Poisson
pondérée.

Règles : le test n'est jamais lu dans ce module, sauf par
evaluer_sur_test(), appelée une seule fois en fin de notebook. Tous les
réglages se font par validation croisée sur la colonne fold (plis par
groupes de profil). Les colonnes de diagnostic ne sont jamais des variables.

Commande de réglage des boostings (longue, reprise possible) :
    python -m src.modeles_frequence reglage
"""

import os

# Un seul fil de calcul pour numpy : limite la mémoire réservée au démarrage.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import gc  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import mean_poisson_deviance  # noqa: E402

from src.config import PROCESSED_DIR, PROJECT_ROOT, SEED  # noqa: E402

MODELS_DIR = PROJECT_ROOT / "models"
BASE_OPTUNA = MODELS_DIR / "optuna_frequence.db"
FICHIER_HYPERPARAMETRES = MODELS_DIR / "hyperparametres_frequence.json"

N_PLIS = 5
N_ESSAIS = 40
ARRET_PRECOCE = 100
ARBRES_MAX = 5000
MIN_SINISTRES_CASE = 100  # règle de fusion de l'interaction (M2)
SEUIL_EQUILIBRE = 0.01  # écart toléré entre sinistres prédits et observés
ECHECS_MAX = 10  # essais rejoués après un manque de mémoire


# --------------------------------------------------------------------------
# Données et mesure
# --------------------------------------------------------------------------

def charger_apprentissage():
    """Versions GLM et boosting de l'apprentissage, et description JSON."""
    glm = pd.read_parquet(PROCESSED_DIR / "freq_glm_train.parquet")
    boost = pd.read_parquet(PROCESSED_DIR / "freq_boost_train.parquet")
    variables = json.loads(
        (PROCESSED_DIR / "freq_variables.json").read_text("utf-8"))
    assert glm["IDpol"].equals(boost["IDpol"])
    return glm, boost, variables


def grille_bonus_malus(depart=100, plancher=50, baisse=0.05):
    """Valeurs de la grille bonus-malus, calculées par la règle supposée.

    HYPOTHÈSE (règle française) : à partir de 100, le coefficient baisse de
    5 % par an sans sinistre responsable, avec arrondi par défaut, jusqu'au
    plancher de 50. On obtient 100, 95, 90, 85, 80, 76, 72, 68, 64, 60, 57,
    54, 51, 50.
    """
    grille = [depart]
    while grille[-1] > plancher:
        grille.append(max(plancher, int(grille[-1] * (1 - baisse))))
    return grille


def ajouter_bm_hors_grille(df):
    """Copie de df avec BM_hors_grille : 1 si BonusMalus < 100 et hors de la
    grille légale (signe supposé d'un sinistre passé), 0 sinon.

    L'indicateur ne dépend que de BonusMalus, connu à la tarification :
    aucune fuite d'information, et aucune règle apprise sur les données.
    """
    copie = df.copy()
    copie["BM_hors_grille"] = ((copie["BonusMalus"] < 100)
                               & ~copie["BonusMalus"].isin(
                                   grille_bonus_malus())).astype(int)
    return copie


def ajouter_log_exposition(df):
    """Copie de df avec log_Exposure comme variable explicative.

    Réservé à la sensibilité S2 (LightGBM avec la durée d'observation comme
    variable) : **non utilisable pour tarifer**, car la durée n'est pas
    connue à la souscription et dépend en partie des sinistres.
    """
    copie = df.copy()
    copie["log_Exposure"] = np.log(copie["Exposure"])
    return copie


def frequence_avec_ic(df, groupe):
    """Exposition, sinistres et fréquence par groupe, avec un intervalle de
    confiance exact à 95 % (loi de Poisson, méthode de Garwood)."""
    from scipy.stats import chi2

    table = df.groupby(groupe, observed=True).agg(
        contrats=("ClaimNb", "size"), exposition=("Exposure", "sum"),
        sinistres=("ClaimNb", "sum"))
    table["frequence"] = table["sinistres"] / table["exposition"]
    table["ic_bas"] = chi2.ppf(0.025, 2 * table["sinistres"]) / 2 \
        / table["exposition"]
    table["ic_haut"] = chi2.ppf(0.975, 2 * table["sinistres"] + 2) / 2 \
        / table["exposition"]
    return table


def baisses_significatives(table, seuil_z=1.96):
    """Baisses de fréquence significatives entre modalités consécutives.

    Test de la différence de deux taux de Poisson : z = (f1 - f2) /
    racine(n1 / E1² + n2 / E2²). Une baisse est significative si z dépasse
    seuil_z (5 % bilatéral).

    Args:
        table: résultat de frequence_avec_ic, dans l'ordre croissant.

    Returns:
        La liste des couples (modalité, modalité suivante, z) concernés.
    """
    baisses = []
    lignes = list(table.iterrows())
    for (m1, a), (m2, b) in zip(lignes[:-1], lignes[1:]):
        ecart = np.sqrt(a["sinistres"] / a["exposition"] ** 2
                        + b["sinistres"] / b["exposition"] ** 2)
        z = (a["frequence"] - b["frequence"]) / ecart if ecart > 0 else 0
        if z > seuil_z:
            baisses.append((m1, m2, round(float(z), 2)))
    return baisses


def frequence_observee(df):
    """Cible commune : fréquence annuelle observée de chaque ligne."""
    return df["ClaimNb"] / df["Exposure"]


def deviance(df, frequence_predite):
    """Déviance de Poisson moyenne, pondérée par l'exposition."""
    return mean_poisson_deviance(frequence_observee(df), frequence_predite,
                                 sample_weight=df["Exposure"])


# --------------------------------------------------------------------------
# GLM de Poisson (statsmodels)
# --------------------------------------------------------------------------

def apprendre_interaction(train, min_sinistres=MIN_SINISTRES_CASE):
    """Fusions de l'interaction DrivAge_large × BonusMalus_large (M2, D16).

    Pour chaque niveau de bonus-malus, une case de moins de min_sinistres
    sinistres dans l'apprentissage est fusionnée avec la classe d'âge
    voisine, au même niveau de bonus-malus, jusqu'à ce que toutes les cases
    atteignent le seuil (la voisine la moins fournie est choisie).

    Returns:
        Un dictionnaire : références des deux variables, groupes de classes
        d'âge par niveau de bonus-malus, et journal des fusions.
    """
    ages = list(train["DrivAge_large"].cat.categories)
    niveaux = list(train["BonusMalus_large"].cat.categories)
    sinistres = (train.groupby(["DrivAge_large", "BonusMalus_large"],
                               observed=False)["ClaimNb"].sum())
    exposition = train.groupby("DrivAge_large", observed=False)["Exposure"]
    reference_age = str(exposition.sum().idxmax())
    reference_bm = str(train.groupby("BonusMalus_large", observed=False)
                       ["Exposure"].sum().idxmax())

    groupes, fusions = {}, []
    for niveau in niveaux:
        blocs = [[a] for a in ages]

        def total(bloc):
            return int(sum(sinistres[(a, niveau)] for a in bloc))

        while len(blocs) > 1:
            totaux = [total(b) for b in blocs]
            faible = int(np.argmin(totaux))
            if totaux[faible] >= min_sinistres:
                break
            if faible == 0:
                voisine = 1
            elif faible == len(blocs) - 1:
                voisine = faible - 1
            else:
                voisine = (faible - 1 if totaux[faible - 1]
                           <= totaux[faible + 1] else faible + 1)
            premier, second = sorted((faible, voisine))
            fusions.append({
                "BonusMalus_large": niveau,
                "case fusionnée": " + ".join(blocs[faible]),
                "sinistres": totaux[faible],
                "avec": " + ".join(blocs[voisine]),
                "effet": ("aucun : niveau de référence"
                          if niveau == reference_bm else "colonne commune"),
            })
            blocs[premier] = blocs[premier] + blocs[second]
            del blocs[second]
        groupes[niveau] = blocs
    return {"reference_age": reference_age, "reference_bm": reference_bm,
            "groupes": groupes, "fusions": fusions}


def matrice_glm(df, variables, references, interaction=None,
                offset_libre=False):
    """Matrice de régression du GLM (codage par rapport à la référence).

    Args:
        df: version GLM des données.
        variables: variables explicatives (qualitatives ou log_Density).
        references: modalité de référence de chaque variable qualitative.
        interaction: résultat de apprendre_interaction, ou None (M1).
        offset_libre: ajoute log_Exposure comme variable (coefficient libre)
            au lieu de l'utiliser en offset.

    Returns:
        Un tableau de colonnes numériques, constante comprise. Ses colonnes
        ne dépendent que des catégories, donc sont identiques d'un pli à
        l'autre.
    """
    colonnes = {"constante": np.ones(len(df))}
    for variable in variables:
        if isinstance(df[variable].dtype, pd.CategoricalDtype):
            for modalite in df[variable].cat.categories:
                if str(modalite) != references[variable]:
                    colonnes[f"{variable}[{modalite}]"] = (
                        df[variable] == modalite).to_numpy(dtype=float)
        else:
            colonnes[variable] = df[variable].to_numpy(dtype=float)
    if interaction is not None:
        age = df["DrivAge_large"].astype(str)
        niveau_bm = df["BonusMalus_large"].astype(str)
        for niveau, blocs in interaction["groupes"].items():
            if niveau == interaction["reference_bm"]:
                continue
            for bloc in blocs:
                if interaction["reference_age"] in bloc:
                    continue
                nom = f"DrivAge[{'+'.join(bloc)}]×BonusMalus[{niveau}]"
                colonnes[nom] = (age.isin(bloc) & (niveau_bm == niveau)) \
                    .to_numpy(dtype=float)
    if offset_libre:
        colonnes["log_Exposure"] = df["log_Exposure"].to_numpy(dtype=float)
    return pd.DataFrame(colonnes, index=df.index)


class GLMPoisson:
    """GLM de Poisson statsmodels, avec offset log(Exposure).

    Avec alpha_nb, la loi devient binomiale négative (NB2, paramètre de
    surdispersion alpha fixé), pour comparaison (D8).
    """

    def __init__(self, variables, references, interaction=None,
                 offset_libre=False, alpha_nb=None):
        self.variables = list(variables)
        self.references = references
        self.interaction = interaction
        self.offset_libre = offset_libre
        self.alpha_nb = alpha_nb
        self.resultat = None
        self.duree = None

    def _matrice(self, df):
        return matrice_glm(df, self.variables, self.references,
                           self.interaction, self.offset_libre)

    def fit(self, df):
        """Ajuste le modèle sur ClaimNb, avec l'offset log(Exposure)."""
        import statsmodels.api as sm

        debut = time.perf_counter()
        offset = None if self.offset_libre else df["log_Exposure"]
        matrice = self._matrice(df)
        # Valeurs de départ : constante = log(fréquence moyenne), autres
        # coefficients nuls (coefficient de log_Exposure à 1 s'il est libre).
        depart = pd.Series(0.0, index=matrice.columns)
        depart["constante"] = np.log(df["ClaimNb"].sum()
                                     / df["Exposure"].sum())
        if self.offset_libre:
            depart["log_Exposure"] = 1.0
        # Méthode de Newton : même estimateur que l'IRLS (maximum de
        # vraisemblance), sans la décomposition de la matrice complète,
        # coûteuse en mémoire (seule la matrice X'WX, petite, est inversée).
        famille = (sm.families.Poisson() if self.alpha_nb is None else
                   sm.families.NegativeBinomial(alpha=self.alpha_nb))
        self.resultat = sm.GLM(df["ClaimNb"], matrice, family=famille,
                               offset=offset).fit(
            method="newton", start_params=depart.to_numpy(), maxiter=100,
            tol=1e-10, disp=0)
        self.duree = time.perf_counter() - debut
        return self

    def predict_frequence(self, df):
        """Fréquence annuelle prédite (sinistres prédits / exposition)."""
        lineaire = (self._matrice(df).to_numpy()
                    @ self.resultat.params.to_numpy())
        if self.offset_libre:
            return np.exp(lineaire) / df["Exposure"].to_numpy()
        return np.exp(lineaire)

    def intervalle_frequence(self, df, phi=1.0, niveau=0.95):
        """Intervalle de la fréquence moyenne prédite, par la méthode delta.

        Sur l'échelle du prédicteur linéaire η = xᵀβ : Var(η) = xᵀ Σ x, avec
        Σ la matrice de covariance des coefficients multipliée par φ
        (quasi-Poisson). L'intervalle η ± z·√Var(η) est ensuite transformé
        par l'exponentielle, ce qui le garde positif. Il porte sur la
        fréquence moyenne d'un contrat de ce profil (incertitude des
        coefficients), pas sur le nombre de sinistres d'un contrat.

        Returns:
            (borne basse, borne haute), en fréquence annuelle.
        """
        from scipy.stats import norm

        x = self._matrice(df).to_numpy()
        beta = self.resultat.params.to_numpy()
        covariance = self.resultat.cov_params().to_numpy() * phi
        eta = x @ beta
        ecart_type = np.sqrt(np.einsum("ij,jk,ik->i", x, covariance, x))
        z = norm.ppf(0.5 + niveau / 2)
        return np.exp(eta - z * ecart_type), np.exp(eta + z * ecart_type)

    @property
    def n_parametres(self):
        return len(self.resultat.params)

    @property
    def converge(self):
        """Statut de convergence de l'algorithme de Newton."""
        return bool(self.resultat.mle_retvals.get("converged", False))


# Statuts de convergence de tous les GLM ajustés en validation croisée.
CONVERGENCES_CV = []


def cv_glm(glm, fabriquer, nom=""):
    """Déviance de validation croisée d'un GLM sur les 5 plis.

    Args:
        glm: version GLM de l'apprentissage, avec la colonne fold.
        fabriquer: fonction (apprentissage du pli) -> GLMPoisson non ajusté ;
            elle permet d'apprendre l'interaction sur le seul pli (R3).
        nom: libellé du modèle, pour le relevé des convergences.

    Returns:
        La liste des déviances des 5 plis de validation. Le statut de
        convergence de chaque ajustement est ajouté à CONVERGENCES_CV.
    """
    deviances = []
    for pli in range(N_PLIS):
        app, val = glm[glm["fold"] != pli], glm[glm["fold"] == pli]
        modele = fabriquer(app).fit(app)
        CONVERGENCES_CV.append({"modèle": nom, "pli": pli,
                                "convergé": modele.converge})
        deviances.append(deviance(val, modele.predict_frequence(val)))
    return deviances


def dispersion_pearson(modele):
    """Khi-deux de Pearson / degrés de liberté (1 pour une loi de Poisson)."""
    return modele.resultat.pearson_chi2 / modele.resultat.df_resid


def dispersion_deviance(modele):
    """Déviance / degrés de liberté, autre estimateur de la dispersion."""
    return modele.resultat.deviance / modele.resultat.df_resid


def pearson_par_classe(modele, df, classes):
    """Statistique de Pearson moyenne par classe (par exemple d'exposition).

    Pour chaque classe : somme((N - mu)² / mu) / nombre de contrats, avec mu
    le nombre de sinistres prédit. Une valeur proche de 1 correspond à une
    loi de Poisson.
    """
    attendus = modele.predict_frequence(df) * df["Exposure"].to_numpy()
    termes = (df["ClaimNb"].to_numpy() - attendus) ** 2 / attendus
    # pd.Categorical garde l'ordre des classes (et non l'ordre alphabétique).
    table = pd.DataFrame({"classe": pd.Categorical(classes), "terme": termes,
                          "attendus": attendus,
                          "observes": df["ClaimNb"].to_numpy()})
    return table.groupby("classe", observed=True).agg(
        contrats=("terme", "size"),
        sinistres_attendus_moyens=("attendus", "mean"),
        pearson_moyen=("terme", "mean"),
        part_du_khi2=("terme", "sum")).assign(
        part_du_khi2=lambda t: t["part_du_khi2"] / termes.sum())


def alpha_moments(modele, df):
    """Paramètre alpha de la binomiale négative NB2, par les moments.

    Pour NB2, Var(N) = mu + alpha * mu². L'estimateur est
    alpha = somme((N - mu)² - N) / somme(mu²), calculé avec les nombres de
    sinistres prédits par le GLM de Poisson.
    """
    attendus = modele.predict_frequence(df) * df["Exposure"].to_numpy()
    observes = df["ClaimNb"].to_numpy()
    return float(((observes - attendus) ** 2 - observes).sum()
                 / (attendus ** 2).sum())


# --------------------------------------------------------------------------
# Boostings
# --------------------------------------------------------------------------

def variables_boost(variables):
    """Variables et colonnes catégorielles de la version boosting."""
    return (variables["boosting"]["variables"],
            variables["boosting"]["categorielles"])


class Boosting:
    """Interface commune à LightGBM, XGBoost et CatBoost (cible : fréquence,
    poids : exposition, objectif de Poisson)."""

    def __init__(self, nom, params, colonnes, categorielles, n_arbres=None,
                 contraintes=None):
        self.nom = nom
        self.params = dict(params)
        self.colonnes = list(colonnes)
        self.categorielles = list(categorielles)
        self.n_arbres = n_arbres
        self.contraintes = contraintes
        self.modele = None
        self.meilleure_iteration = None
        self.duree = None
        self.facteur = 1.0  # correction d'équilibre global, 1 par défaut

    def _x(self, df):
        x = df[self.colonnes].copy()
        if self.nom == "catboost":
            for colonne in self.categorielles:
                x[colonne] = x[colonne].astype(str)
        return x

    def fit(self, df, validation=None):
        """Ajuste le modèle ; avec validation, arrêt précoce sur ce jeu."""
        debut = time.perf_counter()
        x, y, w = self._x(df), frequence_observee(df), df["Exposure"]
        n_arbres = self.n_arbres or ARBRES_MAX
        if self.nom == "lightgbm":
            self._fit_lightgbm(x, y, w, validation, n_arbres)
        elif self.nom == "xgboost":
            self._fit_xgboost(x, y, w, validation, n_arbres)
        elif self.nom == "catboost":
            self._fit_catboost(x, y, w, validation, n_arbres)
        else:
            raise ValueError(self.nom)
        self.duree = time.perf_counter() - debut
        return self

    def _fit_lightgbm(self, x, y, w, validation, n_arbres):
        import lightgbm as lgb

        params = {"objective": "poisson", "verbose": -1, "random_state": SEED,
                  "n_estimators": n_arbres, **self.params}
        if self.contraintes is not None:
            params["monotone_constraints"] = [
                self.contraintes.get(c, 0) for c in self.colonnes]
        self.modele = lgb.LGBMRegressor(**params)
        options = {}
        if validation is not None:
            options = {"eval_X": (self._x(validation),),
                       "eval_y": (frequence_observee(validation),),
                       "eval_sample_weight": [validation["Exposure"]],
                       "callbacks": [lgb.early_stopping(ARRET_PRECOCE,
                                                        verbose=False)]}
        self.modele.fit(x, y, sample_weight=w, **options)
        self.meilleure_iteration = (self.modele.best_iteration_
                                    if validation is not None else n_arbres)

    def _fit_xgboost(self, x, y, w, validation, n_arbres):
        import xgboost as xgb

        params = {"objective": "count:poisson", "tree_method": "hist",
                  "seed": SEED, "eval_metric": "poisson-nloglik",
                  **self.params}
        donnees = xgb.DMatrix(x, y, weight=w, enable_categorical=True)
        options = {}
        if validation is not None:
            dval = xgb.DMatrix(self._x(validation),
                               frequence_observee(validation),
                               weight=validation["Exposure"],
                               enable_categorical=True)
            options = {"evals": [(dval, "validation")],
                       "early_stopping_rounds": ARRET_PRECOCE}
        self.modele = xgb.train(params, donnees, n_arbres,
                                verbose_eval=False, **options)
        self.meilleure_iteration = (self.modele.best_iteration + 1
                                    if validation is not None else n_arbres)

    def _fit_catboost(self, x, y, w, validation, n_arbres):
        import catboost as cb

        params = {"loss_function": "Poisson", "random_seed": SEED,
                  "iterations": n_arbres, "verbose": 0,
                  "one_hot_max_size": 255, "border_count": 128,
                  "thread_count": os.cpu_count(), **self.params}
        donnees = cb.Pool(x, y, weight=w, cat_features=self.categorielles)
        options = {}
        if validation is not None:
            params.update({"od_type": "Iter", "od_wait": ARRET_PRECOCE,
                           "use_best_model": True})
            options = {"eval_set": cb.Pool(
                self._x(validation), frequence_observee(validation),
                weight=validation["Exposure"],
                cat_features=self.categorielles)}
        self.modele = cb.CatBoostRegressor(**params)
        self.modele.fit(donnees, **options)
        self.meilleure_iteration = (self.modele.get_best_iteration() + 1
                                    if validation is not None else n_arbres)

    def predict_frequence(self, df):
        """Fréquence annuelle prédite, corrigée du facteur d'équilibre."""
        x = self._x(df)
        if self.nom == "lightgbm":
            brut = self.modele.predict(
                x, num_iteration=self.meilleure_iteration)
        elif self.nom == "xgboost":
            import xgboost as xgb

            brut = self.modele.predict(
                xgb.DMatrix(x, enable_categorical=True),
                iteration_range=(0, self.meilleure_iteration))
        else:
            brut = self.modele.predict(x, prediction_type="Exponent")
        return np.asarray(brut) * self.facteur

    @property
    def n_arbres_utilises(self):
        return int(self.meilleure_iteration)


def proposer_parametres(essai, nom):
    """Espace de recherche Optuna de chaque boosting."""
    if nom == "lightgbm":
        return {
            "learning_rate": essai.suggest_float("learning_rate", 0.01, 0.2,
                                                 log=True),
            "num_leaves": essai.suggest_int("num_leaves", 8, 128, log=True),
            "min_child_samples": essai.suggest_int("min_child_samples", 50,
                                                   3000, log=True),
            "subsample": essai.suggest_float("subsample", 0.5, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": essai.suggest_float("colsample_bytree", 0.5,
                                                    1.0),
            "reg_lambda": essai.suggest_float("reg_lambda", 1e-3, 10,
                                              log=True),
            "reg_alpha": essai.suggest_float("reg_alpha", 1e-3, 10, log=True),
        }
    if nom == "xgboost":
        return {
            "eta": essai.suggest_float("eta", 0.01, 0.2, log=True),
            "max_depth": essai.suggest_int("max_depth", 3, 8),
            "min_child_weight": essai.suggest_float("min_child_weight", 0.1,
                                                    100, log=True),
            "subsample": essai.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": essai.suggest_float("colsample_bytree", 0.5,
                                                    1.0),
            "lambda": essai.suggest_float("lambda", 1e-3, 10, log=True),
            "alpha": essai.suggest_float("alpha", 1e-3, 10, log=True),
        }
    if nom == "catboost":
        return {
            "learning_rate": essai.suggest_float("learning_rate", 0.02, 0.3,
                                                 log=True),
            "depth": essai.suggest_int("depth", 4, 8),
            "l2_leaf_reg": essai.suggest_float("l2_leaf_reg", 1, 30,
                                               log=True),
            "random_strength": essai.suggest_float("random_strength", 0.1, 10,
                                                   log=True),
            "bagging_temperature": essai.suggest_float("bagging_temperature",
                                                       0.0, 1.0),
        }
    raise ValueError(nom)


def regler_boosting(nom, boost, colonnes, categorielles, n_essais=N_ESSAIS):
    """Recherche Optuna (validation croisée par plis de groupes).

    Critère : déviance de Poisson pondérée moyenne sur les 5 plis, avec
    arrêt précoce sur le pli de validation. Un essai peu prometteur est
    interrompu après quelques plis (élagage par la médiane). Les essais sont
    enregistrés dans models/optuna_frequence.db : la recherche reprend où
    elle s'est arrêtée.

    Returns:
        L'étude Optuna.
    """
    import optuna

    MODELS_DIR.mkdir(exist_ok=True)
    etude = optuna.create_study(
        study_name=f"frequence_{nom}", storage=f"sqlite:///{BASE_OPTUNA}",
        load_if_exists=True, direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5,
                                           n_warmup_steps=1))

    def objectif(essai):
        params = proposer_parametres(essai, nom)
        deviances, iterations = [], []
        for pli in range(N_PLIS):
            app, val = boost[boost["fold"] != pli], boost[boost["fold"] == pli]
            try:
                modele = Boosting(nom, params, colonnes, categorielles).fit(
                    app, validation=val)
            except Exception as erreur:
                # Les bibliothèques signalent un manque de mémoire par leur
                # propre exception (« bad allocation ») : on la convertit pour
                # que l'essai soit marqué échoué puis rejoué.
                if "alloc" in str(erreur).lower():
                    gc.collect()
                    raise MemoryError(str(erreur)) from erreur
                raise
            deviances.append(deviance(val, modele.predict_frequence(val)))
            iterations.append(modele.meilleure_iteration)
            # Libère le modèle du pli : sans cela, la mémoire s'accumule
            # d'un essai à l'autre (échec « bad allocation » observé).
            del modele
            gc.collect()
            essai.report(float(np.mean(deviances)), pli)
            if essai.should_prune():
                raise optuna.TrialPruned()
        essai.set_user_attr("iterations", iterations)
        essai.set_user_attr("deviances", deviances)
        return float(np.mean(deviances))

    # Seuls les essais complets ou élagués comptent. Un essai arrêté par un
    # manque de mémoire est marqué échoué puis rejoué avec les mêmes
    # paramètres (au plus ECHECS_MAX échecs par étude et par lancement).
    etats_valides = (optuna.trial.TrialState.COMPLETE,
                     optuna.trial.TrialState.PRUNED)
    echecs = 0
    while True:
        valides = [e for e in etude.trials if e.state in etats_valides]
        restants = n_essais - len(valides)
        if restants <= 0:
            break
        deja_prevus = [e.params for e in etude.trials
                       if e.state in etats_valides
                       or e.state == optuna.trial.TrialState.WAITING]
        for e in etude.trials:
            if (e.state == optuna.trial.TrialState.FAIL
                    and e.params not in deja_prevus):
                etude.enqueue_trial(e.params)
                deja_prevus.append(e.params)
        n_avant = len(etude.trials)
        etude.optimize(objectif, n_trials=restants, catch=(MemoryError,))
        echecs += sum(e.state == optuna.trial.TrialState.FAIL
                      for e in etude.trials[n_avant:])
        if echecs > ECHECS_MAX:
            raise MemoryError(f"{nom} : plus de {ECHECS_MAX} essais arrêtés "
                              "par manque de mémoire")
    return etude


def choix_boosting(etude):
    """Hyperparamètres retenus et nombre d'arbres final.

    Le nombre d'arbres final est la moyenne des meilleures itérations des
    5 plis du meilleur essai (arrondie).
    """
    import optuna

    meilleur = etude.best_trial
    n_arbres = int(round(np.mean(meilleur.user_attrs["iterations"])))
    # Durée cumulée des essais enregistrés (la recherche a pu être faite en
    # plusieurs lancements) ; les essais échoués sont comptés à part.
    etats = optuna.trial.TrialState
    duree = sum((e.datetime_complete - e.datetime_start).total_seconds()
                for e in etude.trials
                if e.datetime_complete is not None
                and e.datetime_start is not None)
    return {"params": meilleur.params, "n_arbres": n_arbres,
            "deviance_cv_reglage": meilleur.value,
            "iterations_par_pli": meilleur.user_attrs["iterations"],
            "meilleur_essai": meilleur.number,
            "essais_complets": sum(e.state == etats.COMPLETE
                                   for e in etude.trials),
            "essais_elagues": sum(e.state == etats.PRUNED
                                  for e in etude.trials),
            "essais_echoues_rejoues": sum(e.state == etats.FAIL
                                          for e in etude.trials),
            "duree_reglage_min": round(duree / 60, 1)}


def cv_boosting(nom, params, n_arbres, boost, colonnes, categorielles,
                contraintes=None):
    """Déviance de validation croisée, nombre d'arbres fixé (sans arrêt
    précoce) : mesure comparable aux GLM. contraintes : contraintes
    monotones de LightGBM, par exemple {"BonusMalus": 1}."""
    deviances = []
    for pli in range(N_PLIS):
        app, val = boost[boost["fold"] != pli], boost[boost["fold"] == pli]
        modele = Boosting(nom, params, colonnes, categorielles,
                          n_arbres=n_arbres, contraintes=contraintes).fit(app)
        deviances.append(deviance(val, modele.predict_frequence(val)))
    return deviances


def equilibre(modele, df):
    """Sinistres prédits / sinistres observés."""
    predits = (modele.predict_frequence(df) * df["Exposure"]).sum()
    return predits / df["ClaimNb"].sum()


# --------------------------------------------------------------------------
# Commande de réglage
# --------------------------------------------------------------------------

def main_reglage():
    """Règle les trois boostings et enregistre les choix (models/)."""
    _, boost, variables = charger_apprentissage()
    colonnes, categorielles = variables_boost(variables)
    choix = {}
    if FICHIER_HYPERPARAMETRES.exists():
        choix = json.loads(FICHIER_HYPERPARAMETRES.read_text("utf-8"))
    for nom in ("lightgbm", "xgboost", "catboost"):
        print(f"Réglage de {nom} ({N_ESSAIS} essais)...", flush=True)
        etude = regler_boosting(nom, boost, colonnes, categorielles)
        choix[nom] = choix_boosting(etude)
        FICHIER_HYPERPARAMETRES.write_text(
            json.dumps(choix, ensure_ascii=False, indent=2), "utf-8")
        print(f"  {nom} : déviance CV {choix[nom]['deviance_cv_reglage']:.5f}"
              f", {choix[nom]['n_arbres']} arbres", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["reglage"]:
        main_reglage()
    else:
        print(__doc__)
