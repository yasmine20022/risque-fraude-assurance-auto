"""Modèles de détection de la fraude (fraud_oracle, objectif O2).

Toutes les fonctions de ce module n'utilisent que l'apprentissage
(data/processed/fraude_train.parquet) et sa colonne `fold` (5 plis
stratifiés). Le test n'est ni chargé ni lu ici.

Modèles :
    R0  hasard (référence analytique) ;
    R1  règles d'expert (profils de 2 ou 3 variables, borne de Wilson) ;
    L1  régression logistique régularisée (L2) ;
    B1  LightGBM ; B2  CatBoost ;
    U1  Isolation Forest (non supervisé).

Chaque modèle existe en version principale (sans Fault, rapport_police,
temoin_present, DriverRating) et secondaire (avec ces variables), P1.

Commande séparée pour la recherche Optuna (plusieurs dizaines de minutes) :
    python -m src.modeles_fraude reglage
"""

import os

# OpenBLAS réserve de la mémoire par fil de calcul : un seul fil suffit.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from itertools import combinations  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import IsolationForest  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

from src.config import PROCESSED_DIR, PROJECT_ROOT, SEED  # noqa: E402

MODELS_DIR = PROJECT_ROOT / "models"
BASE_OPTUNA = MODELS_DIR / "optuna_fraude.db"
FICHIER_HYPERPARAMETRES = MODELS_DIR / "hyperparametres_fraude.json"

CIBLE = "FraudFound_P"
N_PLIS = 5
N_ESSAIS = 40
ARRET_PRECOCE = 100
ARBRES_MAX = 3000
PART_ALERTE = 0.05  # indicateur métier principal (D25, P2)
VERSIONS = {"principale": "principale",
            "secondaire": "secondaire_borne_haute"}
VARIABLES_P1 = ["Fault", "rapport_police", "temoin_present", "DriverRating"]
# Variables candidates (R4), dans l'ordre du fichier fraude_variables.json.
CANDIDATES = ["CategorieContrat", "franchise_500", "demenagement_2_3_ans",
              "AgeOfVehicle", "MaritalStatus", "VehiclePrice"]
CANDIDATES_D29 = ["AgeOfVehicle", "MaritalStatus", "VehiclePrice"]
PLIS_MIN_CANDIDATE = 4  # plis sur 5 où la candidate doit améliorer l'AP
# Règles d'expert (R1).
N_REGLES = 5
EFFECTIF_MIN_REGLE = 50
# Non-redondance des règles (décision du 19/11/2026) : un profil est écarté
# si plus de cette part de ses déclarations est déjà couverte.
SEUIL_RECOUVREMENT = 0.5
# Isolation Forest (U1) : paramètres fixés, sans réglage par l'étiquette.
PARAMS_U1 = {"n_estimators": 300, "max_samples": 256}


# --------------------------------------------------------------------------
# Données et mesures
# --------------------------------------------------------------------------
def charger_apprentissage():
    """Apprentissage du découpage principal et description JSON."""
    df = pd.read_parquet(PROCESSED_DIR / "fraude_train.parquet")
    variables = json.loads(
        (PROCESSED_DIR / "fraude_variables.json").read_text("utf-8"))
    return df, variables


def liste(variables, version, famille):
    """Liste de variables d'une version (principale, secondaire) et d'une
    famille de modèles (logistique, boosting)."""
    return list(variables["listes_P1"][VERSIONS[version]][famille])


def ordre_aleatoire(score, seed=SEED):
    """Indices du plus grand au plus petit score ; les ex aequo sont
    départagés au hasard (graine fixe)."""
    score = np.asarray(score, dtype=float)
    hasard = np.random.default_rng(seed).random(len(score))
    return np.lexsort((hasard, -score))


def mesures_alerte(y, score, part=PART_ALERTE, seed=SEED):
    """Rappel, précision et lift quand on inspecte la part `part` des
    dossiers les plus suspects (arrondi au dossier supérieur)."""
    y = np.asarray(y)
    n_alertes = math.ceil(part * len(y))
    alertes = ordre_aleatoire(score, seed)[:n_alertes]
    trouvees = y[alertes].sum()
    precision = trouvees / n_alertes
    return {"rappel": trouvees / y.sum(), "précision": precision,
            "lift": precision / y.mean()}


def average_precision(y, score):
    """Aire sous la courbe précision-rappel (average precision)."""
    return float(average_precision_score(y, score))


def brier(y, probabilite):
    """Score de Brier : erreur quadratique moyenne des probabilités."""
    return float(np.mean((np.asarray(probabilite) - np.asarray(y)) ** 2))


def wilson_bas(fraudes, effectif, z=1.96):
    """Borne inférieure de l'intervalle de Wilson à 95 % d'une proportion."""
    p = fraudes / effectif
    centre = p + z ** 2 / (2 * effectif)
    marge = z * np.sqrt(p * (1 - p) / effectif + z ** 2 / (4 * effectif ** 2))
    return (centre - marge) / (1 + z ** 2 / effectif)


# --------------------------------------------------------------------------
# R1 : règles d'expert
# --------------------------------------------------------------------------
class ReglesExpert:
    """Cinq profils suspects appris sur l'apprentissage.

    Les profils sont les combinaisons de 2 ou 3 variables de la liste (toutes
    traitées comme catégorielles, valeurs manquantes exclues) comptant au
    moins EFFECTIF_MIN_REGLE déclarations. Ils sont classés par borne
    inférieure de Wilson du taux de fraude, ce qui pénalise les petits
    effectifs. Non-redondance : un profil est écarté si plus de
    SEUIL_RECOUVREMENT (50 %) de ses déclarations d'apprentissage sont déjà
    couvertes par les règles retenues. Un profil inclus dans un profil
    retenu (100 % couvert) est donc toujours écarté, ainsi que les variantes
    d'un même profil complétées par une condition presque toujours vraie.

    Score d'une déclaration : taux de fraude d'apprentissage du meilleur
    profil retenu auquel elle appartient, sinon le taux moyen. Les ex aequo
    sont départagés au hasard (SEED) par un bruit négligeable.
    """

    def __init__(self, variables, n_regles=N_REGLES,
                 effectif_min=EFFECTIF_MIN_REGLE):
        self.variables = list(variables)
        self.n_regles = n_regles
        self.effectif_min = effectif_min

    @staticmethod
    def _valeurs(serie):
        """Valeurs en texte ; un nombre entier stocké en flottant (0.0) est
        écrit sans décimale (0). Les valeurs manquantes restent manquantes."""
        return serie.astype(object).map(
            lambda v: str(int(v)) if isinstance(v, float) and v.is_integer()
            else (v if pd.isna(v) else str(v)))

    @classmethod
    def _codes(cls, serie):
        """Codes entiers d'une variable (-1 pour une valeur manquante) et
        libellés des modalités."""
        codes, modalites = pd.factorize(cls._valeurs(serie), sort=True)
        return codes, list(modalites)

    def fit(self, df):
        y = df[CIBLE].to_numpy()
        self.taux_moyen_ = float(y.mean())
        codes = {v: self._codes(df[v]) for v in self.variables}
        profils = []
        for taille in (2, 3):
            for combo in combinations(self.variables, taille):
                cles = np.zeros(len(df), dtype=np.int64)
                valide = np.ones(len(df), dtype=bool)
                base = 1
                for v in combo:
                    c, modalites = codes[v]
                    valide &= c >= 0
                    cles += np.where(c >= 0, c, 0) * base
                    base *= max(len(modalites), 1)
                uniques, inverse = np.unique(cles[valide],
                                             return_inverse=True)
                effectifs = np.bincount(inverse)
                fraudes = np.bincount(inverse, weights=y[valide])
                for k in np.flatnonzero(effectifs >= self.effectif_min):
                    reste, conditions = int(uniques[k]), []
                    for v in combo:
                        n_mod = max(len(codes[v][1]), 1)
                        conditions.append((v, codes[v][1][reste % n_mod]))
                        reste //= n_mod
                    profils.append({
                        "combo": combo, "cle": int(uniques[k]),
                        "conditions": frozenset(conditions),
                        "declarations": int(effectifs[k]),
                        "fraudes": int(fraudes[k]),
                        "taux": fraudes[k] / effectifs[k],
                        "wilson_bas": wilson_bas(fraudes[k], effectifs[k])})
        profils.sort(key=lambda p: (-p["wilson_bas"], -p["taux"],
                                    sorted(p["conditions"])))
        self.regles_ = []
        couverts = np.zeros(len(df), dtype=bool)
        for profil in profils:
            masque = self._masque_codes(codes, profil)
            if (masque & couverts).sum() > SEUIL_RECOUVREMENT * masque.sum():
                continue
            self.regles_.append(profil)
            couverts |= masque
            if len(self.regles_) == self.n_regles:
                break
        self.n_profils_examines_ = len(profils)
        return self

    @staticmethod
    def _masque_codes(codes, profil):
        """Déclarations de l'apprentissage qui appartiennent au profil."""
        masque = np.ones(len(next(iter(codes.values()))[0]), dtype=bool)
        for variable, modalite in profil["conditions"]:
            c, modalites = codes[variable]
            masque &= c == modalites.index(modalite)
        return masque

    def appartenance(self, df):
        """Matrice booléenne (déclarations × règles)."""
        colonnes = []
        for regle in self.regles_:
            masque = np.ones(len(df), dtype=bool)
            for variable, modalite in regle["conditions"]:
                masque &= (self._valeurs(df[variable])
                           == modalite).fillna(False).to_numpy(bool)
            colonnes.append(masque)
        return np.column_stack(colonnes)

    def predict_score(self, df, seed=SEED):
        appartient = self.appartenance(df)
        score = np.full(len(df), self.taux_moyen_)
        # Les règles sont classées : la première qui s'applique est la
        # meilleure (on remplit donc de la dernière à la première).
        for j in range(len(self.regles_) - 1, -1, -1):
            score[appartient[:, j]] = self.regles_[j]["taux"]
        bruit = np.random.default_rng(seed).uniform(0, 1e-9, len(df))
        return score + bruit

    def texte(self):
        """Les règles en clair."""
        lignes = []
        for i, r in enumerate(self.regles_, 1):
            conditions = " ET ".join(f"{v} = {m}"
                                     for v, m in sorted(r["conditions"]))
            lignes.append({
                "règle": f"R{i}", "énoncé": f"SI {conditions} ALORS suspect",
                "déclarations": r["declarations"], "fraudes": r["fraudes"],
                "taux": r["taux"], "borne de Wilson": r["wilson_bas"]})
        return pd.DataFrame(lignes)


# --------------------------------------------------------------------------
# L1 : régression logistique ; U1 : Isolation Forest (même encodage)
# --------------------------------------------------------------------------
class EncodageLogistique:
    """One-hot des variables qualitatives (nominales et ordonnées, D17 : la
    relation de VehiclePrice est en U), standardisation des variables
    numériques non binaires, indicateurs 0/1 gardés tels quels.

    Valeurs manquantes (une ligne, D2) : modalité la plus fréquente de
    DayOfWeekClaimed et médiane de DelaiDeclaration, apprises sur
    l'apprentissage. Interaction BasePolicy × Fault en option (D18).

    Args:
        reference: True pour omettre la modalité de référence (L1, odds
            ratios lisibles) ; False pour garder toutes les modalités (U1).
    """

    def __init__(self, variables, references, interaction=False,
                 reference=True):
        self.variables = list(variables)
        self.references = references
        self.interaction = interaction
        self.reference = reference

    def fit(self, df):
        self.qualitatives_ = [v for v in self.variables
                              if isinstance(df[v].dtype, pd.CategoricalDtype)]
        numeriques = [v for v in self.variables
                      if v not in self.qualitatives_]
        self.binaires_ = [v for v in numeriques
                          if set(df[v].dropna().unique()) <= {0, 1}]
        self.continues_ = [v for v in numeriques if v not in self.binaires_]
        # Valeurs d'imputation apprises pour toutes les variables, même sans
        # manquant dans l'apprentissage : la ligne incomplète (D2) peut se
        # trouver dans le jeu à prédire.
        self.imputation_ = {v: df[v].mode().iloc[0]
                            for v in self.qualitatives_}
        self.imputation_.update({v: float(df[v].median())
                                 for v in self.continues_})
        complet = self._imputer(df)
        self.modalites_ = {v: list(df[v].cat.categories)
                           for v in self.qualitatives_}
        self.moyennes_ = {v: float(complet[v].mean()) for v in self.continues_}
        self.ecarts_ = {v: float(complet[v].std()) or 1.0
                        for v in self.continues_}
        return self

    def _imputer(self, df):
        complet = df[self.variables].copy()
        for v, valeur in self.imputation_.items():
            complet[v] = complet[v].fillna(valeur)
        return complet

    def transform(self, df):
        complet = self._imputer(df)
        colonnes = {}
        for v in self.qualitatives_:
            for m in self.modalites_[v]:
                if self.reference and str(m) == self.references.get(v):
                    continue
                colonnes[f"{v}[{m}]"] = (complet[v] == m).to_numpy(float)
        for v in self.continues_:
            colonnes[f"{v} (standardisée)"] = (
                (complet[v].to_numpy(float) - self.moyennes_[v])
                / self.ecarts_[v])
        for v in self.binaires_:
            colonnes[v] = complet[v].to_numpy(float)
        if self.interaction:
            ref_bp, ref_f = (self.references["BasePolicy"],
                             self.references["Fault"])
            for bp in self.modalites_["BasePolicy"]:
                for f in self.modalites_["Fault"]:
                    if str(bp) != ref_bp and str(f) != ref_f:
                        colonnes[f"BasePolicy[{bp}]×Fault[{f}]"] = (
                            (complet["BasePolicy"] == bp)
                            & (complet["Fault"] == f)).to_numpy(float)
        return pd.DataFrame(colonnes, index=df.index)


class ModeleLogistique:
    """Régression logistique régularisée (L2)."""

    def __init__(self, variables, references, C=1.0, class_weight=None,
                 interaction=False):
        self.variables = list(variables)
        self.references = references
        self.C = C
        self.class_weight = class_weight
        self.interaction = interaction

    def fit(self, df):
        debut = time.perf_counter()
        self.encodage = EncodageLogistique(self.variables, self.references,
                                           self.interaction).fit(df)
        x = self.encodage.transform(df)
        self.colonnes_ = list(x.columns)
        self.modele = LogisticRegression(
            C=self.C, class_weight=self.class_weight, max_iter=5000,
            random_state=SEED)
        self.modele.fit(x.to_numpy(), df[CIBLE].to_numpy())
        self.duree = time.perf_counter() - debut
        return self

    def predict_score(self, df):
        x = self.encodage.transform(df).to_numpy()
        return self.modele.predict_proba(x)[:, 1]

    @property
    def coefficients(self):
        return pd.Series(self.modele.coef_[0], index=self.colonnes_)


class ModeleIsolation:
    """Isolation Forest, ajusté sans la cible. Score = opposé du score
    d'anomalie : plus il est grand, plus la déclaration est atypique."""

    def __init__(self, variables, references):
        self.variables = list(variables)
        self.references = references

    def fit(self, df):
        debut = time.perf_counter()
        self.encodage = EncodageLogistique(self.variables, self.references,
                                           reference=False).fit(df)
        self.modele = IsolationForest(random_state=SEED, **PARAMS_U1)
        self.modele.fit(self.encodage.transform(df).to_numpy())
        self.duree = time.perf_counter() - debut
        return self

    def predict_score(self, df):
        x = self.encodage.transform(df).to_numpy()
        return -self.modele.score_samples(x)


# --------------------------------------------------------------------------
# B1 et B2 : boostings
# --------------------------------------------------------------------------
class ModeleBoosting:
    """LightGBM (B1) ou CatBoost (B2), objectif binaire.

    Variables nominales : catégorielles natives ; variables ordonnées (D8) :
    codes entiers dans l'ordre naturel ; poids de la classe positive
    (`poids_positif`, de 1 à 16) réglé comme un hyperparamètre (D10).
    """

    def __init__(self, nom, params, colonnes, n_arbres=None):
        self.nom = nom
        self.params = dict(params)
        self.poids_positif = self.params.pop("poids_positif", 1.0)
        self.colonnes = list(colonnes)
        self.n_arbres = n_arbres

    def _x(self, df):
        self.nominales_ = [
            c for c in self.colonnes
            if isinstance(df[c].dtype, pd.CategoricalDtype)
            and not df[c].dtype.ordered]
        x = pd.DataFrame(index=df.index)
        for c in self.colonnes:
            serie = df[c]
            if isinstance(serie.dtype, pd.CategoricalDtype):
                if serie.dtype.ordered:
                    x[c] = serie.cat.codes.replace(-1, np.nan).astype(float)
                elif self.nom == "catboost":
                    x[c] = serie.astype(object).fillna("inconnu").astype(str)
                else:
                    x[c] = serie
            else:
                x[c] = serie.astype(float)
        return x

    def _nominales(self, x):
        """Colonnes nominales : catégorielles non ordonnées à l'origine
        (texte pour CatBoost, catégorie pour LightGBM)."""
        return [c for c in x.columns if c in self.nominales_]

    def fit(self, df, validation=None):
        debut = time.perf_counter()
        x, y = self._x(df), df[CIBLE].to_numpy()
        n_arbres = self.n_arbres or ARBRES_MAX
        if self.nom == "lightgbm":
            self._fit_lightgbm(x, y, validation, n_arbres)
        else:
            self._fit_catboost(x, y, validation, n_arbres)
        self.duree = time.perf_counter() - debut
        return self

    def _fit_lightgbm(self, x, y, validation, n_arbres):
        import lightgbm as lgb

        self.modele = lgb.LGBMClassifier(
            objective="binary", n_estimators=n_arbres, random_state=SEED,
            scale_pos_weight=self.poids_positif, subsample_freq=1,
            verbose=-1, **self.params)
        options = {}
        if validation is not None:
            options = {"eval_set": [(self._x(validation),
                                     validation[CIBLE].to_numpy())],
                       "eval_metric": "average_precision",
                       "callbacks": [lgb.early_stopping(ARRET_PRECOCE,
                                                        verbose=False)]}
        self.modele.fit(x, y, **options)
        self.meilleure_iteration = (self.modele.best_iteration_
                                    if validation is not None else n_arbres)

    def _fit_catboost(self, x, y, validation, n_arbres):
        import catboost as cb

        nominales = self._nominales(x)
        params = {"loss_function": "Logloss", "iterations": n_arbres,
                  "random_seed": SEED, "verbose": 0,
                  "scale_pos_weight": self.poids_positif,
                  "thread_count": os.cpu_count(), **self.params}
        options = {}
        if validation is not None:
            params.update({"eval_metric": "PRAUC", "od_type": "Iter",
                           "od_wait": ARRET_PRECOCE, "use_best_model": True})
            options = {"eval_set": cb.Pool(self._x(validation),
                                           validation[CIBLE].to_numpy(),
                                           cat_features=nominales)}
        self.modele = cb.CatBoostClassifier(**params)
        self.modele.fit(cb.Pool(x, y, cat_features=nominales), **options)
        self.meilleure_iteration = (self.modele.get_best_iteration() + 1
                                    if validation is not None else n_arbres)

    def predict_score(self, df):
        return self.modele.predict_proba(self._x(df))[:, 1]


# --------------------------------------------------------------------------
# Validation croisée
# --------------------------------------------------------------------------
def validation_croisee(df, fabriquer):
    """Prédictions hors pli et mesures par pli.

    Args:
        df: apprentissage (colonne fold).
        fabriquer: fonction sans argument qui renvoie un modèle non ajusté
            (méthodes fit et predict_score).

    Returns:
        (scores hors pli alignés sur df, tableau des mesures par pli).
    """
    hors_pli = np.full(len(df), np.nan)
    lignes = []
    for pli in range(N_PLIS):
        app = (df["fold"] != pli).to_numpy()
        modele = fabriquer().fit(df[app])
        score = modele.predict_score(df[~app])
        hors_pli[~app] = score
        y = df.loc[~app, CIBLE].to_numpy()
        lignes.append({"pli": pli, "average precision":
                       average_precision(y, score),
                       **{f"{k} à 5 %": v for k, v in
                          mesures_alerte(y, score).items()}})
    return hors_pli, pd.DataFrame(lignes).set_index("pli")


def resumer(par_pli):
    """Moyenne et écart-type des mesures par pli."""
    return {"AP moyenne": par_pli["average precision"].mean(),
            "AP écart-type": par_pli["average precision"].std(ddof=0),
            "rappel à 5 % moyen": par_pli["rappel à 5 %"].mean(),
            "rappel à 5 % écart-type": par_pli["rappel à 5 %"].std(ddof=0)}


# --------------------------------------------------------------------------
# Réglages
# --------------------------------------------------------------------------
GRILLE_C = list(np.logspace(-3, 2, 11))
POIDS_CLASSES = [None, "balanced"]


def regler_logistique(df, variables, references, interaction=False):
    """Grille C × class_weight ; critère : AP moyenne sur les 5 plis."""
    lignes = []
    for poids in POIDS_CLASSES:
        for C in GRILLE_C:
            _, par_pli = validation_croisee(df, lambda: ModeleLogistique(
                variables, references, C, poids, interaction))
            lignes.append({"C": C, "class_weight": poids or "None",
                           **resumer(par_pli)})
    return pd.DataFrame(lignes)


def proposer_parametres(essai, nom):
    """Espace de recherche d'Optuna ; le poids de la classe positive (de 1
    à 16) est un hyperparamètre (D10)."""
    poids = essai.suggest_float("poids_positif", 1.0, 16.0, log=True)
    if nom == "lightgbm":
        return {
            "learning_rate": essai.suggest_float("learning_rate", 0.005,
                                                 0.2, log=True),
            "num_leaves": essai.suggest_int("num_leaves", 4, 64, log=True),
            "min_child_samples": essai.suggest_int("min_child_samples", 5,
                                                   300, log=True),
            "subsample": essai.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": essai.suggest_float("colsample_bytree", 0.3,
                                                    1.0),
            "reg_lambda": essai.suggest_float("reg_lambda", 1e-3, 30.0,
                                              log=True),
            "poids_positif": poids}
    return {
        "learning_rate": essai.suggest_float("learning_rate", 0.01, 0.3,
                                             log=True),
        "depth": essai.suggest_int("depth", 3, 8),
        "l2_leaf_reg": essai.suggest_float("l2_leaf_reg", 1.0, 30.0,
                                           log=True),
        "random_strength": essai.suggest_float("random_strength", 0.1, 10.0,
                                               log=True),
        "bagging_temperature": essai.suggest_float("bagging_temperature",
                                                   0.0, 1.0),
        "poids_positif": poids}


def regler_boosting(df, nom, version, colonnes, n_essais=N_ESSAIS):
    """Recherche Optuna, enregistrée dans models/optuna_fraude.db.

    Critère : AP moyenne sur les 5 plis, avec arrêt précoce sur le pli de
    validation (AP). La recherche reprend où elle s'est arrêtée.
    """
    import optuna

    MODELS_DIR.mkdir(exist_ok=True)
    etude = optuna.create_study(
        study_name=f"fraude_{nom}_{version}",
        storage=f"sqlite:///{BASE_OPTUNA}", load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5,
                                           n_warmup_steps=1))

    def objectif(essai):
        params = proposer_parametres(essai, nom)
        aps, iterations = [], []
        for pli in range(N_PLIS):
            app, val = df[df["fold"] != pli], df[df["fold"] == pli]
            modele = ModeleBoosting(nom, params, colonnes).fit(
                app, validation=val)
            aps.append(average_precision(val[CIBLE],
                                         modele.predict_score(val)))
            iterations.append(int(modele.meilleure_iteration))
            essai.report(float(np.mean(aps)), pli)
            if essai.should_prune():
                raise optuna.TrialPruned()
        essai.set_user_attr("iterations", iterations)
        essai.set_user_attr("aps", aps)
        return float(np.mean(aps))

    etats = (optuna.trial.TrialState.COMPLETE,
             optuna.trial.TrialState.PRUNED)
    restants = n_essais - sum(e.state in etats for e in etude.trials)
    if restants > 0:
        etude.optimize(objectif, n_trials=restants)
    return etude


def choix_boosting(etude):
    """Hyperparamètres du meilleur essai ; nombre d'arbres = moyenne des
    meilleures itérations de ses 5 plis (arrondie, au moins 1)."""
    import optuna

    meilleur = etude.best_trial
    etats = optuna.trial.TrialState
    duree = sum((e.datetime_complete - e.datetime_start).total_seconds()
                for e in etude.trials
                if e.datetime_complete and e.datetime_start)
    return {"params": meilleur.params,
            "n_arbres": max(1, int(round(np.mean(
                meilleur.user_attrs["iterations"])))),
            "ap_reglage": meilleur.value,
            "iterations_par_pli": meilleur.user_attrs["iterations"],
            "meilleur_essai": meilleur.number,
            "essais_complets": sum(e.state == etats.COMPLETE
                                   for e in etude.trials),
            "essais_elagues": sum(e.state == etats.PRUNED
                                  for e in etude.trials),
            "duree_reglage_min": round(duree / 60, 1)}


def main_reglage():
    """Règle B1 et B2 dans les deux versions (listes complètes)."""
    df, variables = charger_apprentissage()
    choix = {}
    if FICHIER_HYPERPARAMETRES.exists():
        choix = json.loads(FICHIER_HYPERPARAMETRES.read_text("utf-8"))
    for version in VERSIONS:
        colonnes = liste(variables, version, "boosting")
        for nom in ("lightgbm", "catboost"):
            print(f"Réglage de {nom}, version {version}...", flush=True)
            etude = regler_boosting(df, nom, version, colonnes)
            choix[f"{nom}_{version}"] = choix_boosting(etude)
            FICHIER_HYPERPARAMETRES.write_text(
                json.dumps(choix, ensure_ascii=False, indent=2), "utf-8")
            print(f"  AP {choix[f'{nom}_{version}']['ap_reglage']:.4f}, "
                  f"{choix[f'{nom}_{version}']['n_arbres']} arbres",
                  flush=True)


# --------------------------------------------------------------------------
# Variables candidates (R4)
# --------------------------------------------------------------------------
def selectionner_candidates(df, liste_complete, fabriquer):
    """Sélection séquentielle des variables candidates.

    Les candidates sont examinées dans l'ordre de CANDIDATES. Pour chacune,
    la liste courante est comparée par validation croisée à la même liste
    sans la candidate. La candidate est gardée si elle améliore l'AP en
    moyenne ET sur au moins PLIS_MIN_CANDIDATE plis sur 5 ; sinon elle est
    retirée de la liste courante avant d'examiner la suivante (ainsi, deux
    candidates redondantes, D21, ne sont pas retirées ensemble).

    Args:
        fabriquer: fonction (liste de variables) -> modèle non ajusté.

    Returns:
        (liste retenue, tableau des comparaisons).
    """
    courante = list(liste_complete)
    lignes = []
    for candidate in CANDIDATES:
        if candidate not in courante:
            continue
        sans = [v for v in courante if v != candidate]
        _, avec_pli = validation_croisee(df, lambda: fabriquer(courante))
        _, sans_pli = validation_croisee(df, lambda: fabriquer(sans))
        ecarts = (avec_pli["average precision"]
                  - sans_pli["average precision"])
        gardee = bool(ecarts.mean() > 0
                      and (ecarts > 0).sum() >= PLIS_MIN_CANDIDATE)
        lignes.append({"candidate": candidate,
                       "AP avec": avec_pli["average precision"].mean(),
                       "AP sans": sans_pli["average precision"].mean(),
                       "gain d'AP (avec - sans)": ecarts.mean(),
                       "plis améliorés": int((ecarts > 0).sum()),
                       "rappel à 5 % avec": avec_pli["rappel à 5 %"].mean(),
                       "rappel à 5 % sans": sans_pli["rappel à 5 %"].mean(),
                       "gardée": gardee,
                       "substitut possible (D29)": candidate
                       in CANDIDATES_D29})
        if not gardee:
            courante = sans
    return courante, pd.DataFrame(lignes)


# --------------------------------------------------------------------------
# Calibration (P2)
# --------------------------------------------------------------------------
class Calibrateur:
    """Calibration des probabilités : isotonique ou Platt (logistique sur le
    logit du score)."""

    def __init__(self, methode):
        self.methode = methode

    @staticmethod
    def _logit(p):
        p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def fit(self, score, y):
        if self.methode == "isotonique":
            self.modele = IsotonicRegression(y_min=0, y_max=1,
                                             out_of_bounds="clip")
            self.modele.fit(np.asarray(score, dtype=float), y)
        else:
            self.modele = LogisticRegression(C=1e6, max_iter=1000)
            self.modele.fit(self._logit(score), y)
        return self

    def predict(self, score):
        if self.methode == "isotonique":
            return self.modele.predict(np.asarray(score, dtype=float))
        return self.modele.predict_proba(self._logit(score))[:, 1]


def calibrer(df, hors_pli):
    """Calibration croisée sur les prédictions hors pli.

    Pour chaque pli, le calibrateur est appris sur les prédictions hors pli
    des quatre autres plis, puis appliqué au pli : le score de Brier après
    calibration n'est donc pas optimiste. La méthode isotonique est retenue,
    sauf si elle est instable, c'est-à-dire si son Brier croisé est moins bon
    que celui de Platt.

    Returns:
        (méthode retenue, tableau des scores de Brier, calibrateur final
        appris sur toutes les prédictions hors pli).
    """
    y = df[CIBLE].to_numpy()
    plis = df["fold"].to_numpy()
    calibrees = {m: np.empty(len(df)) for m in ("isotonique", "Platt")}
    for methode in calibrees:
        for pli in range(N_PLIS):
            app = plis != pli
            cal = Calibrateur(methode).fit(hors_pli[app], y[app])
            calibrees[methode][~app] = cal.predict(hors_pli[~app])
    briers = {"Brier avant calibration": brier(y, hors_pli),
              "Brier isotonique (croisé)": brier(y, calibrees["isotonique"]),
              "Brier Platt (croisé)": brier(y, calibrees["Platt"])}
    methode = ("isotonique" if briers["Brier isotonique (croisé)"]
               <= briers["Brier Platt (croisé)"] else "Platt")
    briers["méthode retenue"] = methode
    briers["Brier après calibration"] = briers[
        "Brier isotonique (croisé)" if methode == "isotonique"
        else "Brier Platt (croisé)"]
    return methode, briers, Calibrateur(methode).fit(hors_pli, y)


def ic_odds_ratios(df, fabriquer, n_tirages=300, seed=SEED):
    """Odds ratios d'un modèle logistique et intervalles bootstrap à 95 %
    (rééchantillonnage stratifié de l'apprentissage, même régularisation).
    """
    rng = np.random.default_rng(seed)
    y = df[CIBLE].to_numpy()
    positifs, negatifs = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    modele = fabriquer().fit(df)
    tirages = []
    for _ in range(n_tirages):
        indices = np.concatenate([
            rng.choice(positifs, len(positifs)),
            rng.choice(negatifs, len(negatifs))])
        m = fabriquer().fit(df.iloc[indices])
        tirages.append(m.coefficients.reindex(modele.coefficients.index))
    tirages = pd.DataFrame(tirages)
    return pd.DataFrame({
        "coefficient": modele.coefficients,
        "odds ratio": np.exp(modele.coefficients),
        "IC 95 % bas": np.exp(tirages.quantile(0.025)),
        "IC 95 % haut": np.exp(tirages.quantile(0.975))})


if __name__ == "__main__":
    if sys.argv[1:] == ["reglage"]:
        main_reglage()
    else:
        print(__doc__)
