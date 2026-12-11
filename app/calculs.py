"""Calculs de l'application, sans Streamlit (testables).

Toutes les transformations passent par src/ et par les règles
enregistrées (freq_variables.json, choix_figes_*.json) : aucune règle
d'encodage n'est recodée ici. Les modèles et les données sont lus, jamais
modifiés.
"""

import json
import math

import joblib
import numpy as np
import pandas as pd

from app import libelles as lb
from src import evaluation_fraude as evf
from src import evaluation_frequence as ev
from src import explications as ex
from src import interpretabilite as it
from src import modeles_fraude as mfr
from src import modeles_frequence as mf
from src import prepare_frequence as pf
from src.config import PROCESSED_DIR, PROJECT_ROOT

TABLES = PROJECT_ROOT / "reports" / "tables"
# Fréquence de référence du portefeuille (D9), définie par la préparation.
FREQUENCE_PORTEFEUILLE = pf.FREQUENCE_ATTENDUE

COLONNES_GLM = ["IDpol", "Exposure", "DrivAge", "BonusMalus", "VehAge",
                "VehPower", "Density", "DrivAge_cl", "BonusMalus_cl",
                "VehAge_cl", "VehPower_cl", "DrivAge_large",
                "BonusMalus_large", "log_Density", "Region_grp",
                "VehBrand_grp", "VehGas"]
COLONNES_BOOST = ["IDpol", "DrivAge", "BonusMalus", "VehAge", "VehPower",
                  "Density", "Region_grp", "VehBrand_grp", "VehGas"]
SAISIE = ["DrivAge", "BonusMalus", "VehPower", "VehAge", "VehGas",
          "VehBrand", "Region", "Density"]


# --------------------------------------------------------------------------
# Tarification
# --------------------------------------------------------------------------
def charger_tarif_test():
    """Test préparé (colonnes utiles seulement), avec BM_hors_grille."""
    glm = pd.read_parquet(PROCESSED_DIR / "freq_glm_test.parquet",
                          columns=COLONNES_GLM)
    boost = pd.read_parquet(PROCESSED_DIR / "freq_boost_test.parquet",
                            columns=COLONNES_BOOST)
    assert glm["IDpol"].equals(boost["IDpol"])
    return mf.ajouter_bm_hors_grille(glm), mf.ajouter_bm_hors_grille(boost)


def charger_modeles_tarif():
    return (joblib.load(mf.MODELS_DIR / "freq_M2.joblib"),
            joblib.load(mf.MODELS_DIR / "freq_M3.joblib"))


def variables_tarif():
    return json.loads((PROCESSED_DIR / "freq_variables.json")
                      .read_text("utf-8"))


def modalites_saisie(variables, glm_reference):
    """Modalités d'origine proposées à la saisie (Region, VehBrand) :
    reconstituées à partir des règles enregistrées et des catégories."""
    regles = pf.regles_enregistrees(variables, glm_reference)
    return {v: sorted(regles["regroupements"][v],
                      key=lambda m: (len(m), m))
            for v in ("Region", "VehBrand")}


def encoder_saisie(brut, variables, glm_reference, boost_reference):
    """Contrat saisi -> versions GLM et boosting (src.prepare_frequence),
    avec BM_hors_grille (src.modeles_frequence)."""
    glm, boost = pf.encoder_contrats(brut, variables, glm_reference,
                                     boost_reference)
    return mf.ajouter_bm_hors_grille(glm), mf.ajouter_bm_hors_grille(boost)


def predire_tarif(m2, m3, glm, boost):
    """Fréquences annuelles M2 et M3 (exposition d'un an)."""
    return (np.asarray(m2.predict_frequence(glm), dtype=float),
            np.asarray(m3.predict_frequence(boost), dtype=float))


def decomposition_m2(m2, ligne_glm):
    """Fréquence de référence × relativités exp(β) : tableau terme,
    relativité ; le produit redonne la prédiction de M2."""
    table = it.decomposition_glm(m2, ligne_glm).rename(
        columns={"log": "log_relativite", "relativité": "relativite"})
    return table


def dispersion_m2():
    """φ de Pearson de M2 (quasi-Poisson), enregistré avec les choix
    figés de l'étape O1."""
    return json.loads((mf.MODELS_DIR / "choix_figes_frequence.json")
                      .read_text("utf-8"))["dispersion_pearson_M2"]


def intervalle_m2(m2, glm, phi):
    """Intervalle à 95 % de la fréquence moyenne M2 (méthode delta,
    covariance quasi-Poisson ; src.modeles_frequence)."""
    bas, haut = m2.intervalle_frequence(glm, phi=phi)
    return float(bas[0]), float(haut[0])


def references_tarif():
    """Référence d'apprentissage de M2 (moyennes des colonnes de la
    matrice ; base = moyenne du prédicteur linéaire)."""
    m2, _ = charger_modeles_tarif()
    return ex.reference_m2(m2, ex.charger_train_m2())


def explications_tarif(m2, m3, glm, boost, reference):
    """Explications de M2 (SHAP linéaires) et M3 (TreeSHAP) d'un contrat,
    alignées : une ligne par variable d'origine, ordre de |φ| de M2.

    Returns:
        (base M2, base M3, tableau libellé / code / M2 / M3).
    """
    base2, phi2, _ = ex.shap_m2(m2, glm, reference)
    base3, phi3 = ex.shap_m3(m3, boost)
    table = ex.aligner(phi2, phi3).rename(
        columns={"retenu": "M2", "challenger": "M3"})
    ligne_glm, ligne_boost = glm.iloc[0], boost.iloc[0]
    table.insert(0, "code", table.index)
    table.insert(0, "libellé", [lb.facteur(v, lb.valeur_tarif(
        v, ligne_glm, ligne_boost)) for v in table.index])
    return base2, base3, table.reset_index(drop=True)


def divergence(p2, p3, seuil=0.30):
    """Vrai si M2 et M3 diffèrent de plus de 30 % pour un contrat."""
    return abs(p3 / p2 - 1) > seuil


def profil_reference(m2):
    """Modalités de référence de M2 (profil de référence), en clair."""
    lignes = []
    for variable in m2.variables:
        origine = ex.ORIGINE_TARIF[variable]
        if variable == "log_Density":
            lignes.append(f"{lb.libelle(origine)} : 1 hab./km² (log = 0)")
        elif variable == "BM_hors_grille":
            lignes.append(f"{lb.libelle(origine)} : non")
        else:
            lignes.append(f"{lb.libelle(origine)} : classe "
                          f"{m2.references[variable]}")
    inter = m2.interaction
    lignes.append("Interaction âge × bonus-malus : âge "
                  f"{inter['reference_age']}"
                  f" ou bonus-malus {inter['reference_bm']}")
    return lignes


def statut_bonus_malus(bm):
    """Position du coefficient sur la grille légale (hypothèse D23)."""
    grille = mf.grille_bonus_malus()
    hors = bool(mf.ajouter_bm_hors_grille(pd.DataFrame(
        {"BonusMalus": [bm]}))["BM_hors_grille"].iloc[0])
    return {"grille": grille, "hors_grille": hors, "malus": bm > 100}


def exemples_tarif(predictions):
    """Les trois contrats d'exemple de l'étape O3 : contrats d'un an de
    risque M3 faible (1er centile), médian et élevé (99e centile)."""
    annuels = predictions[predictions["Exposure"] >= 1]
    exemples = {}
    for libelle, quantile in (("faible", 0.01), ("médian", 0.50),
                              ("élevé", 0.99)):
        cible = np.quantile(annuels["freq_M3"], quantile)
        position = np.argmin(np.abs(annuels["freq_M3"].to_numpy() - cible))
        exemples[libelle] = int(annuels["IDpol"].iloc[position])
    return exemples


def courbes_lorenz(predictions):
    """Courbes de Lorenz (M0, M2, M3) depuis les prédictions du test."""
    lignes = []
    for code, nom in (("M0", "M0 modèle nul"), ("M2", "M2 GLM (retenu)"),
                      ("M3", "M3 LightGBM (challenger)")):
        x, y = ev.courbe_lorenz(predictions[f"freq_{code}"],
                                predictions["Exposure"],
                                predictions["ClaimNb"])
        pas = max(1, len(x) // 400)
        lignes.append(pd.DataFrame({"exposition": x[::pas],
                                    "sinistres": y[::pas],
                                    "modèle": nom}))
    return pd.concat(lignes, ignore_index=True)


def ecart_lorenz(predictions, n=401):
    """Écart des courbes de Lorenz M3 − M2 sur une grille commune de part
    d'exposition (interpolation linéaire)."""
    grille = np.linspace(0, 1, n)
    courbes = {}
    for code in ("M2", "M3"):
        x, y = ev.courbe_lorenz(predictions[f"freq_{code}"],
                                predictions["Exposure"],
                                predictions["ClaimNb"])
        courbes[code] = np.interp(grille, x, y)
    return pd.DataFrame({"exposition": grille,
                         "écart": courbes["M3"] - courbes["M2"]})


# --------------------------------------------------------------------------
# Fraude
# --------------------------------------------------------------------------
NOMS_FRAUDE = {"R1": "R1 règles", "L1": "L1 logistique",
               "B1": "B1 LightGBM"}


def charger_fraude_test():
    """Test de fraud_oracle, et classe d'âge lue dans fraude_equite pour
    l'avertissement D39-B seulement (jamais pour le score)."""
    test = pd.read_parquet(PROCESSED_DIR / "fraude_test.parquet")
    age = pd.read_parquet(PROCESSED_DIR / "fraude_equite.parquet",
                          columns=["id_ligne", "AgeClasse"])
    age_inconnu = test[["id_ligne"]].merge(age, on="id_ligne", how="left")[
        "AgeClasse"].astype(str).eq("inconnu").to_numpy()
    return test, pd.Series(age_inconnu, index=test["id_ligne"])


def charger_modeles_fraude():
    """L1 et B1 des deux versions, calibrateurs, règles R1 principales."""
    modeles = {(code, version): joblib.load(
        mfr.MODELS_DIR / f"fraude_{code}_{version}.joblib")
        for code in ("L1", "B1") for version in mfr.VERSIONS}
    calibrateurs = joblib.load(mfr.MODELS_DIR / "fraude_calibrateurs.joblib")
    regles = joblib.load(mfr.MODELS_DIR / "fraude_R1_principale.joblib")
    return modeles, calibrateurs, regles


def scores_fraude(modeles, calibrateurs, test, version):
    """Scores bruts et probabilités calibrées de L1 et B1 pour une
    version (calibrateurs appris sur les prédictions hors pli, P2)."""
    resultat = {}
    for code in ("L1", "B1"):
        score = np.asarray(modeles[(code, version)].predict_score(test))
        calibrateur = calibrateurs[(NOMS_FRAUDE[code], version)]
        resultat[code] = {"score": score,
                          "proba": np.asarray(calibrateur.predict(score))}
    return resultat


def seuils_fraude():
    """Seuils de 5 % : 95e centile des scores hors pli de l'apprentissage
    (src.exporter_resultats), pas du test."""
    return json.loads((TABLES / "seuils_fraude.json").read_text("utf-8"))


def references_fraude(version):
    """Référence d'apprentissage de L1 (base = moyenne du log de la cote
    sur l'apprentissage)."""
    modeles, _, _ = charger_modeles_fraude()
    train = pd.read_parquet(PROCESSED_DIR / "fraude_train.parquet")
    return ex.reference_l1(modeles[("L1", version)], train)


def explications_fraude(l1, b1, ligne, reference):
    """Explications de L1 (SHAP linéaires) et B1 (TreeSHAP) d'une
    déclaration, alignées (ordre de |φ| de L1).

    Returns:
        (base L1, base B1, tableau libellé / code / L1 / B1).
    """
    base1, phi1, _ = ex.shap_l1(l1, ligne, reference)
    baseb, phib = ex.shap_b1(b1, ligne)
    phib = phib.groupby(ex.origine_fraude).sum()
    table = ex.aligner(phi1, phib).rename(
        columns={"retenu": "L1", "challenger": "B1"})
    declaration = ligne.iloc[0]
    table.insert(0, "code", table.index)
    table.insert(0, "libellé", [lb.facteur(v, lb.valeur_fraude(
        v, declaration)) for v in table.index])
    return base1, baseb, table.reset_index(drop=True)


def regles_declenchees(regles, ligne):
    """Règles d'expert R1 (version principale), énoncées avec les
    libellés, et celles que vérifie la déclaration."""
    texte = regles.texte()
    texte["énoncé"] = [
        "SI " + " ET ".join(lb.condition(v, m)
                            for v, m in sorted(r["conditions"]))
        + " ALORS suspect" for r in regles.regles_]
    actives = regles.appartenance(ligne)[0]
    return texte[actives].reset_index(drop=True), texte


def courbe_cout(y, probabilite, N, n_points=120):
    """Coût total relatif selon le seuil t (règle « enquêter si p > t »),
    rapporté à la meilleure stratégie simple ; le point t = 1/N est la
    règle de P2 (evaluation_fraude.seuil_par_cout)."""
    y = np.asarray(y)
    p = np.asarray(probabilite)
    fraudes, n = int(y.sum()), len(y)
    reference = min(N * fraudes, n)
    seuils = np.unique(np.concatenate([
        np.linspace(0, min(0.5, float(p.max()) + 0.02), n_points), [1 / N]]))
    couts = [((p > t).sum() + N * (fraudes - y[p > t].sum())) / reference
             for t in seuils]
    return pd.DataFrame({"seuil": seuils, "coût relatif": couts})


def resultat_cout(y, probabilite, N):
    """Ligne de evaluation_fraude.seuil_par_cout pour un N."""
    return evf.seuil_par_cout(y, probabilite, [N]).iloc[0]


def fraudes_trouvees_5pct(predictions):
    """Fraudes trouvées en inspectant 5 % du test (R1, L1, B1, version
    principale), depuis les scores enregistrés."""
    y = predictions[mfr.CIBLE].to_numpy()
    n_alertes = math.ceil(0.05 * len(y))
    return {code: int(round(mfr.mesures_alerte(
        y, predictions[f"score_{code}_principale"])["rappel"] * y.sum()))
        for code in ("B1", "L1", "R1")}, n_alertes, int(y.sum())


def courbes_pr(predictions):
    """Courbes précision-rappel (R1, L1, B1, version principale)."""
    y = predictions[mfr.CIBLE].to_numpy()
    lignes = []
    for code in ("R1", "L1", "B1"):
        rappel, precision = evf.courbe_pr(
            y, predictions[f"score_{code}_principale"])
        pas = max(1, len(rappel) // 400)
        lignes.append(pd.DataFrame({"rappel": rappel[::pas],
                                    "précision": precision[::pas],
                                    "modèle": NOMS_FRAUDE[code]}))
    return pd.concat(lignes, ignore_index=True)


# --------------------------------------------------------------------------
# Tableaux de résultats (reports/tables, exportés depuis les notebooks)
# --------------------------------------------------------------------------
def tableau(nom):
    """Tableau exporté par src.exporter_resultats (reports/tables)."""
    return pd.read_csv(TABLES / f"{nom}.csv")
