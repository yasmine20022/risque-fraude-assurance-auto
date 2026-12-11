"""Préparation de fraud_oracle pour la détection de la fraude.

Commande (depuis la racine du projet) : python -m src.prepare_fraude

Chaque traitement cite la décision du journal qu'il applique
(reports/conclusion_fraud_oracle.md, mis à jour par
reports/analyse_complementaire.md). Les règles transversales R1 à R7 sont
rappelées dans reports/preparation.md.

Sorties dans data/processed/ :
- fraude_train.parquet, fraude_test.parquet : découpage principal 80/20 ;
- fraude_temporel_train.parquet, fraude_temporel_test.parquet :
  apprentissage 1994-1995, test 1996 ;
- fraude_equite.parquet : variables protégées, à part (D27, D28) ;
- fraude_variables.json : listes principale, secondaire et candidates.
"""

import os

# Un seul fil de calcul pour numpy : limite la mémoire réservée au démarrage.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import (  # noqa: E402
    StratifiedKFold,
    train_test_split,
)

from src.config import SEED  # noqa: E402
from src.data_loader import load_fraud  # noqa: E402
from src.eda_utils import MOIS, JOURS, ORDRES_FRAUDE  # noqa: E402
from src.preparation_utils import (  # noqa: E402
    appliquer_regroupement,
    apprendre_fusion_ordinale,
    apprendre_regroupement,
    ecrire_json,
    ecrire_parquet,
)

CIBLE = "FraudFound_P"
EFFECTIF_MIN = 30  # D14 : en dessous, une modalité est rare

# D3 : orthographe des marques.
CORRECTIONS_MARQUES = {"Accura": "Acura", "Mecedes": "Mercedes",
                       "Nisson": "Nissan", "Porche": "Porsche"}

# Classes d'âge pour l'équité (D28), reconstruites à partir de Age (D4).
BORNES_AGE = [15, 25, 30, 35, 40, 50, 65, 90]
LIBELLES_AGE = ["16-25", "26-30", "31-35", "36-40", "41-50", "51-65", "66+"]

# Délais depuis la souscription considérés comme « récents » (D24).
ACCIDENT_RECENT = {"1 to 7", "8 to 15", "15 to 30"}
DECLARATION_RECENTE = {"8 to 15", "15 to 30"}

# Variables qualitatives, après les transformations.
ORDONNEES = ["VehiclePrice", "AgeOfVehicle", "PastNumberOfClaims",
             "NumberOfCars"]  # D8 : tranches, ordre explicite
NOMINALES = ["Make", "BasePolicy", "CategorieContrat", "MaritalStatus",
             "AccidentArea", "Fault", "Month", "DayOfWeek",
             "DayOfWeekClaimed"]
ORDRE_NATUREL = {"Month": MOIS, "DayOfWeek": JOURS,
                 "DayOfWeekClaimed": JOURS}

# Listes de variables (P1). Les quatre variables de disponibilité incertaine
# (D31) ne figurent que dans la liste secondaire.
INCERTAINES_D31 = ["Fault", "rapport_police", "temoin_present",
                   "DriverRating"]
COMMUNES = [
    "Make", "BasePolicy", "CategorieContrat", "VehiclePrice", "AgeOfVehicle",
    "MaritalStatus", "PastNumberOfClaims", "NumberOfCars", "AccidentArea",
    "Month", "WeekOfMonth", "DayOfWeek", "DayOfWeekClaimed",
    "WeekOfMonthClaimed", "DelaiDeclaration", "delai_souscription_inconnu",
    "agent_interne", "franchise_differente_400", "franchise_500",
    "demenagement_2_3_ans",
]
# Variables candidates (R4) : départagées plus tard par validation croisée
# sur l'apprentissage, jamais sur le test.
CANDIDATES = {
    "CategorieContrat": "D19 : gardée seulement si elle améliore le modèle",
    "franchise_500": "D21 : un seul des deux indicateurs peut suffire",
    "demenagement_2_3_ans": "D21 : un seul des deux indicateurs peut suffire",
    "AgeOfVehicle": "D29 : liée à l'âge et au sexe, gain net à démontrer",
    "MaritalStatus": "D29 : liée à l'âge et au sexe, gain net à démontrer",
    "VehiclePrice": "D29 : liée au sexe, gain net à démontrer",
}
# Colonnes de diagnostic ou techniques (R5) : stockées, jamais variables.
DIAGNOSTIC = ["id_ligne", "Year", "fold"]


# --------------------------------------------------------------------------
# B1 à B5 : nettoyage, catégorie, variables écartées, encodage, indicateurs
# --------------------------------------------------------------------------

def nettoyer(brut):
    """B1 à B5 : transformations qui ne dépendent pas des données (R3)."""
    df = brut.copy()
    # Identifiant de ligne, pour relier la table d'équité (B7).
    df["id_ligne"] = np.arange(len(df))

    # D3 : correction de l'orthographe des marques.
    df["Make"] = df["Make"].replace(CORRECTIONS_MARQUES)
    # D1 : Age = 0 devient inconnu, sans imputation.
    df["Age"] = df["Age"].replace(0, np.nan)
    # D2 : jour et mois de déclaration codés « 0 » deviennent manquants.
    for colonne in ("DayOfWeekClaimed", "MonthClaimed"):
        df[colonne] = df[colonne].replace("0", np.nan)

    # D5 (mise à jour) : catégorie du véhicule extraite de PolicyType ;
    # PolicyType et VehicleCategory sont ensuite écartées.
    df["CategorieContrat"] = df["PolicyType"].str.split(" - ").str[0]

    # D17, D23 : délai de déclaration en mois = (mois de déclaration - mois
    # de l'accident) modulo 12. Limite : un délai de 12 mois ou plus n'est
    # pas distinguable d'un délai plus court (l'année n'est pas connue pour
    # les deux dates).
    numero = {mois: i for i, mois in enumerate(MOIS)}
    df["DelaiDeclaration"] = ((df["MonthClaimed"].map(numero)
                               - df["Month"].map(numero)) % 12)

    # D24 : indicateur unique « souscription récente » (30 jours ou moins).
    # « none » = valeur inconnue (réponse du 17/11/2026) : l'indicateur vaut
    # NaN et delai_souscription_inconnu le signale.
    inconnu = ((df["Days_Policy_Accident"] == "none")
               | (df["Days_Policy_Claim"] == "none"))
    recente = (df["Days_Policy_Accident"].isin(ACCIDENT_RECENT)
               | df["Days_Policy_Claim"].isin(DECLARATION_RECENTE))
    df["delai_souscription_inconnu"] = inconnu.astype(int)
    df["souscription_recente"] = recente.astype(float).where(~inconnu)
    # Version régression logistique : NaN -> 0 ; l'information « inconnu »
    # est portée par delai_souscription_inconnu.
    df["souscription_recente_lr"] = df["souscription_recente"].fillna(0)

    # D13 : indicateurs binaires pour les variables quasi constantes.
    df["agent_interne"] = (df["AgentType"] == "Internal").astype(int)
    df["rapport_police"] = (df["PoliceReportFiled"] == "Yes").astype(int)
    df["temoin_present"] = (df["WitnessPresent"] == "Yes").astype(int)
    df["franchise_differente_400"] = (df["Deductible"] != 400).astype(int)
    # D13, D21 : franchise de 500 et déménagement de 2-3 ans ; les deux sont
    # créés, le choix se fera par validation croisée (R4).
    df["franchise_500"] = (df["Deductible"] == 500).astype(int)
    df["demenagement_2_3_ans"] = (
        df["AddressChange_Claim"] == "2 to 3 years").astype(int)

    # B3 et variables remplacées par une transformation :
    # D6 PolicyNumber, D7 RepNumber, D4 AgeOfPolicyHolder,
    # D30 NumberOfSuppliments, D5 PolicyType et VehicleCategory,
    # D23 MonthClaimed, D24 Days_Policy_Accident et Days_Policy_Claim,
    # D13 AgentType, PoliceReportFiled, WitnessPresent, Deductible et
    # AddressChange_Claim (remplacées par leurs indicateurs).
    ecartees = ["PolicyNumber", "RepNumber", "AgeOfPolicyHolder",
                "NumberOfSuppliments", "PolicyType", "VehicleCategory",
                "MonthClaimed", "Days_Policy_Accident", "Days_Policy_Claim",
                "AgentType", "PoliceReportFiled", "WitnessPresent",
                "Deductible", "AddressChange_Claim"]
    return df.drop(columns=ecartees)


def table_equite(df):
    """B7 (D27, D28) : variables protégées, dans une table séparée."""
    equite = df[["id_ligne", "Sex", "Age"]].copy()
    # D1 : l'âge inconnu forme sa propre classe, sans imputation.
    equite["AgeClasse"] = (pd.cut(equite["Age"], BORNES_AGE,
                                  labels=LIBELLES_AGE, ordered=True)
                           .cat.add_categories("inconnu")
                           .fillna("inconnu"))
    return equite


# --------------------------------------------------------------------------
# B6 : modalités rares, apprises sur l'apprentissage de chaque découpage
# --------------------------------------------------------------------------

def apprendre_rares(train):
    """D14 (précisée) : regroupements appris sur l'apprentissage (R3).

    Les variables nominales rares sont réunies en « autre » ; les variables
    en tranches sont fusionnées avec leur voisine pour garder l'ordre (D8).
    Les indicateurs binaires de D13 ne sont pas concernés.
    """
    regles = {"nominales": {}, "ordonnees": {}}
    for variable in NOMINALES:
        regles["nominales"][variable] = apprendre_regroupement(
            train[variable].dropna(), EFFECTIF_MIN, nom_autres="autre")
    for variable in ORDONNEES:
        regles["ordonnees"][variable] = apprendre_fusion_ordinale(
            train[variable], ORDRES_FRAUDE[variable], EFFECTIF_MIN)
    return regles


def appliquer_rares(df, regles):
    """Applique les regroupements et fixe les types (catégories)."""
    df = df.copy()
    for variable, correspondance in regles["nominales"].items():
        valeurs = appliquer_regroupement(df[variable], correspondance)
        ordre = ORDRE_NATUREL.get(variable)
        modalites = list(dict.fromkeys(correspondance.values()))
        if ordre is not None:
            modalites = [m for m in ordre if m in modalites] + [
                m for m in modalites if m not in ordre]
        df[variable] = pd.Categorical(valeurs, categories=modalites)
    for variable, (correspondance, ordre) in regles["ordonnees"].items():
        df[variable] = pd.Categorical(df[variable].map(correspondance),
                                      categories=ordre, ordered=True)
    return df


def references(train):
    """Modalité de référence : la plus fréquente dans l'apprentissage (R3)."""
    return {v: str(train[v].value_counts().idxmax())
            for v in NOMINALES + ORDONNEES}


def preparer_decoupage(train, test):
    """Applique R3 à un découpage : règles apprises sur train seul."""
    regles = apprendre_rares(train)
    return (appliquer_rares(train, regles), appliquer_rares(test, regles),
            regles)


def decrire_regles(regles):
    """Version lisible des regroupements, pour le fichier JSON."""
    return {
        "nominales": {v: {k: m for k, m in c.items() if k != m}
                      for v, c in regles["nominales"].items()},
        "ordonnees": {v: {k: m for k, m in c.items() if k != m}
                      for v, (c, _) in regles["ordonnees"].items()},
    }


# --------------------------------------------------------------------------
# Programme principal
# --------------------------------------------------------------------------

def main():
    """Relance toute la préparation de fraud_oracle, de zéro (R2)."""
    print("1/4 Chargement et nettoyage (D1 à D5, D13, D17, D23, D24)")
    brut = load_fraud()
    df = nettoyer(brut)
    equite = table_equite(df)
    # D27, D28 : Sex et Age ne restent pas dans la table de détection.
    df = df.drop(columns=["Sex", "Age"])

    print("2/4 Découpage principal 80/20 stratifié (D10) et plis")
    index_app, index_test = train_test_split(
        np.arange(len(df)), test_size=0.2, stratify=df[CIBLE],
        random_state=SEED)
    train, test = df.iloc[index_app].copy(), df.iloc[index_test].copy()
    train["fold"] = -1
    plis = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for pli, (_, index_pli) in enumerate(plis.split(train, train[CIBLE])):
        train.iloc[index_pli, train.columns.get_loc("fold")] = pli
    test["fold"] = -1
    train, test, regles = preparer_decoupage(train, test)

    print("3/4 Découpage temporel : 1994-1995 / 1996 (D11)")
    temporel_train = df[df["Year"] <= 1995].copy()
    temporel_test = df[df["Year"] == 1996].copy()
    temporel_train["fold"] = -1
    temporel_test["fold"] = -1
    temporel_train, temporel_test, regles_temporel = preparer_decoupage(
        temporel_train, temporel_test)

    print("4/4 Écriture dans data/processed/")
    ecrire_parquet(train, "fraude_train.parquet")
    ecrire_parquet(test, "fraude_test.parquet")
    ecrire_parquet(temporel_train, "fraude_temporel_train.parquet")
    ecrire_parquet(temporel_test, "fraude_temporel_test.parquet")
    ecrire_parquet(equite, "fraude_equite.parquet")

    principale = COMMUNES
    secondaire = COMMUNES + INCERTAINES_D31

    def par_famille(liste):
        """Même information, encodage propre à chaque famille (R6)."""
        return {"logistique": liste + ["souscription_recente_lr"],
                "boosting": liste + ["souscription_recente"]}

    variables = {
        "cible": CIBLE,
        "listes_P1": {
            "principale": par_famille(principale),
            "secondaire_borne_haute": par_famille(secondaire),
        },
        "candidates_R4": CANDIDATES,
        "categorielles_nominales": NOMINALES,
        "categorielles_ordonnees_D8": ORDONNEES,
        "references_decoupage_principal": references(train),
        "diagnostic_R5": DIAGNOSTIC + ["souscription_recente",
                                       "souscription_recente_lr"],
        "commentaire_diagnostic": (
            "souscription_recente (NaN) et souscription_recente_lr (NaN -> "
            "0) sont deux encodages d'une même variable : chaque famille de "
            "modèles utilise le sien (voir listes_P1)."),
        "exclues_toujours": ["NumberOfSuppliments (D30)", "Sex (D27)",
                             "Age (D28)", "PolicyNumber (D6)",
                             "RepNumber (D7)", "AgeOfPolicyHolder (D4)",
                             "PolicyType et VehicleCategory (D5)",
                             "Year (découpage temporel, D11)"],
        "valeurs_manquantes_attendues": {
            "DayOfWeekClaimed": "1 ligne, date de déclaration codée 0 (D2)",
            "DelaiDeclaration": "même ligne (D2)",
            "souscription_recente": "lignes « none » (version boosting)",
        },
        "regroupements_R3": {
            "principal": decrire_regles(regles),
            "temporel": decrire_regles(regles_temporel),
        },
        "decoupages": {
            "principal_D10": {
                "methode": "train_test_split(test_size=0.2, stratify="
                           f"FraudFound_P, random_state={SEED}) ; plis : "
                           "StratifiedKFold(n_splits=5, shuffle=True, "
                           f"random_state={SEED})",
                "lignes_apprentissage": len(train),
                "lignes_test": len(test),
            },
            "temporel_D11": {
                "methode": "apprentissage Year <= 1995, test Year = 1996",
                "lignes_apprentissage": len(temporel_train),
                "lignes_test": len(temporel_test),
            },
        },
    }
    ecrire_json(variables, "fraude_variables.json")

    for nom, partie in (("apprentissage", train), ("test", test),
                        ("temporel app.", temporel_train),
                        ("temporel test", temporel_test)):
        print(f"  {nom:13} : {len(partie):>6,} lignes, taux de fraude "
              f"{partie[CIBLE].mean():.2%}")
    print("Terminé.")


if __name__ == "__main__":
    main()
