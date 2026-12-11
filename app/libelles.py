"""Table de correspondance unique : nom de code -> libellé affiché.

Toute variable s'affiche « libellé = valeur du client » ; le nom de code
reste disponible en infobulle (`infobulle`). Les modalités d'origine
(anglais) sont suivies de leur traduction.
"""

import re

import pandas as pd

# Variables d'origine (tarification puis fraude) et variables d'audit.
LIBELLES = {
    # freMTPL2
    "DrivAge": "Âge du conducteur",
    "BonusMalus": "Bonus-malus",
    "BM_hors_grille": "Bonus-malus hors grille",
    "VehAge": "Âge du véhicule",
    "VehPower": "Puissance fiscale",
    "Density": "Densité de la commune",
    "Region": "Région",
    "VehBrand": "Marque du véhicule",
    "VehGas": "Carburant",
    "Exposure": "Exposition",
    "ClaimNb": "Nombre de sinistres",
    "IDpol": "Numéro de contrat",
    # fraud_oracle
    "Make": "Marque du véhicule",
    "CategorieContrat": "Catégorie du véhicule",
    "BasePolicy": "Garantie",
    "VehiclePrice": "Prix du véhicule",
    "AgeOfVehicle": "Âge du véhicule",
    "MaritalStatus": "Situation familiale",
    "PastNumberOfClaims": "Sinistres antérieurs",
    "NumberOfCars": "Véhicules assurés",
    "AccidentArea": "Zone de l'accident",
    "Month": "Mois de l'accident",
    "WeekOfMonth": "Semaine de l'accident dans le mois",
    "DayOfWeek": "Jour de l'accident",
    "DayOfWeekClaimed": "Jour de la déclaration",
    "WeekOfMonthClaimed": "Semaine de la déclaration dans le mois",
    "DelaiDeclaration": "Délai de déclaration",
    "delai_souscription_inconnu": "Délai depuis la souscription inconnu",
    "agent_interne": "Souscription par un agent interne",
    "franchise_differente_400": "Franchise différente de 400",
    "franchise_500": "Franchise de 500",
    "demenagement_2_3_ans": "Changement d'adresse 2 à 3 ans avant",
    "souscription_recente": "Souscription récente (30 jours ou moins)",
    "Fault": "Responsabilité",
    "rapport_police": "Rapport de police",
    "temoin_present": "Témoin présent",
    "DriverRating": "Note du conducteur",
    "id_ligne": "Numéro de déclaration",
    # Audit d'équité
    "Sex": "Sexe",
}

# Nom de code complet, pour l'infobulle (colonnes des modèles).
CODES = {
    "DrivAge": "DrivAge (M3) ; DrivAge_cl et DrivAge_large (M2)",
    "BonusMalus": "BonusMalus (M3) ; BonusMalus_cl et BonusMalus_large (M2)",
    "BM_hors_grille": "BM_hors_grille (M2, M3)",
    "VehAge": "VehAge (M3) ; VehAge_cl (M2)",
    "VehPower": "VehPower (M3) ; VehPower_cl (M2)",
    "Density": "Density (M3) ; log_Density (M2)",
    "Region": "Region_grp (M2, M3)",
    "VehBrand": "VehBrand_grp (M2, M3)",
    "VehGas": "VehGas (M2, M3)",
    "souscription_recente": "souscription_recente (B1) ; "
                            "souscription_recente_lr (L1, NaN -> 0)",
}

TRADUCTIONS = {
    "Collision": "collision", "Liability": "responsabilité civile",
    "All Perils": "tous risques", "Urban": "zone urbaine",
    "Rural": "zone rurale", "Policy Holder": "assuré responsable",
    "Third Party": "tiers responsable", "Married": "marié",
    "Single": "célibataire", "Divorced+Widow": "divorcé ou veuf",
    "new": "neuf", "none": "aucun", "more than 7": "plus de 7 ans",
    "less than 20000": "moins de 20 000", "20000 to 29000": "20 000 à 29 000",
    "30000 to 39000": "30 000 à 39 000", "40000 to 59000": "40 000 à 59 000",
    "60000 to 69000": "60 000 à 69 000", "more than 69000": "plus de 69 000",
    "1": "1", "2 to 4": "2 à 4", "more than 4": "plus de 4",
    "1 vehicle": "1 véhicule", "2 vehicles": "2 véhicules",
    "3 to 4": "3 à 4", "5 to 8": "5 à 8", "more than 8": "plus de 8",
    "Jan": "janvier", "Feb": "février", "Mar": "mars", "Apr": "avril",
    "May": "mai", "Jun": "juin", "Jul": "juillet", "Aug": "août",
    "Sep": "septembre", "Oct": "octobre", "Nov": "novembre",
    "Dec": "décembre", "Monday": "lundi", "Tuesday": "mardi",
    "Wednesday": "mercredi", "Thursday": "jeudi", "Friday": "vendredi",
    "Saturday": "samedi", "Sunday": "dimanche", "Regular": "essence",
    "Diesel": "diesel", "Female": "femmes", "Male": "hommes",
    "Sedan": "berline", "Sport": "sport", "Utility": "utilitaire",
}
BINAIRES = {"BM_hors_grille", "delai_souscription_inconnu", "agent_interne",
            "franchise_differente_400", "franchise_500",
            "demenagement_2_3_ans", "souscription_recente", "rapport_police",
            "temoin_present"}

# Noms de code qui ne doivent jamais apparaître à l'écran (test).
CODES_INTERDITS = sorted(
    [c for c in LIBELLES if "_" in c or re.search(r"[a-z][A-Z]", c)]
    + ["DrivAge_cl", "BonusMalus_cl", "VehAge_cl", "VehPower_cl",
       "log_Density", "Region_grp", "VehBrand_grp", "DrivAge_large",
       "BonusMalus_large", "souscription_recente_lr", "FraudFound_P",
       "AgeClasse", "IDpol"])


def libelle(code):
    return LIBELLES.get(code, code)


def infobulle(code):
    """Nom technique d'une variable, pour une infobulle."""
    return f"Nom technique : {CODES.get(code, code)}"


def _nombre(v, decimales=0):
    texte = f"{v:,.{decimales}f}".replace(",", " ").replace(".", ",")
    return texte.replace("-", "−")


def _traduit(valeur):
    """« All Perils (tous risques) » ; une valeur déjà française reste
    telle quelle."""
    texte = str(valeur)
    francais = TRADUCTIONS.get(texte)
    if francais is None or francais == texte:
        return texte
    return f"{texte} ({francais})"


def valeur_tarif(variable, glm, boost):
    """Valeur du contrat pour une variable d'origine (lignes GLM et
    boosting d'un même contrat, en Series)."""
    if variable == "DrivAge":
        return f"{int(boost['DrivAge'])} ans (classe {glm['DrivAge_cl']})"
    if variable == "BonusMalus":
        return f"{int(boost['BonusMalus'])} (classe {glm['BonusMalus_cl']})"
    if variable == "BM_hors_grille":
        return "oui" if int(boost["BM_hors_grille"]) == 1 else "non"
    if variable == "VehAge":
        age = boost["VehAge"]
        texte = "inconnu" if pd.isna(age) else f"{int(age)} ans"
        return f"{texte} (classe {glm['VehAge_cl']})"
    if variable == "VehPower":
        return f"{int(boost['VehPower'])} (classe {glm['VehPower_cl']})"
    if variable == "Density":
        return f"{_nombre(boost['Density'])} hab./km²"
    if variable == "Region":
        return str(boost["Region_grp"])
    if variable == "VehBrand":
        return str(boost["VehBrand_grp"])
    if variable == "VehGas":
        return _traduit(boost["VehGas"])
    return str(boost.get(variable, "—"))


def valeur_fraude(variable, ligne):
    """Valeur d'une déclaration pour une variable d'origine."""
    if variable == "souscription_recente":
        if int(ligne["delai_souscription_inconnu"]) == 1:
            return "inconnue"
        variable = "souscription_recente_lr"
    valeur = ligne[variable]
    if pd.isna(valeur):
        return "—"
    if variable == "souscription_recente_lr" or variable in BINAIRES:
        return "oui" if float(valeur) == 1 else "non"
    if variable == "DelaiDeclaration":
        return f"{int(valeur)} mois"
    if variable in ("WeekOfMonth", "WeekOfMonthClaimed"):
        return f"semaine {int(valeur)}"
    if variable == "DriverRating":
        return f"{int(valeur)} sur 4"
    if variable == "AgeOfVehicle" and str(valeur).endswith("years"):
        return f"{valeur} ({str(valeur).replace(' years', ' ans')})"
    return _traduit(valeur)


def condition(variable, modalite):
    """Condition d'une règle d'expert : « Garantie = All Perils (tous
    risques) », « Franchise de 500 = oui »."""
    if variable in BINAIRES:
        valeur = "oui" if float(modalite) == 1 else "non"
    else:
        valeur = _traduit(modalite)
    return f"{libelle(variable)} = {valeur}"


def facteur(variable, valeur):
    """« Libellé = valeur du client »."""
    return f"{libelle(variable)} = {valeur}"


_MOTIF = None


def remplacer_codes(texte):
    """Remplace les noms de code d'un texte de tableau par leur libellé
    (« BM_hors_grille » -> « bonus-malus hors grille », « Sex » ->
    « sexe », « Female » -> « femmes »)."""
    global _MOTIF
    remplacements = {"BM_hors_grille": "indicateur BM hors grille",
                     "Sex": "sexe", "Female": "femmes", "Male": "hommes",
                     "log(Exposure)": "log(exposition)"}
    if _MOTIF is None:
        _MOTIF = re.compile(
            "|".join(rf"(?<![\w]){re.escape(c)}(?![\w])"
                     for c in sorted(remplacements, key=len, reverse=True)))
    return _MOTIF.sub(lambda m: remplacements[m.group(0)], str(texte))
