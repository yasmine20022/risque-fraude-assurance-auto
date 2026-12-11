"""Export, une fois, des résultats nécessaires à l'application (étape O4).

1. Tableaux de résultats : lus dans les sorties des notebooks exécutés
   (05, 06, 07) et écrits en CSV dans reports/tables/. Rien n'est
   recalculé : on recopie les tableaux affichés.
2. Seuil de 5 % de l'outil de fraude : 95e centile des scores HORS PLI de
   l'apprentissage (et non du test). Ces scores n'avaient pas été
   enregistrés ; ils sont reproduits par la validation croisée de la
   section 2.6 du notebook 06 (mêmes plis, mêmes réglages figés), avec un
   contrôle : l'AP moyenne doit retrouver celle publiée. Aucun modèle
   enregistré n'est modifié.

Commande : python -m src.exporter_resultats
"""

import json
import math
import re

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup

from src.config import PROJECT_ROOT

NOTEBOOKS = PROJECT_ROOT / "notebooks"
TABLES = PROJECT_ROOT / "reports" / "tables"

# (fichier de sortie, notebook, extrait du code de la cellule)
CELLULES = [
    ("o1", "05_modelisation_frequence.ipynb",
     'comparaison = pd.DataFrame(lignes).set_index("modèle")'),
    ("o1_bootstrap", "05_modelisation_frequence.ipynb", 'PAIRE = {"M0"'),
    ("o2_cv", "06_modelisation_fraude.ipynb",
     "tableau_cv = pd.DataFrame(lignes)"),
    ("o2", "06_modelisation_fraude.ipynb", "evf.mesures_hasard(y_test)"),
    ("o2_bootstrap", "06_modelisation_fraude.ipynb",
     "tirages = evf.bootstrap_apparie("),
    ("o2_couts", "06_modelisation_fraude.ipynb", "evf.seuil_par_cout("),
    ("o2_valeur_p1", "06_modelisation_fraude.ipynb",
     "valeur_p1 = pd.DataFrame"),
    ("o2_temporel", "06_modelisation_fraude.ipynb",
     "app_t, test_t = evf.charger_temporel()"),
    ("c1", "07_interpretabilite_equite.ipynb",
     "EXACTITUDE = eq.exactitude_par_groupe("),
    ("c2", "07_interpretabilite_equite.ipynb", "VARIABLES_SANS_AGE = "),
    ("c3", "07_interpretabilite_equite.ipynb", "def equite_modele("),
    ("c4", "07_interpretabilite_equite.ipynb", "SUBSTITUTS = ["),
]


def _nombre(texte):
    """Convertit une cellule affichée en nombre quand c'est possible."""
    t = texte.strip().replace(" ", " ").replace("\xa0", " ")
    if t in ("-", "", "nan"):
        return np.nan
    if t in ("True", "False"):
        return t == "True"
    pourcent = t.endswith("%")
    brut = t.rstrip("%").strip()
    if re.fullmatch(r"[+-]?\d{1,3}(,\d{3})+(\.\d+)?", brut):
        brut = brut.replace(",", "")
    try:
        valeur = float(brut)
    except ValueError:
        return t
    return valeur / 100 if pourcent else valeur


def _tableau(html):
    """Tableau pandas à partir du HTML d'un Styler ou d'un DataFrame."""
    soupe = BeautifulSoup(html, "html.parser")
    table = soupe.find("table")
    lignes_entete = table.find("thead").find_all("tr") if table.find(
        "thead") else []
    colonnes = [th.get_text(strip=True) for th in lignes_entete[0].find_all(
        "th")] if lignes_entete else []
    noms_index = []
    if len(lignes_entete) > 1:
        noms_index = [th.get_text(strip=True) for th in
                      lignes_entete[1].find_all("th")
                      if th.get_text(strip=True)]
    lignes, precedents = [], {}
    for tr in table.find("tbody").find_all("tr"):
        entetes = tr.find_all("th")
        cellules = [td.get_text(strip=True) for td in tr.find_all("td")]
        index = [th.get_text(strip=True) for th in entetes]
        # Index à plusieurs niveaux : une case fusionnée (rowspan) manque
        # sur les lignes suivantes ; on reprend la valeur précédente.
        if lignes and len(index) < len(lignes[-1][0]):
            index = lignes[-1][0][:len(lignes[-1][0]) - len(index)] + index
        lignes.append((index, cellules))
        precedents = index
    del precedents
    n_index = max(len(i) for i, _ in lignes) if lignes else 0
    entete_donnees = [c for c in colonnes if c][-len(lignes[0][1]):] \
        if lignes and lignes[0][1] else []
    donnees = [dict(zip(entete_donnees, map(_nombre, cellules)))
               for _, cellules in lignes]
    df = pd.DataFrame(donnees)
    noms = noms_index if len(noms_index) == n_index else [
        f"index_{k}" for k in range(n_index)]
    if n_index == 1 and colonnes and colonnes[0] and not noms_index:
        noms = [colonnes[0]] if colonnes[0] not in entete_donnees else noms
    for k, nom in enumerate(noms):
        df.insert(k, nom or f"index_{k}", [i[k] if k < len(i) else ""
                                           for i, _ in lignes])
    return df


def exporter_tableaux():
    """Écrit chaque tableau HTML des cellules choisies en CSV, nommé par le
    texte affiché juste avant lui (par exemple « L1 — Sex »)."""
    TABLES.mkdir(parents=True, exist_ok=True)
    index = []
    for prefixe, notebook, extrait in CELLULES:
        nb = json.loads((NOTEBOOKS / notebook).read_text("utf-8"))
        cellules = [c for c in nb["cells"] if c["cell_type"] == "code"
                    and extrait in "".join(c["source"])]
        assert len(cellules) == 1, (notebook, extrait, len(cellules))
        etiquette, numero = "", 0
        for sortie in cellules[0].get("outputs", []):
            if sortie.get("output_type") == "stream":
                texte = [l for l in "".join(sortie["text"]).splitlines()
                         if l.strip()]
                if texte:
                    etiquette = texte[-1]
                continue
            html = "".join(sortie.get("data", {}).get("text/html", []))
            if "<table" not in html:
                continue
            # Nom stable (ordre d'affichage dans la cellule) ; le libellé
            # affiché est gardé dans index.csv.
            fichier = f"{prefixe}_{numero}.csv"
            _tableau(html).to_csv(TABLES / fichier, index=False)
            index.append({"fichier": fichier, "notebook": notebook,
                          "étiquette": etiquette})
            numero += 1
            etiquette = ""
    pd.DataFrame(index).to_csv(TABLES / "index.csv", index=False)
    return index


def exporter_seuils():
    """Seuils de 5 % (95e centile des scores hors pli de l'apprentissage)
    de L1 et B1, versions principale et secondaire."""
    from src import modeles_fraude as mfr

    df, variables = mfr.charger_apprentissage()
    references = variables["references_decoupage_principal"]
    choix = json.loads((mfr.MODELS_DIR / "choix_figes_fraude.json")
                       .read_text("utf-8"))
    cv = pd.read_csv(TABLES / "o2_cv_0.csv")
    seuils = {}
    for version in mfr.VERSIONS:
        reglage = choix["reglage_L1"][version]
        hyper = choix["hyperparametres_boosting"][f"lightgbm_{version}"]
        fabriques = {
            "L1": lambda v=version, r=reglage: mfr.ModeleLogistique(
                choix["listes"][f"L1_{v}"], references, r["C"],
                r["class_weight"], interaction=(v == "secondaire")),
            "B1": lambda v=version, h=hyper: mfr.ModeleBoosting(
                "lightgbm", h["params"], choix["listes"][f"B1_{v}"],
                n_arbres=h["n_arbres"])}
        noms = {"L1": "L1 logistique", "B1": "B1 LightGBM"}
        for code, fabrique in fabriques.items():
            hors_pli, par_pli = mfr.validation_croisee(df, fabrique)
            publie = cv[(cv["modèle"] == noms[code])
                        & (cv["version"] == version)]["AP moyenne"].iloc[0]
            ap = par_pli["average precision"].mean()
            assert math.isclose(ap, publie, abs_tol=5e-5), (code, version,
                                                            ap, publie)
            seuils[f"{code}_{version}"] = {
                "seuil_score_5pct": float(np.quantile(hors_pli, 0.95)),
                "ap_cv_recalculee": float(ap), "ap_cv_publiee": float(publie),
                "n_hors_pli": int(len(hors_pli))}
    (TABLES / "seuils_fraude.json").write_text(
        json.dumps(seuils, ensure_ascii=False, indent=2), "utf-8")
    return seuils


if __name__ == "__main__":
    for ligne in exporter_tableaux():
        print(ligne["fichier"], "<-", ligne["étiquette"])
    for cle, valeur in exporter_seuils().items():
        print(cle, valeur)
