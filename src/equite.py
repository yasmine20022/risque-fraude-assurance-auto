"""Mesures d'équité (étape O3).

Les critères sont ceux fixés au journal avant tout calcul (décisions de
prudence P4 pour la tarification, P5 pour la fraude). Ce module ne fait
que mesurer : aucun modèle n'est modifié.
"""

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

from src.config import SEED

# P4 : tarification
BORNES_EXACTITUDE = (0.90, 1.10)
# P5 : fraude
BORNES_QUATRE_CINQUIEMES = (0.80, 1.25)
N_TIRAGES = 1000
MIN_FRAUDES_RAPPEL = 30
MIN_ALERTES_PRECISION = 30
MIN_CASE = 100
GRANDES_CLASSES_AGE = {"16-25": "16-30", "26-30": "16-30",
                       "31-35": "31-50", "36-40": "31-50", "41-50": "31-50",
                       "51-65": "51+", "66+": "51+"}
ORDRE_GRANDES_CLASSES = ["16-30", "31-50", "51+"]


# --------------------------------------------------------------------------
# Intervalles
# --------------------------------------------------------------------------
def garwood(k, niveau=0.95):
    """Intervalle exact d'un nombre d'événements de Poisson."""
    alpha = 1 - niveau
    bas = chi2.ppf(alpha / 2, 2 * k) / 2 if k > 0 else 0.0
    haut = chi2.ppf(1 - alpha / 2, 2 * (k + 1)) / 2
    return bas, haut


def wilson(succes, n, niveau=0.95):
    """Intervalle de Wilson d'une proportion (NaN si n = 0)."""
    if n == 0:
        return np.nan, np.nan
    z = norm.ppf(1 - (1 - niveau) / 2)
    p = succes / n
    centre = (p + z ** 2 / (2 * n)) / (1 + z ** 2 / n)
    marge = (z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2))
             / (1 + z ** 2 / n))
    return centre - marge, centre + marge


# --------------------------------------------------------------------------
# Tarification (P4)
# --------------------------------------------------------------------------
def exactitude_par_groupe(df, predictions, groupe):
    """Sinistres prédits / observés par groupe, pour plusieurs modèles.

    Args:
        df: test (ClaimNb, Exposure).
        predictions: {nom du modèle: fréquence annuelle prédite}.
        groupe: série des groupes, alignée sur df.

    Returns:
        Un tableau par groupe : exposition, sinistres observés, puis pour
        chaque modèle les sinistres prédits, le rapport prédit / observé,
        son intervalle à 95 % (Garwood sur les sinistres observés) et le
        signalement selon P4.
    """
    base = pd.DataFrame({"groupe": np.asarray(groupe),
                         "exposition": df["Exposure"].to_numpy(),
                         "observés": df["ClaimNb"].to_numpy()})
    for nom, frequence in predictions.items():
        base[nom] = np.asarray(frequence) * df["Exposure"].to_numpy()
    table = base.groupby("groupe", observed=True, sort=False).sum()
    for nom in predictions:
        bornes = table["observés"].map(garwood)
        table[f"prédits {nom}"] = table.pop(nom)
        table[f"rapport {nom}"] = table[f"prédits {nom}"] / table["observés"]
        table[f"IC bas {nom}"] = table[f"prédits {nom}"] / bornes.map(
            lambda b: b[1])
        table[f"IC haut {nom}"] = table[f"prédits {nom}"] / bornes.map(
            lambda b: b[0] if b[0] > 0 else np.nan)
        hors = ~table[f"rapport {nom}"].between(*BORNES_EXACTITUDE)
        exclut_1 = ((table[f"IC bas {nom}"] > 1)
                    | (table[f"IC haut {nom}"] < 1))
        table[f"signalé {nom}"] = hors & exclut_1
    return table


# --------------------------------------------------------------------------
# Fraude (P5)
# --------------------------------------------------------------------------
def grande_classe_age(age_classe):
    """Grande classe d'âge (16-30, 31-50, 51+) ; « inconnu » reste à part."""
    return age_classe.astype(str).map(
        lambda c: GRANDES_CLASSES_AGE.get(c, "inconnu"))


def croiser_sexe_age(sexe, grande_classe, min_case=MIN_CASE):
    """Groupes Sex × grande classe d'âge (âges connus seulement).

    Une case de moins de min_case déclarations est réunie à la grande
    classe voisine du même sexe (d'abord la plus jeune voisine, sinon la
    plus âgée), jusqu'à ce que toutes les cases soient assez grandes.

    Returns:
        (série des groupes, NaN pour l'âge inconnu ; journal des fusions).
    """
    groupes = pd.Series(np.nan, index=sexe.index, dtype=object)
    fusions = []
    for s in sorted(sexe.unique()):
        blocs = [[c] for c in ORDRE_GRANDES_CLASSES]
        masque_sexe = sexe == s

        def effectif(bloc):
            return int((masque_sexe & grande_classe.isin(bloc)).sum())

        petit = True
        while petit and len(blocs) > 1:
            petit = False
            for k, bloc in enumerate(blocs):
                if effectif(bloc) < min_case:
                    voisin = k - 1 if k > 0 else k + 1
                    fusions.append({"sexe": s, "case": "+".join(bloc),
                                    "déclarations": effectif(bloc),
                                    "réunie à": "+".join(blocs[voisin])})
                    blocs[voisin] = (blocs[voisin] + bloc if voisin < k
                                     else bloc + blocs[voisin])
                    del blocs[k]
                    petit = True
                    break
        for bloc in blocs:
            libelle = f"{s} {'+'.join(bloc)}".replace("16-30+31-50",
                                                      "16-50")
            groupes[masque_sexe & grande_classe.isin(bloc)] = libelle
    return groupes, pd.DataFrame(fusions)


def _taux(y, alerte, masque):
    """Comptes et taux d'un groupe."""
    yg, ag = y[masque], alerte[masque]
    n, fraudes, alertes = len(yg), int(yg.sum()), int(ag.sum())
    vraies = int((yg & ag).sum())
    fausses = alertes - vraies
    non_fraudes = n - fraudes
    return {"déclarations": n, "fraudes": fraudes,
            "non-fraudes": non_fraudes, "alertes": alertes,
            "vraies alertes": vraies, "fausses alertes": fausses,
            "taux de fraude": fraudes / n if n else np.nan,
            "taux d'alerte": alertes / n if n else np.nan,
            "taux de fausses alertes": (fausses / non_fraudes
                                        if non_fraudes else np.nan),
            "rappel": vraies / fraudes if fraudes else np.nan,
            "précision": vraies / alertes if alertes else np.nan}


CRITERES = ["taux de fausses alertes", "taux d'alerte", "rappel",
            "précision"]


def equite_fraude(y, alerte, groupes, n_tirages=N_TIRAGES, seed=SEED):
    """Critères d'équité de P5 pour une variable de groupe.

    Args:
        y: cible (1 = fraude constatée).
        alerte: dossier signalé (5 % des plus suspects).
        groupes: série des groupes ; NaN = hors de l'analyse.

    Returns:
        (tableau par groupe avec taux, intervalles de Wilson et effectifs ;
        tableau des rapports au groupe de référence, avec intervalles
        bootstrap stratifiés et signalement selon P5).
    """
    y = np.asarray(y).astype(bool)
    alerte = np.asarray(alerte).astype(bool)
    groupes = pd.Series(np.asarray(groupes, dtype=object))
    valides = groupes.notna().to_numpy()
    noms = [g for g in pd.unique(groupes[valides])]
    reference = max(noms, key=lambda g: int((groupes == g).sum()))

    lignes = []
    for g in noms:
        masque = (groupes == g).to_numpy()
        t = _taux(y, alerte, masque)
        ic = {
            "taux de fraude": wilson(t["fraudes"], t["déclarations"]),
            "taux d'alerte": wilson(t["alertes"], t["déclarations"]),
            "taux de fausses alertes": wilson(t["fausses alertes"],
                                              t["non-fraudes"]),
            "rappel": wilson(t["vraies alertes"], t["fraudes"]),
            "précision": wilson(t["vraies alertes"], t["alertes"])}
        ligne = {"groupe": g, "référence": g == reference, **t}
        for critere, (bas, haut) in ic.items():
            ligne[f"{critere} IC bas"] = bas
            ligne[f"{critere} IC haut"] = haut
        ligne["rappel interprétable"] = t["fraudes"] >= MIN_FRAUDES_RAPPEL
        ligne["précision interprétable"] = (t["alertes"]
                                            >= MIN_ALERTES_PRECISION)
        lignes.append(ligne)
    par_groupe = pd.DataFrame(lignes).set_index("groupe")

    # Bootstrap stratifié sur la cible : les alertes de chaque dossier
    # restent celles du seuil fixé sur le test complet.
    rng = np.random.default_rng(seed)
    positifs, negatifs = np.flatnonzero(y), np.flatnonzero(~y)
    codes = groupes.to_numpy()
    tirages = {(g, c): [] for g in noms for c in CRITERES}
    for _ in range(n_tirages):
        indices = np.concatenate([rng.choice(positifs, len(positifs)),
                                  rng.choice(negatifs, len(negatifs))])
        yt, at, gt = y[indices], alerte[indices], codes[indices]
        taux = {g: _taux(yt, at, gt == g) for g in noms}
        for g in noms:
            for c in CRITERES:
                ref = taux[reference][c]
                tirages[(g, c)].append(taux[g][c] / ref
                                       if ref and ref == ref else np.nan)
    rapports = []
    for g in noms:
        if g == reference:
            continue
        for c in CRITERES:
            point = (par_groupe.loc[g, c] / par_groupe.loc[reference, c]
                     if par_groupe.loc[reference, c] else np.nan)
            distribution = np.asarray(tirages[(g, c)], dtype=float)
            distribution = distribution[np.isfinite(distribution)]
            bas, haut = (np.quantile(distribution, [0.025, 0.975])
                         if len(distribution) else (np.nan, np.nan))
            interpretable = True
            if c == "rappel":
                interpretable = bool(par_groupe.loc[
                    g, "rappel interprétable"])
            if c == "précision":
                interpretable = bool(par_groupe.loc[
                    g, "précision interprétable"])
            hors = not (BORNES_QUATRE_CINQUIEMES[0] <= point
                        <= BORNES_QUATRE_CINQUIEMES[1])
            signale = bool(interpretable and hors
                           and (bas > 1 or haut < 1))
            rapports.append({"groupe": g, "référence": reference,
                             "critère": c, "rapport": point,
                             "IC 95 % bas": bas, "IC 95 % haut": haut,
                             "hors [0,80 ; 1,25]": hors,
                             "effectif suffisant": interpretable,
                             "écart signalé": signale,
                             # Aucune vraie alerte dans le groupe : le
                             # bootstrap ne varie pas, l'intervalle est un
                             # point et ne mesure pas l'incertitude.
                             "intervalle dégénéré": bool(bas == haut)})
    return par_groupe, pd.DataFrame(rapports)


def alertes(score, part=0.05, seed=SEED):
    """Dossiers signalés : la part `part` des plus suspects (ex aequo
    départagés au hasard, comme pour le rappel à 5 %)."""
    from src.modeles_fraude import ordre_aleatoire
    import math

    n = math.ceil(part * len(score))
    signal = np.zeros(len(score), dtype=bool)
    signal[ordre_aleatoire(score, seed)[:n]] = True
    return signal


def indicateurs_groupe(y, alerte, masque):
    """Indicateurs d'un groupe (taux de fraude, taux d'alerte, taux de
    fausses alertes, rappel, précision), avec intervalles de Wilson."""
    t = _taux(np.asarray(y).astype(bool), np.asarray(alerte).astype(bool),
              np.asarray(masque).astype(bool))
    paires = {"taux de fraude": (t["fraudes"], t["déclarations"]),
              "taux d'alerte": (t["alertes"], t["déclarations"]),
              "taux de fausses alertes": (t["fausses alertes"],
                                          t["non-fraudes"]),
              "rappel": (t["vraies alertes"], t["fraudes"]),
              "précision": (t["vraies alertes"], t["alertes"])}
    lignes = []
    for critere, (succes, n) in paires.items():
        bas, haut = wilson(succes, n)
        lignes.append({"indicateur": critere, "numérateur": succes,
                       "dénominateur": n,
                       "valeur": succes / n if n else np.nan,
                       "IC 95 % bas": bas, "IC 95 % haut": haut})
    return pd.DataFrame(lignes).set_index("indicateur")


def bilan_comparaisons(rapports, niveau=0.95):
    """Nombre de comparaisons par modèle et faux signaux attendus par
    hasard : au plus (1 - niveau) × nombre de comparaisons interprétables,
    car un signal demande aussi un rapport hors de [0,80 ; 1,25]."""
    lignes = []
    for modele, r in rapports.groupby("modèle", sort=False):
        interpretables = int(r["effectif suffisant"].sum())
        signales = r[r["écart signalé"]]
        lignes.append({
            "modèle": modele, "comparaisons": len(r),
            "comparaisons interprétables": interpretables,
            "faux signaux attendus (au plus)": (1 - niveau) * interpretables,
            "écarts signalés": len(signales),
            "dont intervalle dégénéré": int(
                signales["intervalle dégénéré"].sum()),
            "écarts établis": int((~signales["intervalle dégénéré"]).sum())})
    return pd.DataFrame(lignes).set_index("modèle")
