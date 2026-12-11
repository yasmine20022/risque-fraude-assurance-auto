"""Lexique technique : définitions courtes, infobulles à l'écran et
onglet « Lexique ». Sans Streamlit (testable)."""

import html
import re

# Clé -> (terme affiché dans le lexique, définition).
DEFINITIONS = {
    "deviance": (
        "Déviance de Poisson",
        "D = 2 Σ [y·log(y/μ) − (y − μ)], avec μ = exposition × fréquence "
        "prédite. Plus elle est faible, meilleur est l'ajustement."),
    "deviance_expliquee": (
        "Déviance expliquée",
        "1 − D(modèle) / D(modèle nul), sur le test : part de la déviance du "
        "modèle nul (M0, fréquence constante) supprimée par le modèle."),
    "gini": (
        "Gini",
        "2 × aire entre la courbe de Lorenz et la diagonale : pouvoir de "
        "classement des contrats par risque prédit (0 = aucun)."),
    "lorenz": (
        "Courbe de Lorenz",
        "Part cumulée des sinistres observés selon la part cumulée de "
        "l'exposition, contrats triés du plus au moins risqué prédit."),
    "ap": (
        "AP (average precision)",
        "Aire sous la courbe précision-rappel : moyenne des précisions aux "
        "rangs des fraudes. Valeur du hasard = taux de fraude du test."),
    "rappel": (
        "Rappel à 5 %",
        "Part des fraudes du test présentes dans les 5 % de déclarations "
        "aux scores les plus élevés."),
    "precision": (
        "Précision",
        "Part de fraudes parmi les déclarations signalées (alertes)."),
    "lift": (
        "Lift à 5 %",
        "Précision à 5 % divisée par le taux de fraude du test."),
    "roc": (
        "ROC-AUC",
        "Probabilité qu'une fraude tirée au hasard ait un score plus élevé "
        "qu'une non-fraude tirée au hasard."),
    "brier": (
        "Score de Brier",
        "Moyenne de (p − y)² : erreur quadratique des probabilités "
        "calibrées."),
    "cote": (
        "Cote, log de la cote",
        "Cote = p / (1 − p) ; log de la cote = logit(p), échelle du lien de "
        "la régression logistique et du score brut de LightGBM."),
    "odds_ratio": (
        "Odds ratio",
        "exp(β) d'une régression logistique : facteur multiplicatif sur la "
        "cote par rapport à la modalité de référence."),
    "relativite": (
        "Relativité",
        "exp(β) d'une modalité du GLM : facteur multiplicatif sur la "
        "fréquence par rapport à la modalité de référence (relativité "
        "1,000 = client dans la classe de référence)."),
    "profil_reference": (
        "Profil de référence",
        "Contrat fictif dont toutes les variables sont à leur modalité de "
        "référence ; sa fréquence est exp(constante) du GLM."),
    "quasi_poisson": (
        "Quasi-Poisson",
        "Mêmes coefficients que le GLM de Poisson, variance φ·μ : les "
        "écarts-types sont multipliés par √φ (φ de Pearson de M2)."),
    "methode_delta": (
        "Méthode delta",
        "Var(η̂) = xᵀ(φ·Σ)x pour le prédicteur linéaire η̂ = xᵀβ̂ ; "
        "IC 95 % de la fréquence = exp(η̂ ± 1,96·√Var)."),
    "shap": (
        "Valeur SHAP",
        "Valeur de Shapley d'une variable : sa part de l'écart entre le "
        "prédicteur du client (échelle du lien) et la base ; base + Σφ = "
        "prédicteur."),
    "shap_lineaire": (
        "SHAP linéaire",
        "Pour un modèle linéaire dans l'espace du lien : φ_j = β_j·(x_j − "
        "moyenne d'apprentissage de x_j), indicatrices regroupées par "
        "variable ; une interaction a·b est partagée entre ses deux "
        "variables par sa valeur de Shapley exacte."),
    "treeshap": (
        "TreeSHAP",
        "Valeurs SHAP exactes des arbres (LightGBM, pred_contrib) ; base = "
        "score brut moyen pondéré par les effectifs d'apprentissage des "
        "feuilles."),
    "base": (
        "Point de départ (base)",
        "Moyenne, sur l'apprentissage, du prédicteur sur l'échelle du lien "
        "(log). exp(base) est une moyenne géométrique : elle est inférieure "
        "à la fréquence moyenne du portefeuille (inégalité de Jensen)."),
    "facteur": (
        "Facteur multiplicatif",
        "exp(φ) : la contribution d'une variable multiplie la fréquence (ou "
        "la cote) de ce facteur ; ×1 = aucun effet."),
    "calibration": (
        "Calibration",
        "Transformation du score brut en probabilité (isotonique ou Platt), "
        "apprise sur les prédictions hors pli de l'apprentissage (P2)."),
    "bootstrap": (
        "Bootstrap apparié",
        "Tirages avec remise communs aux deux modèles comparés ; "
        "l'intervalle à 95 % de l'écart est l'intervalle percentile "
        "(2,5 % et 97,5 % des tirages)."),
    "garwood": (
        "Intervalle de Garwood",
        "Intervalle exact d'une moyenne de Poisson (quantiles du χ²), "
        "appliqué au nombre de sinistres observés."),
    "wilson": (
        "Intervalle de Wilson",
        "Intervalle d'une proportion binomiale, fiable pour les petits "
        "effectifs."),
    "p2": (
        "P2 (seuil par coût)",
        "Enquêter si la probabilité calibrée dépasse 1/N, N = coût d'une "
        "fraude manquée / coût d'une enquête."),
    "cout_relatif": (
        "Coût relatif",
        "(enquêtes + N × fraudes manquées) / coût de la moins chère des "
        "stratégies « aucune enquête » (N × fraudes) et « tout inspecter » "
        "(nombre de déclarations) ; < 1 = économie."),
    "p4": (
        "P4 (équité, tarification)",
        "Classe d'âge signalée si sinistres prédits / observés sort de "
        "[0,90 ; 1,10] et si son IC 95 % (Garwood) exclut 1."),
    "p5": (
        "P5 (équité, fraude)",
        "Écart signalé si le rapport du taux de fausses alertes au groupe "
        "de référence sort de [0,80 ; 1,25] et si son IC 95 % (bootstrap) "
        "exclut 1, avec un effectif suffisant."),
    "fausses_alertes": (
        "Taux de fausses alertes",
        "Part des déclarations non frauduleuses signalées au seuil de 5 %."),
    "faux_signaux": (
        "Faux signaux attendus",
        "Nombre d'écarts que le hasard seul signalerait : 5 % × nombre de "
        "comparaisons interprétables (borne supérieure)."),
    "substituts": (
        "Variables substituts",
        "Variables corrélées à l'âge ou au sexe (prix et âge du véhicule, "
        "situation familiale…) ; D39-A : elles sont gardées."),
    "hors_grille": (
        "Bonus-malus hors grille",
        "Coefficient inférieur à 100 absent de la grille légale (baisse de "
        "5 % par an depuis 100, arrondi par défaut) : indice d'un sinistre "
        "responsable récent (hypothèse D23)."),
    "interaction": (
        "Interaction âge × bonus-malus",
        "Termes de M2 croisant classe d'âge large et niveau de bonus-malus "
        "large (cases fusionnées sous 100 sinistres, D16)."),
    "exposition": (
        "Exposition",
        "Durée de couverture du contrat, en années ; la fréquence est le "
        "nombre de sinistres par année d'exposition."),
    "d4": ("D4 (tarification)", "Décision : un âge de véhicule de 100 ans "
                                "ou plus est traité comme inconnu."),
    "d9": ("D9 (tarification)", "Décision : fréquence de référence du "
                                "portefeuille calculée avec le nombre de "
                                "sinistres corrigé."),
    "d10": ("D10 (tarification)", "Décision : la durée d'observation entre "
                                  "en offset log(exposition) ; elle n'est "
                                  "pas une variable tarifaire."),
    "d16": ("D16 (tarification)", "Décision : interaction âge × "
                                  "bonus-malus dans le GLM, sur classes "
                                  "larges."),
    "d23": ("D23 (tarification)", "Décision : un bonus-malus hors grille "
                                  "signale un sinistre responsable récent "
                                  "(indicateur gardé dans M2 et M3)."),
    "d25": ("D25 (tarification)", "Décision : M2 (GLM de Poisson avec "
                                  "interaction) est le tarif retenu ; M3 "
                                  "reste challenger."),
    "d26": ("D26 (tarification)", "Décision : M2 n'est pas modifié et l'âge "
                                  "du conducteur est conservé ; sans l'âge, "
                                  "le tarif devient moins exact pour les "
                                  "jeunes conducteurs (P4)."),
    "d38": ("D38 (fraude)", "Décision : L1 (logistique régularisée, version "
                            "principale) est l'outil de fraude retenu ; B1 "
                            "reste challenger."),
    "d39a": ("D39-A (fraude)", "Décision : les variables substituts sont "
                               "conservées ; leur retrait dégrade l'AP et "
                               "augmente les écarts d'équité."),
    "d39b": ("D39-B (fraude)", "Décision : une déclaration à âge inconnu ne "
                               "déclenche pas d'enquête automatique ; ses "
                               "données sont vérifiées d'abord."),
}

# Motif -> clé (première occurrence de chaque terme dans un bloc de texte).
MOTIFS = [
    (r"déviance expliquée", "deviance_expliquee"),
    (r"déviance", "deviance"), (r"Gini", "gini"),
    (r"courbes? de Lorenz", "lorenz"), (r"AP", "ap"),
    (r"rappel à 5 %", "rappel"), (r"précision", "precision"),
    (r"lift", "lift"), (r"ROC-AUC", "roc"), (r"Brier", "brier"),
    (r"log de la cote", "cote"), (r"odds ratios?", "odds_ratio"),
    (r"relativités?", "relativite"),
    (r"profil de référence", "profil_reference"),
    (r"quasi-Poisson", "quasi_poisson"), (r"méthode delta", "methode_delta"),
    (r"SHAP linéaires?", "shap_lineaire"), (r"TreeSHAP", "treeshap"),
    (r"SHAP", "shap"), (r"point de départ", "base"),
    (r"facteurs? multiplicatifs?", "facteur"),
    (r"calibrée?s?", "calibration"), (r"bootstrap", "bootstrap"),
    (r"Garwood", "garwood"), (r"Wilson", "wilson"),
    (r"coût relatif", "cout_relatif"), (r"P2", "p2"), (r"P4", "p4"),
    (r"P5", "p5"), (r"fausses alertes", "fausses_alertes"),
    (r"faux signaux", "faux_signaux"), (r"substituts", "substituts"),
    (r"hors grille", "hors_grille"), (r"interaction", "interaction"),
    (r"exposition", "exposition"), (r"D4", "d4"), (r"D9", "d9"),
    (r"D10", "d10"), (r"D16", "d16"), (r"D23", "d23"), (r"D25", "d25"),
    (r"D26", "d26"), (r"D38", "d38"), (r"D39-A", "d39a"),
    (r"D39-B", "d39b"),
]
_MOTIFS = [(re.compile(rf"(?<![\w-]){m}(?![\w-])", re.I if m.islower()
                       else 0), cle) for m, cle in MOTIFS]
_BALISE = re.compile(r"(<[^>]+>)")
# Pas d'infobulle dans une infobulle, du code ou un en-tête de tableau (les
# en-têtes ont leur propre attribut title).
_OUVRANTE = re.compile(r"<(abbr|code|th)[\s>]")
_FERMANTE = re.compile(r"</(abbr|code|th)>")


def terme(cle, affiche=None):
    """Terme avec infobulle (définition du lexique)."""
    nom, definition = DEFINITIONS[cle]
    return (f'<abbr class="terme" data-terme="{cle}" '
            f'title="{html.escape(definition)}" tabindex="0">'
            f"{html.escape(affiche or nom)}</abbr>")


def avec_infobulles(texte_html):
    """Pose une infobulle sur la première occurrence de chaque terme du
    lexique dans un bloc HTML (texte hors balises et hors <abbr>)."""
    morceaux = _BALISE.split(texte_html)
    vus = set(re.findall(r'data-terme="(\w+)"', texte_html))
    for motif, cle in _MOTIFS:
        if cle in vus:
            continue
        profondeur = 0
        for i, morceau in enumerate(morceaux):
            if i % 2 == 1:      # balise
                if _OUVRANTE.match(morceau):
                    profondeur += 1
                elif _FERMANTE.match(morceau):
                    profondeur -= 1
                continue
            if profondeur > 0:
                continue
            m = motif.search(morceau)
            if m:
                morceaux[i] = (morceau[:m.start()]
                               + terme(cle, html.unescape(m.group(0)))
                               + morceau[m.end():])
                # Redécoupage : la nouvelle infobulle devient des balises.
                morceaux = _BALISE.split("".join(morceaux))
                vus.add(cle)
                break
    return "".join(morceaux)


def termes_sans_infobulle(texte_html):
    """Clés du lexique présentes dans le texte d'un bloc sans aucune
    infobulle correspondante dans ce bloc (contrôle des tests)."""
    avec = set(re.findall(r'data-terme="(\w+)"', texte_html))
    texte = re.sub(r"<abbr[^>]*>.*?</abbr>", " ", texte_html, flags=re.S)
    texte = re.sub(r"<(code|th)[^>]*>.*?</\1>", " ", texte, flags=re.S)
    texte = html.unescape(re.sub(r"<[^>]+>", " ", texte))
    return sorted({cle for motif, cle in _MOTIFS
                   if motif.search(texte) and cle not in avec})


def lexique_html():
    lignes = "".join(
        f'<dt id="lex-{cle}">{html.escape(nom)}</dt>'
        f"<dd>{html.escape(definition)}</dd>"
        for cle, (nom, definition) in sorted(
            DEFINITIONS.items(), key=lambda kv: re.sub(
                r"\d+", lambda m: m.group(0).zfill(3), kv[1][0].lower())))
    return f'<dl class="lexique">{lignes}</dl>'
