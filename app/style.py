"""Identité visuelle « salle de contrôle actuarielle ».

Chaque chiffre clé est une mesure d'instrument (grands chiffres
tabulaires, libellé, détail) ; chaque graphique a un titre qui énonce le
constat et une ligne « Lecture : … » ; les tableaux sont en HTML, au format
français, sans colonne coupée. Les termes du lexique reçoivent une
infobulle (app.lexique).
"""

import html
import math
import re

from app import lexique

# Couleurs.
ENCRE = "#1D2433"
PRINCIPAL = "#1F5FAD"
ACIER = "#5B6B82"        # légendes (contraste 5,6:1 sur blanc)
FILET = "#E3E8EF"
PANNEAU = "#F3F5F8"
CONFORME = "#2E7D4F"     # « dans la bande d'acceptation »
# Sens de l'effet dans les explications. Les deux teintes diffèrent aussi
# par la luminosité (contraste 3,3:1 entre elles) ; aucun texte n'est posé
# sur ces aplats (libellés à l'encre).
HAUSSE = "#E08A2E"       # augmente (aplat)
BAISSE = "#1B4A8A"       # diminue (aplat ; 8,8:1 sur blanc)
# Orange des traits et marqueurs (4,2:1 sur blanc) et du texte (7,3:1).
ORANGE_TRAIT = "#C2600A"
ORANGE_TEXTE = "#8A4307"

AVERTISSEMENT = ("Démonstrateur de stage sur données publiques (freMTPL2, "
                 "France ; fraud_oracle, 1994-1996). Ne pas utiliser pour des "
                 "décisions réelles.")
TIRET = "—"

CSS = f"""
<style>
:root {{
  --encre: {ENCRE}; --principal: {PRINCIPAL}; --acier: {ACIER};
  --filet: {FILET}; --panneau: {PANNEAU}; --conforme: {CONFORME};
  --hausse: {ORANGE_TEXTE}; --trait: {ORANGE_TRAIT}; --baisse: {BAISSE};
}}
.block-container {{ padding-top: 3.2rem; max-width: 1320px; }}
h1, h2, h3, h4 {{ letter-spacing: 0.005em; }}

/* En-tête : titre du stage et question de recherche. */
.entete {{ border-bottom: 2px solid var(--encre); padding: 0.45rem 0 0.9rem 0;
          margin-bottom: 0.4rem; }}
.entete-titre {{ font-family: "Barlow Semi Condensed", sans-serif;
  font-weight: 700; font-size: 1.85rem; line-height: 1.18;
  color: var(--encre); max-width: 52ch; margin: 0; }}
.entete-question {{ font-size: 1.05rem; color: var(--encre);
  margin: 0.45rem 0 0 0; max-width: 80ch; }}

/* Mesure d'instrument. */
.mesure {{ border-top: 1px solid var(--filet); padding-top: 0.55rem; }}
.mesure-valeur {{ font-family: "Barlow Semi Condensed", sans-serif;
  font-weight: 600; font-size: 2.4rem; line-height: 1.05;
  font-variant-numeric: tabular-nums; color: var(--encre); }}
.mesure-valeur.principale {{ color: var(--principal); }}
.mesure-valeur.hausse {{ color: var(--hausse); }}
.mesure-libelle {{ font-size: 0.98rem; color: var(--encre);
  margin-top: 0.35rem; max-width: 38ch; }}
.mesure-detail {{ font-size: 0.88rem; color: var(--acier);
  margin-top: 0.2rem; font-variant-numeric: tabular-nums; max-width: 42ch; }}
.resultats {{ display: grid; gap: 0.4rem 2rem; margin: 0.4rem 0 0.8rem 0;
  grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); }}

/* Titre-constat d'un graphique et ligne de lecture. */
.constat {{ font-family: "Barlow Semi Condensed", sans-serif;
  font-weight: 700; font-size: 1.22rem; color: var(--encre);
  margin: 1.1rem 0 0.15rem 0; line-height: 1.25; }}
.constat-sous {{ font-size: 0.9rem; color: var(--acier);
  margin: 0 0 0.3rem 0; }}
.lecture {{ font-size: 0.92rem; color: var(--encre); margin: 0.1rem 0 0.9rem 0;
  max-width: 110ch; }}
.lecture strong {{ font-weight: 600; color: var(--acier); }}

/* Bandeaux. */
.bandeau {{ border-left: 4px solid var(--principal);
  background: var(--panneau);
  padding: 0.7rem 1rem; margin: 0.6rem 0; color: var(--encre); }}
.bandeau.alerte {{ border-left-color: var(--trait); background: #FBF1E8; }}
.bandeau.alerte strong {{ color: var(--hausse); }}
.bandeau.conforme {{ border-left-color: var(--conforme); }}

/* Tableaux : en-têtes sur plusieurs lignes, aucune colonne coupée. */
.tableau-conteneur {{ overflow-x: auto; margin: 0.3rem 0 0.9rem 0; }}
table.donnees {{ width: 100%; border-collapse: collapse;
  font-variant-numeric: tabular-nums; font-size: 0.92rem; }}
table.donnees th {{ text-align: left; vertical-align: bottom;
  font-weight: 600; color: var(--acier); font-size: 0.84rem;
  border-bottom: 1px solid var(--encre); padding: 0.35rem 0.5rem;
  white-space: normal; min-width: 4.5rem; }}
table.donnees th[title] {{ text-decoration: underline dotted var(--acier);
  text-underline-offset: 3px; cursor: help; }}
table.donnees td {{ border-bottom: 1px solid var(--filet);
  padding: 0.4rem 0.5rem; vertical-align: top; color: var(--encre); }}
table.donnees td.n {{ text-align: right; white-space: nowrap; }}
table.donnees tr.retenu td {{ background: #EEF3FA; }}
.verdict-oui {{ color: var(--conforme); font-weight: 600; }}
.verdict-non {{ color: var(--acier); font-weight: 600; }}

/* Terme du lexique : soulignement pointillé, définition en infobulle. */
abbr.terme {{ text-decoration: underline dotted var(--acier);
  text-underline-offset: 3px; cursor: help; }}
abbr.terme:focus-visible {{ outline: 2px solid var(--principal);
  outline-offset: 2px; }}

/* Lexique. */
dl.lexique {{ display: grid; grid-template-columns: minmax(170px, 16rem) 1fr;
  gap: 0; margin: 0.4rem 0 1.2rem 0; }}
dl.lexique dt, dl.lexique dd {{ border-bottom: 1px solid var(--filet);
  padding: 0.5rem 0.6rem 0.5rem 0; margin: 0; }}
dl.lexique dt {{ font-family: "Barlow Semi Condensed", sans-serif;
  font-weight: 700; font-size: 1.05rem; color: var(--encre); }}
dl.lexique dd {{ color: var(--encre); max-width: 90ch; }}
@media (max-width: 640px) {{
  dl.lexique {{ grid-template-columns: 1fr; }}
  dl.lexique dt {{ border-bottom: none; padding-bottom: 0; }} }}

/* Pied de page permanent. */
.pied {{ border-top: 1px solid var(--filet); margin-top: 2.2rem;
  padding-top: 0.7rem; font-size: 0.88rem; color: var(--acier); }}
</style>
"""


# --------------------------------------------------------------------------
# Nombres au format français
# --------------------------------------------------------------------------
def manquant(valeur):
    return valeur is None or (isinstance(valeur, float) and math.isnan(valeur))


def nombre(valeur, decimales=2, pourcent=False, signe=False):
    """Nombre au format français : virgule décimale, espace des milliers,
    « % » précédé d'une espace, « — » pour une valeur manquante."""
    if manquant(valeur):
        return TIRET
    v = float(valeur) * 100 if pourcent else float(valeur)
    texte = f"{v:{'+' if signe else ''},.{decimales}f}"
    texte = texte.replace(",", " ").replace(".", ",").replace("-", "−")
    return texte + (" %" if pourcent else "")


def facteur(valeur, decimales=2):
    """Facteur multiplicatif : « ×1,23 »."""
    return TIRET if manquant(valeur) else f"×{nombre(valeur, decimales)}"


# --------------------------------------------------------------------------
# Blocs HTML
# --------------------------------------------------------------------------
def mesure(valeur, libelle, detail="", ton=""):
    """Mesure d'instrument (HTML) ; les termes du libellé et du détail
    reçoivent leur infobulle."""
    return (f'<div class="mesure"><div class="mesure-valeur {ton}">'
            f'{html.escape(valeur)}</div><div class="mesure-libelle">'
            f'{lexique.avec_infobulles(html.escape(libelle))}</div>'
            + (f'<div class="mesure-detail">'
               f'{lexique.avec_infobulles(html.escape(detail))}</div>'
               if detail else "") + "</div>")


def resultats(*mesures):
    return f'<div class="resultats">{"".join(mesures)}</div>'


def bandeau(texte_html, ton=""):
    """Bandeau d'information ; ton = "alerte" ou "conforme"."""
    return (f'<div class="bandeau {ton}" role="note">'
            f"{lexique.avec_infobulles(texte_html)}</div>")


def constat(titre, sous_titre=""):
    """Titre d'un graphique, qui énonce le constat."""
    sous = (f'<p class="constat-sous">'
            f"{lexique.avec_infobulles(html.escape(sous_titre))}</p>"
            if sous_titre else "")
    return (f'<div class="constat" role="heading" aria-level="4">'
            f"{lexique.avec_infobulles(html.escape(titre))}</div>{sous}")


def lecture(texte_html):
    """Ligne « Lecture : … » sous un graphique."""
    return (f'<p class="lecture"><strong>Lecture :</strong> '
            f"{lexique.avec_infobulles(texte_html)}</p>")


def paragraphe(texte_html):
    return f'<p class="lecture">{lexique.avec_infobulles(texte_html)}</p>'


def table_html(df, formats=None, infobulles=None, entetes=None,
               ligne_retenue=None):
    """Tableau HTML au format français, en-têtes repliables.

    Args:
        formats: {colonne: fonction valeur -> texte} ; par défaut, nombres
            à 3 décimales, entiers sans décimale, booléens « oui » / « non ».
        infobulles: {colonne: texte} pour l'attribut title de l'en-tête.
        entetes: {colonne: libellé court affiché}.
        ligne_retenue: fonction ligne -> bool, pour surligner le modèle
            retenu.
    """
    formats, infobulles, entetes = (formats or {}), (infobulles or {}), (
        entetes or {})

    def cellule(colonne, valeur):
        if colonne in formats:
            texte, numerique = formats[colonne](valeur), True
        elif isinstance(valeur, (bool,)) or str(valeur) in ("True", "False"):
            texte, numerique = ("oui" if str(valeur) == "True" else "non"), \
                False
        elif manquant(valeur) or (isinstance(valeur, str) and valeur == ""):
            texte, numerique = TIRET, False
        elif isinstance(valeur, (int,)) or (
                isinstance(valeur, float) and float(valeur).is_integer()
                and abs(valeur) >= 10):
            texte, numerique = nombre(valeur, 0), True
        elif isinstance(valeur, float):
            texte, numerique = nombre(valeur, 3), True
        else:
            from app.libelles import remplacer_codes
            texte, numerique = _milliers(remplacer_codes(valeur)), False
        classe = ' class="n"' if numerique else ""
        return f"<td{classe}>{html.escape(texte)}</td>"

    tetes = "".join(
        (f'<th title="{html.escape(infobulles[c])}">' if c in infobulles
         else "<th>") + html.escape(entetes.get(c, c)) + "</th>"
        for c in df.columns)
    lignes = []
    for _, ligne in df.iterrows():
        classe = (' class="retenu"' if ligne_retenue is not None
                  and ligne_retenue(ligne) else "")
        lignes.append(f"<tr{classe}>" + "".join(
            cellule(c, ligne[c]) for c in df.columns) + "</tr>")
    return lexique.avec_infobulles(
        '<div class="tableau-conteneur"><table class="donnees"><thead><tr>'
        f"{tetes}</tr></thead><tbody>{''.join(lignes)}</tbody></table></div>")


def _milliers(texte):
    """Espace des milliers dans un texte (« 1395 arbres » -> « 1 395
    arbres ») ; les nombres décimaux et les années-plages sont laissés."""
    return re.sub(r"(?<![\d,.\-])\d{4,}(?![\d,.\-])",
                  lambda m: nombre(int(m.group(0)), 0), texte)


def pied_de_page():
    return f'<div class="pied">{html.escape(AVERTISSEMENT)}</div>'


def pourcent(d=1):
    return lambda v: nombre(v, d, pourcent=True)


def decimal(d=3):
    return lambda v: nombre(v, d)


def entier():
    return lambda v: nombre(v, 0)

