"""Tests de l'application (étape O4).

Lancement, depuis la racine du projet :
    python -m unittest tests/test_app.py -v
(pytest les exécute aussi : pytest tests/test_app.py)
"""

import html
import os
import re
import sys
import unittest
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from app import calculs  # noqa: E402
from src import explications as ex  # noqa: E402
from src.config import PROCESSED_DIR  # noqa: E402

TOLERANCE = 1e-9


class CoherenceModeles(unittest.TestCase):
    """1. Les prédictions calculées par le code de l'application sont
    celles enregistrées à la fin des étapes O1 et O2."""

    @classmethod
    def setUpClass(cls):
        cls.glm, cls.boost = calculs.charger_tarif_test()
        cls.m2, cls.m3 = calculs.charger_modeles_tarif()
        cls.pred_freq = pd.read_parquet(
            PROCESSED_DIR / "predictions_freq_test.parquet").set_index(
            "IDpol")
        rng = np.random.default_rng(42)
        cls.positions = rng.choice(len(cls.glm), 100, replace=False)

    def test_frequences_m2_m3(self):
        glm = self.glm.iloc[self.positions]
        boost = self.boost.iloc[self.positions]
        p2, p3 = calculs.predire_tarif(self.m2, self.m3, glm, boost)
        attendu = self.pred_freq.loc[glm["IDpol"]]
        np.testing.assert_allclose(p2, attendu["freq_M2"], rtol=0,
                                   atol=TOLERANCE)
        np.testing.assert_allclose(p3, attendu["freq_M3"], rtol=0,
                                   atol=TOLERANCE)

    def test_probabilites_l1_b1(self):
        test, _ = calculs.charger_fraude_test()
        modeles, calibrateurs, _ = calculs.charger_modeles_fraude()
        enregistre = pd.read_parquet(
            PROCESSED_DIR / "predictions_fraude_test.parquet")
        assert enregistre["id_ligne"].equals(test["id_ligne"])
        positions = np.random.default_rng(42).choice(len(test), 100,
                                                     replace=False)
        echantillon = test.iloc[positions]
        for version in ("principale", "secondaire"):
            scores = calculs.scores_fraude(modeles, calibrateurs,
                                           echantillon, version)
            for code in ("L1", "B1"):
                np.testing.assert_allclose(
                    scores[code]["proba"],
                    enregistre[f"proba_{code}_{version}"].iloc[positions],
                    rtol=0, atol=TOLERANCE)

    def test_encodage_saisie(self):
        """Un contrat saisi par ses valeurs d'origine est encodé comme le
        test (règles enregistrées, src.prepare_frequence)."""
        from src.data_loader import load_fremtpl2freq

        brut = load_fremtpl2freq().set_index("IDpol")
        ids = self.glm["IDpol"].iloc[self.positions[:50]]
        saisie = brut.loc[ids, calculs.SAISIE].reset_index()
        glm, boost = calculs.encoder_saisie(
            saisie, calculs.variables_tarif(), self.glm, self.boost)
        p2, p3 = calculs.predire_tarif(self.m2, self.m3, glm, boost)
        attendu = self.pred_freq.loc[ids]
        np.testing.assert_allclose(p2, attendu["freq_M2"], rtol=0,
                                   atol=TOLERANCE)
        np.testing.assert_allclose(p3, attendu["freq_M3"], rtol=0,
                                   atol=TOLERANCE)


class Tarif(unittest.TestCase):
    """2. Relativités, intervalle de M2, bonus-malus hors grille,
    divergence M2 / M3."""

    @classmethod
    def setUpClass(cls):
        cls.glm, cls.boost = calculs.charger_tarif_test()
        cls.m2, cls.m3 = calculs.charger_modeles_tarif()

    def test_produit_relativites_m2(self):
        for k in np.random.default_rng(7).choice(len(self.glm), 20,
                                                 replace=False):
            ligne = self.glm.iloc[[k]]
            table = calculs.decomposition_m2(self.m2, ligne)
            prediction = float(self.m2.predict_frequence(ligne)[0])
            self.assertAlmostEqual(float(np.prod(table["relativite"])),
                                   prediction, delta=TOLERANCE)

    def test_intervalle_m2_methode_delta(self):
        """Intervalle de M2 : encadre la prédiction, égal au calcul direct
        xᵀ(φΣ)x, plus large avec φ > 1 qu'avec φ = 1 dans le rapport √φ."""
        phi = calculs.dispersion_m2()
        covariance = self.m2.resultat.cov_params().to_numpy()
        for k in np.random.default_rng(3).choice(len(self.glm), 10,
                                                 replace=False):
            ligne = self.glm.iloc[[k]]
            prediction = float(self.m2.predict_frequence(ligne)[0])
            bas, haut = calculs.intervalle_m2(self.m2, ligne, phi)
            self.assertLess(bas, prediction)
            self.assertLess(prediction, haut)
            x = self.m2._matrice(ligne).to_numpy()[0]
            ecart_type = np.sqrt(x @ (phi * covariance) @ x)
            self.assertAlmostEqual((np.log(haut) - np.log(bas)) / 2,
                                   1.959963984540054 * ecart_type,
                                   delta=1e-9)
            bas1, haut1 = calculs.intervalle_m2(self.m2, ligne, 1.0)
            self.assertAlmostEqual(np.log(haut / bas) / np.log(haut1 / bas1),
                                   np.sqrt(phi), delta=1e-9)

    def test_bonus_malus_hors_grille(self):
        self.assertFalse(calculs.statut_bonus_malus(64)["hors_grille"])
        self.assertTrue(calculs.statut_bonus_malus(62)["hors_grille"])
        self.assertFalse(calculs.statut_bonus_malus(150)["hors_grille"])
        self.assertTrue(calculs.statut_bonus_malus(150)["malus"])

    def test_divergence_m2_m3(self):
        self.assertTrue(calculs.divergence(0.10, 0.14))
        self.assertFalse(calculs.divergence(0.10, 0.12))
        self.assertTrue(calculs.divergence(0.10, 0.06))


class BaseCommune(unittest.TestCase):
    """3. Les quatre explications partent du même point (moyenne
    d'apprentissage sur l'échelle du lien) : base + Σφ = log de la
    prédiction (log de la cote en fraude) ; pour M2 et L1, φ = valeurs de
    shap.LinearExplainer."""

    @classmethod
    def setUpClass(cls):
        cls.glm, cls.boost = calculs.charger_tarif_test()
        cls.m2, cls.m3 = calculs.charger_modeles_tarif()
        cls.train_m2 = ex.charger_train_m2()
        cls.ref_m2 = ex.reference_m2(cls.m2, cls.train_m2)
        cls.test, _ = calculs.charger_fraude_test()
        cls.modeles, _, _ = calculs.charger_modeles_fraude()
        cls.train_fraude = pd.read_parquet(
            PROCESSED_DIR / "fraude_train.parquet")
        cls.ref_l1 = {v: ex.reference_l1(cls.modeles[("L1", v)],
                                         cls.train_fraude)
                      for v in ("principale", "secondaire")}
        cls.lignes_tarif = np.random.default_rng(11).choice(
            len(cls.glm), 25, replace=False)
        cls.lignes_fraude = np.random.default_rng(11).choice(
            len(cls.test), 25, replace=False)

    def test_somme_m2(self):
        for k in self.lignes_tarif:
            ligne = self.glm.iloc[[k]]
            base, phi, _ = ex.shap_m2(self.m2, ligne, self.ref_m2)
            self.assertAlmostEqual(
                base + phi.sum(),
                float(np.log(self.m2.predict_frequence(ligne)[0])),
                delta=TOLERANCE)

    def test_somme_m3(self):
        for k in self.lignes_tarif:
            ligne = self.boost.iloc[[k]]
            base, phi = ex.shap_m3(self.m3, ligne)
            self.assertAlmostEqual(
                base + phi.sum(),
                float(np.log(self.m3.predict_frequence(ligne)[0])),
                delta=TOLERANCE)

    def test_somme_l1_b1(self):
        for version in ("principale", "secondaire"):
            l1 = self.modeles[("L1", version)]
            b1 = self.modeles[("B1", version)]
            for k in self.lignes_fraude:
                ligne = self.test.iloc[[k]]
                base, phi, _ = ex.shap_l1(l1, ligne, self.ref_l1[version])
                self.assertAlmostEqual(
                    base + phi.sum(),
                    float(ex.logit(l1.predict_score(ligne))[0]),
                    delta=TOLERANCE)
                base, phi = ex.shap_b1(b1, ligne)
                self.assertAlmostEqual(
                    base + phi.sum(),
                    float(ex.logit(b1.predict_score(ligne))[0]),
                    delta=TOLERANCE)

    def test_base_moyenne_apprentissage(self):
        """Base de M2 et de L1 = moyenne du prédicteur linéaire sur
        l'apprentissage."""
        eta = []
        for debut in range(0, len(self.train_m2), 100_000):
            paquet = self.train_m2.iloc[debut:debut + 100_000]
            eta.append(np.log(self.m2.predict_frequence(paquet)))
        self.assertAlmostEqual(self.ref_m2["base"],
                               float(np.mean(np.concatenate(eta))),
                               delta=TOLERANCE)
        for version, ref in self.ref_l1.items():
            l1 = self.modeles[("L1", version)]
            self.assertAlmostEqual(
                ref["base"],
                float(np.mean(ex.logit(l1.predict_score(
                    self.train_fraude)))), delta=1e-8)

    def test_shap_linear_explainer(self):
        """φ par colonne de M2 et de L1 = shap.LinearExplainer (fond :
        moyenne d'apprentissage) ; regroupement par variable sans perte
        (interactions partagées entre leurs deux variables)."""
        import shap

        cas = [(self.m2, self.m2._matrice, self.m2.resultat.params,
                self.ref_m2, self.glm, self.lignes_tarif[:8],
                lambda c: ex.ORIGINE_TARIF[c.split("[")[0]],
                lambda m, l, r: ex.shap_m2(m, l, r))]
        for version in ("principale", "secondaire"):
            l1 = self.modeles[("L1", version)]
            cas.append((l1, l1.encodage.transform, l1.coefficients,
                        self.ref_l1[version], self.test,
                        self.lignes_fraude[:8], ex.origine_fraude,
                        lambda m, l, r: ex.shap_l1(m, l, r)))
        for (modele, matrice, beta, ref, donnees, lignes, origine,
             fonction) in cas:
            moyennes = ref["moyennes"].drop("constante", errors="ignore")
            coef = beta.reindex(moyennes.index).to_numpy()
            constante = (float(beta["constante"]) if "constante"
                         in beta.index else
                         float(modele.modele.intercept_[0]))
            explicateur = shap.LinearExplainer(
                (coef, constante),
                (moyennes.to_numpy(), np.eye(len(moyennes))))
            self.assertAlmostEqual(float(explicateur.expected_value),
                                   ref["base"], delta=TOLERANCE)
            for k in lignes:
                ligne = donnees.iloc[[k]]
                _, phi, colonnes = fonction(modele, ligne, ref)
                x = matrice(ligne)[moyennes.index].to_numpy()
                valeurs = np.asarray(explicateur.shap_values(x))[0]
                np.testing.assert_allclose(
                    colonnes.reindex(moyennes.index).to_numpy(), valeurs,
                    rtol=0, atol=TOLERANCE)
                self.assertAlmostEqual(phi.sum(), valeurs.sum(),
                                       delta=TOLERANCE)
                # Variables hors interaction : somme de leurs colonnes.
                interactions = {"DrivAge", "BonusMalus", "BasePolicy",
                                "Fault"}
                hors = colonnes[[c for c in colonnes.index if "×" not in c]]
                for variable, valeur in hors.groupby(origine).sum().items():
                    if variable not in interactions:
                        self.assertAlmostEqual(phi[variable], valeur,
                                               delta=TOLERANCE)

    def test_ordre_commun(self):
        """Même ordre de variables pour les deux modèles d'un problème
        (|φ| du modèle retenu décroissant)."""
        k = self.lignes_tarif[0]
        _, _, table = calculs.explications_tarif(
            self.m2, self.m3, self.glm.iloc[[k]], self.boost.iloc[[k]],
            self.ref_m2)
        self.assertEqual(sorted(table["code"]), sorted(
            ex.ORIGINE_TARIF[v] for v in self.m2.variables))
        self.assertFalse(table[["M2", "M3"]].isna().any().any())
        self.assertTrue(table["M2"].abs().is_monotonic_decreasing)
        version = "principale"
        k = self.lignes_fraude[0]
        _, _, table = calculs.explications_fraude(
            self.modeles[("L1", version)], self.modeles[("B1", version)],
            self.test.iloc[[k]], self.ref_l1[version])
        self.assertTrue(table["L1"].dropna().abs()
                        .is_monotonic_decreasing)
        self.assertGreaterEqual(len(table.dropna()), 17)


# --------------------------------------------------------------------------
# Écran : libellés, format, infobulles
# --------------------------------------------------------------------------
def textes_visibles(noeud, sortie):
    """Textes visibles de l'arbre AppTest : HTML sans balises ni
    attributs, Markdown, libellés et options des widgets (les infobulles
    help et title sont exclues)."""
    proto = getattr(noeud, "proto", None)
    for attr in ("body", "label", "placeholder"):
        valeur = getattr(proto, attr, None) if proto is not None else None
        if isinstance(valeur, str) and valeur and "<style>" not in valeur:
            sortie.append(html.unescape(re.sub(r"<[^>]+>", " ", valeur)))
    options = getattr(noeud, "options", None)
    if options is not None and not callable(options):
        sortie.extend(str(o) for o in options)
    for enfant in getattr(noeud, "children", {}).values():
        textes_visibles(enfant, sortie)
    return sortie


def blocs_html(app):
    return [h.proto.body for h in app.get("html")
            if "<style>" not in h.proto.body]


class Ecran(unittest.TestCase):
    """4. Libellés, format français et infobulles, sur tous les onglets
    et sur les cas particuliers (âge inconnu, version secondaire,
    saisie)."""

    @classmethod
    def setUpClass(cls):
        from streamlit.testing.v1 import AppTest

        from app import libelles

        cls.codes = libelles.CODES_INTERDITS
        app = AppTest.from_file(str(RACINE / "app" / "app.py"),
                                default_timeout=600)
        app.run()
        assert not app.exception, [e.value for e in app.exception]
        cls.textes = textes_visibles(app._tree, [])
        cls.blocs = blocs_html(app)
        app.selectbox(key="raccourci").set_value("age_inconnu").run()
        app.selectbox(key="version").set_value("secondaire").run()
        app.radio(key="mode_tarif").set_value("saisie").run()
        assert not app.exception, [e.value for e in app.exception]
        cls.textes += textes_visibles(app._tree, [])
        cls.blocs += blocs_html(app)

    def test_aucun_nom_de_code(self):
        motif = re.compile(r"(?<![\w])(" + "|".join(
            re.escape(c) for c in self.codes) + r")(?![\w])")
        trouves = sorted({m.group(0) for t in self.textes
                          for m in motif.finditer(t)})
        self.assertEqual(trouves, [])

    def test_format_francais(self):
        """Pas de « None », « nan », ni de point décimal à l'écran."""
        texte = "\n".join(self.textes)
        self.assertNotRegex(texte, r"\bNone\b")
        self.assertNotRegex(texte, r"\bnan\b")
        # Les numéros de section (« section 3.4 ») ne sont pas des nombres.
        decimaux = [m.group(0) for t in self.textes
                    for m in re.finditer(r".{0,30}\d\.\d.{0,10}", re.sub(
                        r"sections? \d+\.\d+( et \d+\.\d+)?", "", t))]
        self.assertEqual(decimaux, [])

    def test_infobulles(self):
        """Chaque terme du lexique présent dans un bloc a son infobulle
        dans ce bloc."""
        from app import lexique

        # La page Lexique contient les définitions elles-mêmes.
        manquants = {cle for bloc in self.blocs
                     if 'class="lexique"' not in bloc
                     for cle in lexique.termes_sans_infobulle(bloc)}
        self.assertEqual(manquants, set())

    def test_lexique(self):
        from app import lexique

        texte = " ".join(self.textes)
        for cle in ("deviance", "gini", "ap", "cote", "quasi_poisson",
                    "methode_delta", "shap", "relativite", "calibration",
                    "bootstrap", "p4", "p5"):
            self.assertIn(lexique.DEFINITIONS[cle][0], texte)


class Fumee(unittest.TestCase):
    """5. L'application s'exécute sans exception, onglet par onglet ;
    barre latérale sans réglage ; un seul menu des méthodes par onglet."""

    ONGLETS = ["Synthèse", "Tarification", "Fraude",
               "Comparaison des modèles", "Équité", "Lexique"]

    @classmethod
    def setUpClass(cls):
        from streamlit.testing.v1 import AppTest

        cls.AppTest = AppTest

    def lancer(self, **parametres):
        app = self.AppTest.from_file(str(RACINE / "app" / "app.py"),
                                     default_timeout=600)
        for cle, valeur in parametres.items():
            app.query_params[cle] = valeur
        app.run()
        self.assertEqual(len(app.exception), 0,
                         [e.value for e in app.exception])
        return app

    @staticmethod
    def textes(app):
        """Texte des blocs HTML, sans balises (infobulles comprises)."""
        texte = re.sub(r"<[^>]+>", "", " ".join(blocs_html(app)))
        return re.sub(r"\s+", " ", html.unescape(texte))

    def test_chaque_onglet(self):
        for onglet in ("synthese", "tarification", "fraude", "comparaison",
                       "equite", "lexique"):
            with self.subTest(onglet=onglet):
                app = self.lancer(onglet=onglet)
                self.assertEqual([t.label for t in app.tabs], self.ONGLETS)
                self.assertIn("Ne pas utiliser pour des décisions "
                              "réelles", self.textes(app))

    def test_un_seul_menu_methodes_par_onglet(self):
        app = self.lancer()
        for onglet in app.tabs:
            menus = [e for e in onglet.expander
                     if e.label == "Méthodes des intervalles"]
            self.assertLessEqual(len(menus), 1, onglet.label)
        self.assertEqual(len([e for e in app.expander
                              if e.label == "Méthodes des intervalles"]), 5)

    def test_barre_laterale_sans_reglage(self):
        app = self.lancer()
        for genre in ("radio", "selectbox", "number_input", "slider",
                      "select_slider", "checkbox", "toggle", "text_input",
                      "multiselect", "button"):
            self.assertEqual(len(getattr(app.sidebar, genre)), 0, genre)

    def test_age_inconnu(self):
        app = self.lancer(onglet="fraude", declaration="age_inconnu")
        textes = self.textes(app)
        self.assertIn("Âge inconnu : l'outil surestime le risque", textes)
        self.assertIn("Vérification des données d'abord", textes)

    def test_saisie_hors_grille(self):
        app = self.lancer(onglet="tarification")
        app.radio(key="mode_tarif").set_value("saisie").run()
        app.number_input(key="BonusMalus").set_value(62).run()
        self.assertEqual(len(app.exception), 0)
        self.assertIn("hors grille, sinistre récent probable",
                      self.textes(app))

    def test_textes_demandes(self):
        textes = self.textes(self.lancer())
        for attendu in (
                "Point de départ : prédiction moyenne d'apprentissage",
                "Point de départ : score brut moyen d'apprentissage",
                "Coût relatif",
                "le hasard seul produirait au plus",
                "écarts signalés si l'on retire les variables substituts",
                "Relativité 1,000 = client dans la classe de référence"):
            self.assertIn(attendu, textes)


if __name__ == "__main__":
    unittest.main()
