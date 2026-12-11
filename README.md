# Évaluation du risque et détection de la fraude en assurance automobile par apprentissage automatique interprétable

Projet réalisé dans le cadre du **Master en actuariat** (Institut du Risque et de l'Assurance du Mans, ESPRIT).

Le projet compare des méthodes actuarielles classiques (GLM de Poisson, régression logistique) à des modèles de *gradient boosting* (LightGBM, XGBoost, CatBoost) sur deux problèmes d'assurance automobile. Il mesure ce que coûte le choix d'un modèle facile à expliquer, en performance et en équité.

---

## Sommaire

1. [Objectifs](#objectifs)
2. [Principaux résultats](#principaux-résultats)
3. [Structure du dépôt](#structure-du-dépôt)
4. [Installation](#installation)
5. [Données](#données)
6. [Reproduire les résultats](#reproduire-les-résultats)
7. [Tableau de bord](#tableau-de-bord)
8. [Tests](#tests)
9. [Méthode et reproductibilité](#méthode-et-reproductibilité)
10. [Références](#références)

---

## Objectifs

| Objectif | Sujet | Données |
|---|---|---|
| **O1** | Tarification : modéliser la fréquence des sinistres, en tenant compte de la durée d'observation (exposition) | freMTPL2freq |
| **O2** | Détection de la fraude, avec très peu de fraudes dans les données (6 %) | fraud_oracle |
| **O3** | Interprétabilité (valeurs SHAP, dépendances partielles) et équité (âge, sexe) | les deux jeux |
| **O4** | Projet reproductible et tableau de bord de démonstration (Streamlit) | — |

---

## Principaux résultats

| Question | Tarification (freMTPL2freq) | Fraude (fraud_oracle) |
|---|---|---|
| Le boosting fait-il mieux ? | Oui, de peu : +0,77 point de déviance expliquée (IC à 95 % : 0,55 à 1,00) et +0,012 de Gini | Oui pour l'AP (+0,019) ; non démontré à 5 % d'inspection (25 fraudes trouvées contre 24) |
| D'où vient l'écart ? | Valeur exacte du bonus-malus, forme de l'effet de l'âge, quelques interactions | Interactions avec la responsabilité de l'assuré, si elle est connue |
| Modèle retenu | GLM de Poisson M2 (LightGBM M3 en challenger) | Régression logistique L1 (LightGBM B1 en challenger) |
| Équité | Tarif exact pour chaque classe d'âge | Aucun écart de fausses alertes selon le sexe ou l'âge ; sous-groupe « âge inconnu » à vérifier |

Autres constats :
- un bloc de **9 387 contrats aux sinistres faux** dans freMTPL2freq, corrigé grâce à freMTPL2sev (fréquence de référence : 7,38 % au lieu de 10,07 %) ;
- un indicateur métier, le **bonus-malus hors grille**, comble environ la moitié de l'écart entre le GLM et le boosting ;
- retirer l'âge ou ses variables substituts rend les modèles **à la fois moins performants et moins équitables**.

Le choix des modèles retenus est un **choix métier** (lisibilité, contraintes réglementaires), et non le meilleur score du test.

---

## Structure du dépôt

```text
projet-actuariat/
├── src/                          code du projet (fonctions et commandes)
│   ├── config.py                 graine aléatoire et chemins
│   ├── data_loader.py            chargement des données brutes
│   ├── eda_utils.py              fonctions des études exploratoires
│   ├── preparation_utils.py      fonctions communes de préparation
│   ├── prepare_frequence.py      préparation de freMTPL2freq
│   ├── prepare_fraude.py         préparation de fraud_oracle
│   ├── modeles_frequence.py      modèles de fréquence et réglage Optuna
│   ├── evaluation_frequence.py   évaluation sur le test (Gini, bootstrap, contrôles)
│   ├── modeles_fraude.py         modèles de fraude, réglage, calibration
│   ├── evaluation_fraude.py      évaluation de la fraude sur le test
│   ├── interpretabilite.py       valeurs SHAP, interactions, dépendances partielles
│   ├── explications.py           base commune des explications SHAP
│   ├── equite.py                 critères d'équité (P4, P5)
│   └── exporter_resultats.py     export des tableaux pour l'application
├── notebooks/
│   ├── etude_freMTPL2freq.ipynb        étude exploratoire de freMTPL2freq
│   ├── etude_fraud_oracle.ipynb        étude exploratoire de fraud_oracle
│   ├── analyse_complementaire.ipynb    vérification de quatre décisions
│   ├── 04_controle_preparation.ipynb   contrôle de la préparation (66 contrôles)
│   ├── 05_modelisation_frequence.ipynb modélisation de la fréquence (O1)
│   ├── 06_modelisation_fraude.ipynb    détection de la fraude (O2)
│   └── 07_interpretabilite_equite.ipynb interprétabilité et équité (O3)
├── app/                          tableau de bord Streamlit (O4)
│   ├── app.py                    point d'entrée
│   ├── onglet_*.py               un fichier par onglet
│   ├── calculs.py                calculs, sans Streamlit (testés)
│   ├── donnees.py                chargements mis en cache
│   ├── graphiques.py, style.py   graphiques et mise en forme
│   ├── libelles.py, lexique.py   libellés et définitions
│   ├── methodes.py               méthodes des intervalles
│   └── static/fonts/             polices (licence OFL)
├── tests/test_app.py             tests automatiques de l'application
├── models/                       hyperparamètres retenus par Optuna (JSON)
├── .streamlit/config.toml        thème de l'application
├── requirements.txt              dépendances directes, versions fixées
└── requirements-lock.txt         environnement complet, versions fixées
```

Les dossiers `data/`, `reports/` et le reste de `models/` ne sont pas versionnés. Ils sont recréés par les commandes de la section [Reproduire les résultats](#reproduire-les-résultats).

---

## Installation

Le projet a été testé avec **Python 3.12** sous Windows 11. Depuis la racine du projet :

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-lock.txt
```

**macOS / Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

- `requirements-lock.txt` reproduit exactement l'environnement testé sous Windows.
- `requirements.txt` fixe seulement les bibliothèques utilisées directement ; il convient aux autres systèmes.

---

## Données

Les données ne sont pas incluses dans le dépôt.

| Jeu | Contenu | Obtention |
|---|---|---|
| **freMTPL2freq** | 678 013 contrats de responsabilité civile automobile | Automatique : téléchargé depuis OpenML (identifiant 41214) au premier chargement, puis mis en cache dans `data/raw/` |
| **freMTPL2sev** | Une ligne par sinistre ; sert seulement à vérifier le nombre de sinistres | Automatique : OpenML (identifiant 41215) |
| **fraud_oracle** | 15 420 déclarations de sinistres (1994-1996), dont 923 fraudes | Manuelle : voir ci-dessous |

Pour **fraud_oracle** :
1. ouvrir la page Kaggle [Vehicle Insurance Claim Fraud Detection](https://www.kaggle.com/datasets/shivamb/vehicle-claim-fraud-detection) (un compte est requis) ;
2. télécharger et décompresser l'archive ;
3. copier `fraud_oracle.csv` dans `data/raw/`.

Une connexion Internet est nécessaire au premier lancement seulement.

---

## Reproduire les résultats

Toutes les commandes se lancent depuis la racine du projet, avec l'environnement activé, **dans cet ordre**.

| Étape | Commande | Durée indicative |
|---|---|---|
| 1. Préparation des données | `python -m src.prepare_frequence` puis `python -m src.prepare_fraude` | 4 min |
| 2. Contrôle de la préparation | notebook `04_controle_preparation.ipynb` | — |
| 3. Réglage des boostings de fréquence *(facultatif)* | `python -m src.modeles_frequence reglage` | plusieurs heures |
| 4. Modélisation de la fréquence | notebook `05_modelisation_frequence.ipynb` | 45 min |
| 5. Réglage des boostings de fraude *(facultatif)* | `python -m src.modeles_fraude reglage` | 50 min |
| 6. Détection de la fraude | notebook `06_modelisation_fraude.ipynb` | 6 min |
| 7. Interactions SHAP | `python -m src.interpretabilite interactions` | 6 min |
| 8. Interprétabilité et équité | notebook `07_interpretabilite_equite.ipynb` | 15 min |
| 9. Export pour l'application | `python -m src.exporter_resultats` | — |

**Réglage Optuna (étapes 3 et 5).** Les hyperparamètres retenus sont déjà fournis dans `models/hyperparametres_*.json`. Ces deux étapes ne sont donc nécessaires que pour refaire la recherche. Elle enregistre chaque essai dans une base, et reprend où elle s'est arrêtée si elle est interrompue.

**Exécuter un notebook en ligne de commande :**

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/05_modelisation_frequence.ipynb
```

**Manque de mémoire.** Si l'exécution s'arrête (« Kernel died » ou `MemoryError`), limiter numpy à un seul fil de calcul avant de relancer :
`$env:OPENBLAS_NUM_THREADS = "1"` (PowerShell) ou `export OPENBLAS_NUM_THREADS=1` (macOS, Linux).

Les études exploratoires (`etude_*.ipynb`, `analyse_complementaire.ipynb`) ne sont pas nécessaires à la chaîne de modélisation : elles documentent les constats qui ont guidé la préparation.

---

## Tableau de bord

Après les étapes 1 à 9 :

```bash
streamlit run app/app.py
```

Le tableau de bord s'adresse à un lecteur expert (par exemple un jury d'actuariat). Il lit les modèles et les résultats sans rien recalculer.

| Onglet | Contenu |
|---|---|
| **Synthèse** | Les trois chiffres clés avec leurs intervalles, et les conclusions de O1 à O4 |
| **Tarification** | Fréquences prédites par M2 et M3 pour un contrat du test ou saisi à la main ; explications côte à côte ; décomposition « fréquence de référence × relativités » |
| **Fraude** | Probabilités calibrées de L1 et B1, rang et décision ; règles d'expert ; seuil d'alerte selon les coûts |
| **Comparaison** | Modèle retenu contre challenger, avec les intervalles du bootstrap ; courbes de Lorenz et précision-rappel |
| **Équité** | Critères P4 et P5, graphiques par groupe, groupe « âge inconnu » |
| **Lexique** | 45 définitions courtes (déviance, Gini, AP, SHAP, calibration…) |

Un onglet s'ouvre directement avec `?onglet=synthese`, `tarification`, `fraude`, `comparaison`, `equite` ou `lexique`.

---

## Tests

```bash
python -m unittest tests/test_app.py -v
```

Les 23 tests (environ 80 secondes) vérifient que :
- les prédictions de l'application sont égales à celles des notebooks, à 10⁻⁹ près (M2, M3, L1, B1 et une saisie à la main) ;
- chaque explication respecte « point de départ + somme des valeurs SHAP = prédiction », à 10⁻⁹ près ;
- l'écran n'affiche aucun nom de colonne technique ni valeur brute, et chaque terme du lexique a une infobulle ;
- chaque onglet fonctionne, y compris dans les cas particuliers (âge inconnu, bonus-malus hors grille, version secondaire).

---

## Méthode et reproductibilité

- **Le test n'est ouvert qu'une seule fois.** Tous les choix (variables, hyperparamètres, seuils) sont faits par validation croisée à 5 plis sur l'apprentissage, puis figés.
- **Chaque écart a son intervalle de confiance**, obtenu par bootstrap apparié.
- **Aucune fuite d'information** : toutes les règles qui dépendent des données sont apprises sur l'apprentissage seul ; les variables connues trop tard sont écartées.
- **Graine aléatoire** fixée à 42 (`src/config.py`), **chemins** relatifs à la racine du projet, **versions** figées dans les fichiers `requirements`.
- **Données brutes** jamais modifiées : toutes les sorties sont écrites dans des dossiers séparés.

---

## Références

- Noll, A., Salzmann, R. et Wüthrich, M. V. (2018). *Case Study: French Motor Third-Party Liability Claims*. SSRN.
- Dutang, C. et Charpentier, A. *CASdatasets: Insurance datasets* (freMTPL2freq, freMTPL2sev).
- Kaggle. *Vehicle Insurance Claim Fraud Detection* (fraud_oracle).
- Ke, G. et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. *NeurIPS*.
- Lundberg, S. M. et Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.
- Akiba, T. et al. (2019). Optuna: A next-generation hyperparameter optimization framework. *KDD*.
