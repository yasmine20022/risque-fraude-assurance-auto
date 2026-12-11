"""Configuration globale : graine aléatoire et chemins du projet.

Les chemins sont construits à partir de l'emplacement de ce fichier : le projet
fonctionne quel que soit le dossier où il est cloné et le dossier depuis lequel
le code est lancé.
"""

from pathlib import Path

# Graine unique, à réutiliser pour tout tirage aléatoire du projet.
SEED = 42

# Dossiers du projet
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Fichiers de données brutes
FREMTPL2FREQ_CSV = RAW_DIR / "freMTPL2freq.csv"
FRAUD_CSV = RAW_DIR / "fraud_oracle.csv"

# Page Kaggle du jeu de fraude (téléchargement manuel, compte requis)
FRAUD_KAGGLE_URL = (
    "https://www.kaggle.com/datasets/shivamb/vehicle-claim-fraud-detection"
)

# Identifiant OpenML de freMTPL2freq
FREMTPL2FREQ_OPENML_ID = 41214

# freMTPL2sev : une ligne par sinistre (IDpol, ClaimAmount)
FREMTPL2SEV_CSV = RAW_DIR / "freMTPL2sev.csv"
FREMTPL2SEV_OPENML_ID = 41215
