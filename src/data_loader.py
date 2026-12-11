"""Chargement des données brutes du projet.

Ce module ne fait que lire les données : aucun nettoyage n'est appliqué ici, et
un fichier déjà présent dans data/raw/ n'est jamais réécrit.
"""

import pandas as pd

from src.config import (
    FRAUD_CSV,
    FRAUD_KAGGLE_URL,
    FREMTPL2FREQ_CSV,
    FREMTPL2FREQ_OPENML_ID,
    FREMTPL2SEV_CSV,
    FREMTPL2SEV_OPENML_ID,
)


def load_fremtpl2sev() -> pd.DataFrame:
    """Charge freMTPL2sev (une ligne par sinistre : IDpol, ClaimAmount).

    Si data/raw/freMTPL2sev.csv existe, il est simplement lu. Sinon, le jeu
    est téléchargé une fois depuis OpenML (identifiant 41215) puis mis en
    cache dans ce fichier, qui n'est ensuite plus jamais réécrit.

    Returns:
        Le jeu de données brut, une ligne par sinistre.
    """
    if FREMTPL2SEV_CSV.exists():
        return pd.read_csv(FREMTPL2SEV_CSV)

    # Import local : scikit-learn n'est nécessaire que pour ce téléchargement.
    from sklearn.datasets import fetch_openml

    FREMTPL2SEV_CSV.parent.mkdir(parents=True, exist_ok=True)
    bunch = fetch_openml(data_id=FREMTPL2SEV_OPENML_ID, as_frame=True)
    bunch.frame.to_csv(FREMTPL2SEV_CSV, index=False)
    return pd.read_csv(FREMTPL2SEV_CSV)


def load_fraud() -> pd.DataFrame:
    """Charge fraud_oracle.csv (déclarations de sinistres et fraude constatée).

    Returns:
        Le jeu de données brut, une ligne par déclaration de sinistre.

    Raises:
        FileNotFoundError: si le fichier n'est pas dans data/raw/. Il doit être
            téléchargé manuellement, car Kaggle exige un compte.
    """
    if not FRAUD_CSV.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {FRAUD_CSV}\n"
            "Ce jeu de données doit être téléchargé manuellement :\n"
            f"  1. ouvrir {FRAUD_KAGGLE_URL} (compte Kaggle requis) ;\n"
            "  2. télécharger et décompresser l'archive ;\n"
            f"  3. copier fraud_oracle.csv dans {FRAUD_CSV.parent}."
        )
    return pd.read_csv(FRAUD_CSV)


def load_fremtpl2freq() -> pd.DataFrame:
    """Charge freMTPL2freq (fréquence des sinistres automobile).

    Si data/raw/freMTPL2freq.csv existe, il est simplement lu. Sinon, le jeu
    est téléchargé une fois depuis OpenML (identifiant 41214) puis mis en
    cache dans ce fichier.

    Returns:
        Le jeu de données brut, une ligne par contrat.
    """
    if FREMTPL2FREQ_CSV.exists():
        return pd.read_csv(FREMTPL2FREQ_CSV)

    # Import local : scikit-learn n'est nécessaire que pour ce téléchargement.
    from sklearn.datasets import fetch_openml

    FREMTPL2FREQ_CSV.parent.mkdir(parents=True, exist_ok=True)
    bunch = fetch_openml(data_id=FREMTPL2FREQ_OPENML_ID, as_frame=True)
    bunch.frame.to_csv(FREMTPL2FREQ_CSV, index=False)
    # Relecture depuis le CSV : le premier appel et les suivants renvoient
    # ainsi exactement les mêmes types de colonnes.
    return pd.read_csv(FREMTPL2FREQ_CSV)
