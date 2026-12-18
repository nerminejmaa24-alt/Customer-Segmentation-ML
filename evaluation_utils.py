"""Données et prétraitement communs à la validation croisée et au test final."""
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import pandas as pd

from segmentation_utils import FEATURES, OUTPUTS, RANDOM_STATE, MARKETING_K, SOURCE





def load_evaluation_split():
    data = pd.read_csv(OUTPUTS / "customers_features.csv", usecols=["ID", *FEATURES])
    source = SOURCE
    original = pd.read_csv(source, sep="\t", usecols=["ID", "Income"])
    original = original.drop_duplicates("ID").set_index("ID")
    # Rétablit les revenus manquants avant l'imputation propre à chaque entraînement.
    data["Income"] = data["ID"].map(pd.to_numeric(original["Income"], errors="coerce"))
    return train_test_split(data, test_size=0.20, random_state=RANDOM_STATE)


def make_preprocessor():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).set_output(
        transform="pandas"
    )
