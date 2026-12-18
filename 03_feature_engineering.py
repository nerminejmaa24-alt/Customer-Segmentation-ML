
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.preprocessing import StandardScaler

# ==========================================
# ETAPE 1 : CHARGEMENT DES DONNEES
# ==========================================

print("\n=== ETAPE 1 : CHARGEMENT ===")

df = pd.read_csv("outputs/customers_eda.csv")

print("Dimensions initiales :", df.shape)
print(df.head())


# ==========================================
# ETAPE 2 : CREATION DE VARIABLES
# ==========================================

print("\n=== ETAPE 2 : CREATION DE VARIABLES ===")

df["Age"] = 2026 - df["Year_Birth"]
df["Children"] = df["Kidhome"] + df["Teenhome"]

print(df[["Age", "Children"]].head())


# ==========================================
# ETAPE 3 : SELECTION DES VARIABLES
# ==========================================

print("\n=== ETAPE 3 : SELECTION ===")

from segmentation_utils import FEATURES as features
X = df[features].copy()

print("Variables selectionnees :", features)
print(X.head())


# ==========================================
# ETAPE 4 : VERIFICATION
# ==========================================

print("\n=== ETAPE 4 : VERIFICATION ===")

X = X.apply(pd.to_numeric, errors="coerce")

print("Valeurs manquantes :")
print(X.isnull().sum())

if X.isnull().any().any():
    raise ValueError("Des valeurs manquantes existent.")

if not np.isfinite(X.to_numpy()).all():
    raise ValueError("Des valeurs infinies existent.")

print("Verification terminee.")


# ==========================================
# ETAPE 5 : NORMALISATION
# ==========================================

print("\n=== ETAPE 5 : NORMALISATION ===")

scaler = StandardScaler()

X_scaled_array = scaler.fit_transform(X)

X_scaled = pd.DataFrame(
    X_scaled_array,
    columns=features,
    index=df.index
)

print(X_scaled.head())

print("\nMoyennes apres normalisation :")
print(X_scaled.mean().round(4))

print("\nEcarts-types apres normalisation :")
print(X_scaled.std(ddof=0).round(4))


# ==========================================
# ETAPE 6 : SAUVEGARDE
# ==========================================

print("\n=== ETAPE 6 : SAUVEGARDE ===")

Path("outputs").mkdir(parents=True, exist_ok=True)

X_scaled.to_csv(
    "outputs/customers_scaled.csv",
    index=False
)

df.to_csv(
    "outputs/customers_features.csv",
    index=False
)

joblib.dump(
    scaler,
    "outputs/scaler.pkl"
)

print("\n===================================")
print("PREPARATION TERMINEE AVEC SUCCES !")
print("===================================")

print("Clients prepares :", len(X_scaled))
print("Nombre de variables :", len(features))
print("Fichier : outputs/customers_scaled.csv")
print("Fichier : outputs/customers_features.csv")
print("Fichier : outputs/scaler.pkl")

