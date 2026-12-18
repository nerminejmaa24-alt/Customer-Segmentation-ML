
import pandas as pd
from pathlib import Path

# ==========================================
# ETAPE 1 : CHARGEMENT DES DONNEES
# ==========================================

df = pd.read_csv("data/marketing_campaign.csv", sep="\t")

print("\n=== ETAPE 1 : CHARGEMENT ===")
print("Dimensions initiales :", df.shape)
print(df.head())


# ==========================================
# ETAPE 2 : EXPLORATION DES DONNEES
# ==========================================

print("\n=== ETAPE 2 : EXPLORATION ===")

print("\nInformations :")
df.info()

print("\nStatistiques descriptives :")
print(df.describe())


# ==========================================
# ETAPE 3 : VALEURS MANQUANTES
# ==========================================

print("\n=== ETAPE 3 : VALEURS MANQUANTES ===")

print("Avant traitement :")
print(df.isnull().sum())

# Convertir les revenus en valeurs numeriques
df["Income"] = pd.to_numeric(df["Income"], errors="coerce")

# Remplacer les revenus manquants par la mediane
df["Income"] = df["Income"].fillna(df["Income"].median())

print("\nApres traitement :")
print(df.isnull().sum())


# ==========================================
# ETAPE 4 : DOUBLONS
# ==========================================

print("\n=== ETAPE 4 : DOUBLONS ===")

print("Doublons complets :", df.duplicated().sum())
print("ID dupliques :", df["ID"].duplicated().sum())

# Supprimer les lignes identiques
df = df.drop_duplicates()

# Supprimer les identifiants repetes
df = df.drop_duplicates(subset=["ID"], keep="first")

print("Doublons restants :", df.duplicated().sum())
print("ID dupliques restants :", df["ID"].duplicated().sum())


# ==========================================
# ETAPE 5 : CORRECTION DES TYPES
# ==========================================

print("\n=== ETAPE 5 : TYPES DE DONNEES ===")

# Convertir les dates
df["Dt_Customer"] = pd.to_datetime(
    df["Dt_Customer"],
    format="%d-%m-%Y",
    errors="coerce"
)

# Convertir les annees de naissance
df["Year_Birth"] = pd.to_numeric(
    df["Year_Birth"],
    errors="coerce"
)

print(df.dtypes)


# ==========================================
# ETAPE 6 : DETECTION DES OUTLIERS
# ==========================================

print("\n=== ETAPE 6 : VALEURS ABERRANTES ===")

Q1 = df["Income"].quantile(0.25)
Q3 = df["Income"].quantile(0.75)

IQR = Q3 - Q1

borne_inf = Q1 - 1.5 * IQR
borne_sup = Q3 + 1.5 * IQR

outliers = df[
    (df["Income"] < borne_inf) |
    (df["Income"] > borne_sup)
].copy()

print("Borne inferieure :", borne_inf)
print("Borne superieure :", borne_sup)
print("Nombre de revenus atypiques :", len(outliers))


# ==========================================
# ETAPE 7 : CREATION DE VARIABLES
# ==========================================

print("\n=== ETAPE 7 : NOUVELLES VARIABLES ===")

# Calculer les depenses totales
df["Total_Spending"] = (
    df["MntWines"] +
    df["MntFruits"] +
    df["MntMeatProducts"] +
    df["MntFishProducts"] +
    df["MntSweetProducts"] +
    df["MntGoldProds"]
)

# Calculer le nombre total d'achats
df["Total_Purchases"] = (
    df["NumWebPurchases"] +
    df["NumCatalogPurchases"] +
    df["NumStorePurchases"]
)

print(df[["Total_Spending", "Total_Purchases"]].head())


# ==========================================
# ETAPE 8 : SAUVEGARDE INTERMEDIAIRE
# ==========================================

print("\n=== ETAPE 8 : SAUVEGARDE INTERMEDIAIRE ===")

Path("outputs").mkdir(parents=True, exist_ok=True)

df.to_csv(
    "outputs/customers_intermediate.csv",
    index=False
)

print("Fichier intermediaire enregistre.")


# ==========================================
# ETAPE 9 : TRAITEMENT DES OUTLIERS
# ==========================================

print("\n=== ETAPE 9 : TRAITEMENT DES OUTLIERS ===")

# Enregistrer les revenus atypiques pour verification
outliers.to_csv(
    "outputs/income_outliers_to_review.csv",
    index=False
)

# Conserver les revenus atypiques pour analyse
print("Revenus atypiques conserves pour verification.")


# ==========================================
# ETAPE 10 : COHERENCE DES DONNEES
# ==========================================

print("\n=== ETAPE 10 : VERIFICATION DE COHERENCE ===")

# Identifier les annees de naissance invalides
ages_suspects = df[
    (df["Year_Birth"] < 1900) |
    (df["Year_Birth"] > 2026) |
    (df["Year_Birth"].isna())
]

print("\nClients avec annees de naissance invalides :")
print(ages_suspects[["ID", "Year_Birth"]])

print("Nombre de clients invalides :", len(ages_suspects))

# Supprimer les clients avec annees invalides
df = df[
    df["Year_Birth"].between(1900, 2026)
].copy()

print("Annees invalides restantes :", (
    (~df["Year_Birth"].between(1900, 2026))
).sum())

# Identifier les revenus negatifs
print("\nRevenus negatifs :", (df["Income"] < 0).sum())

# Supprimer les revenus negatifs
df = df[df["Income"] >= 0].copy()

# Identifier les dates invalides
print("\nDates invalides :", df["Dt_Customer"].isna().sum())

# Supprimer les dates invalides
df = df.dropna(subset=["Dt_Customer"]).copy()

print("\nVerification de coherence terminee !")


# ==========================================
# ETAPE 11 : VERIFICATION FINALE
# ==========================================

print("\n=== ETAPE 11 : VERIFICATION FINALE ===")

print("Dimensions finales :", df.shape)

print("\nValeurs manquantes :")
print(df.isnull().sum())

print("\nDoublons :", df.duplicated().sum())
print("ID dupliques :", df["ID"].duplicated().sum())

print("Annees invalides :", (
    ~df["Year_Birth"].between(1900, 2026)
).sum())

print("Revenus negatifs :", (df["Income"] < 0).sum())
print("Dates invalides :", df["Dt_Customer"].isna().sum())


# ==========================================
# ETAPE 12 : SAUVEGARDE FINALE
# ==========================================

print("\n=== ETAPE 12 : SAUVEGARDE FINALE ===")

df.to_csv(
    "outputs/customers_cleaned.csv",
    index=False
)

print("\nNETTOYAGE TERMINE AVEC SUCCES !")
print("Fichier : outputs/customers_cleaned.csv")
