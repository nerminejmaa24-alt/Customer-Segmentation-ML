
import pandas as pd

df = pd.read_csv("outputs/customers_cleaned.csv")

print("\n===== TEST DU NETTOYAGE =====")

# Test 1 : Valeurs manquantes
print("\n1. Valeurs manquantes :")
print(df.isnull().sum().sum())

# Test 2 : Doublons
print("\n2. Doublons :")
print(df.duplicated().sum())

# Test 3 : Identifiants
print("\n3. ID dupliques :")
print(df["ID"].duplicated().sum())

# Test 4 : Revenus negatifs
print("\n4. Revenus negatifs :")
print((df["Income"] < 0).sum())

# Test 5 : Annees invalides
print("\n5. Annees invalides :")
print((
    (df["Year_Birth"] < 1900) |
    (df["Year_Birth"] > 2026)
).sum())

# Test 6 : Dates invalides
print("\n6. Dates invalides :")
dates = pd.to_datetime(
    df["Dt_Customer"],
    errors="coerce"
)
print(dates.isna().sum())

# Resultat final
print("\n===== RESULTAT FINAL =====")

tests = {
    "Valeurs manquantes": df.isnull().sum().sum() == 0,
    "Doublons": df.duplicated().sum() == 0,
    "ID uniques": df["ID"].is_unique,
    "Revenus valides": (df["Income"] >= 0).all(),
    "Annees valides": df["Year_Birth"].between(1900, 2026).all(),
    "Dates valides": dates.notna().all()
}

for nom, resultat in tests.items():
    print(nom, ":", "OK" if resultat else "ECHEC")

if all(tests.values()):
    print("\nTOUS LES TESTS SONT REUSSIS !")
else:
    print("\nCERTAINS TESTS ONT ECHOUE !")

assert all(tests.values()), "Echec du nettoyage"
