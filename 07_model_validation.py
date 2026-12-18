
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)

# ==========================================
# ETAPE 1 : CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
OUTPUTS = BASE_DIR / "outputs"
FIGURES = OUTPUTS / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

# ==========================================
# ETAPE 2 : CHARGEMENT DES FICHIERS
# ==========================================

print("\n========== VALIDATION DU MODELE ==========")

fichier_scaled = OUTPUTS / "customers_scaled.csv"
fichier_segments = OUTPUTS / "customers_segmented.csv"
fichier_recommandations = (
    OUTPUTS / "customers_recommendations.csv"
)

fichiers = [
    fichier_scaled,
    fichier_segments,
    fichier_recommandations
]

for fichier in fichiers:
    if not fichier.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {fichier.name}"
        )

X = pd.read_csv(fichier_scaled)
df = pd.read_csv(fichier_segments)
recommandations = pd.read_csv(
    fichier_recommandations
)

if len(X) != len(df):
    raise ValueError(
        "Le nombre de lignes des donnees normalisees "
        "ne correspond pas aux clients segmentes."
    )

if "Cluster" not in df.columns:
    raise ValueError(
        "La colonne Cluster est absente."
    )

if X.empty:
    raise ValueError(
        "Le fichier customers_scaled.csv est vide."
    )

# ==========================================
# ETAPE 3 : QUALITE DES DONNEES
# ==========================================

print("\n--- 1. QUALITE DES DONNEES ---")

valeurs_manquantes = X.isnull().sum().sum()
doublons = df.duplicated().sum()

print("Nombre de clients :", len(df))
print("Nombre de variables :", X.shape[1])
print("Valeurs manquantes :", valeurs_manquantes)
print("Lignes identiques :", doublons)

# Verification des valeurs numeriques

X = X.apply(
    pd.to_numeric,
    errors="coerce"
)

if X.isnull().any().any():
    raise ValueError(
        "Les donnees normalisees contiennent "
        "des valeurs manquantes ou non numeriques."
    )

if not np.isfinite(X.to_numpy()).all():
    raise ValueError(
        "Les donnees contiennent des valeurs infinies."
    )

# ==========================================
# ETAPE 4 : VALIDATION DES CLUSTERS
# ==========================================

print("\n--- 2. VALIDATION DES CLUSTERS ---")

labels = df["Cluster"]

if labels.isnull().any():
    raise ValueError(
        "Certains clients n'ont pas de cluster."
    )

nombre_clusters = labels.nunique()

print("Nombre de clusters :", nombre_clusters)

tailles = labels.value_counts().sort_index()

print("\nTaille des clusters :")
print(tailles.to_string())

if nombre_clusters != 3:
    raise ValueError(
        "Au moins deux clusters sont necessaires "
        "pour calculer les scores."
    )

if nombre_clusters >= len(df):
    raise ValueError(
        "Le nombre de clusters doit etre inferieur "
        "au nombre de clients."
    )

# ==========================================
# ETAPE 5 : METRIQUES D'EVALUATION
# ==========================================

print("\n--- 3. METRIQUES D'EVALUATION ---")

silhouette = silhouette_score(
    X,
    labels
)

davies = davies_bouldin_score(
    X,
    labels
)

calinski = calinski_harabasz_score(
    X,
    labels
)

print(f"Score de silhouette : {silhouette:.4f}")
print(f"Indice Davies-Bouldin : {davies:.4f}")
print(f"Indice Calinski-Harabasz : {calinski:.4f}")

print("\nInterpretation :")

if silhouette >= 0.5:
    print("Separation relativement nette des clusters.")
elif silhouette >= 0.25:
    print("Separation moderee des clusters.")
else:
    print("Separation faible ou clusters chevauchants.")

print(
    "Davies-Bouldin : plus faible est generalement meilleur."
)

print(
    "Calinski-Harabasz : plus eleve est generalement meilleur."
)

# ==========================================
# ETAPE 6 : ANALYSE DES PROFILS
# ==========================================

print("\n--- 4. PROFILS DES CLUSTERS ---")

variables = [
    "Income",
    "Total_Spending",
    "Total_Purchases",
    "Recency",
    "NumWebVisitsMonth",
    "Age",
    "Children"
]

variables_disponibles = [
    col for col in variables
    if col in df.columns
]

if variables_disponibles:

    profils = (
        df.groupby("Cluster")[variables_disponibles]
        .mean()
        .round(2)
    )

    print(profils.to_string())

    profils.to_csv(
        OUTPUTS / "validation_cluster_profiles.csv"
    )

else:
    print("Aucune variable de profil disponible.")

# ==========================================
# ETAPE 7 : VALIDATION DES RECOMMANDATIONS
# ==========================================

print("\n--- 5. RECOMMANDATIONS MARKETING ---")

colonnes_requises = [
    "Cluster",
    "Segment",
    "Produit_Prefere",
    "Recommandation"
]

colonnes_absentes = [
    col for col in colonnes_requises
    if col not in recommandations.columns
]

if colonnes_absentes:
    raise ValueError(
        f"Colonnes manquantes : {colonnes_absentes}"
    )

if len(recommandations) != len(df):
    raise ValueError(
        "Le nombre de clients ne correspond pas "
        "entre segmentation et recommandations."
    )

if not recommandations["Cluster"].reset_index(drop=True).equals(
    df["Cluster"].reset_index(drop=True)
):
    raise ValueError(
        "L'ordre ou les clusters des clients ne correspondent pas."
    )

nombre_sans_recommandation = (
    recommandations["Recommandation"]
    .isnull()
    .sum()
)

nombre_sans_segment = (
    recommandations["Segment"]
    .isnull()
    .sum()
)

nombre_sans_produit = (
    recommandations["Produit_Prefere"]
    .isnull()
    .sum()
)

print(
    "Clients sans recommandation :",
    nombre_sans_recommandation
)

print(
    "Clients sans segment :",
    nombre_sans_segment
)

print(
    "Clients sans produit prefere :",
    nombre_sans_produit
)

validation_recommandations = (
    recommandations.groupby("Cluster")
    .agg(
        Nombre_Clients=("Cluster", "size"),
        Segment=("Segment", "first"),
        Produit_Prefere=("Produit_Prefere", "first"),
        Recommandation=("Recommandation", "first"),
        Types_Segments=("Segment", "nunique"),
        Types_Recommandations=("Recommandation", "nunique")
    )
    .reset_index()
)

print(
    "\nResume des recommandations :"
)

print(
    validation_recommandations.to_string(index=False)
)

# ==========================================
# ETAPE 8 : GRAPHIQUE TAILLE DES CLUSTERS
# ==========================================

plt.figure(figsize=(9, 5))

sns.barplot(
    x=tailles.index.astype(str),
    y=tailles.values
)

plt.title("Validation : taille des clusters")
plt.xlabel("Cluster")
plt.ylabel("Nombre de clients")

plt.tight_layout()

plt.savefig(
    FIGURES / "26_validation_clusters.png",
    dpi=150
)

plt.close()

# ==========================================
# ETAPE 9 : GRAPHIQUE DES PROFILS
# ==========================================

if variables_disponibles:

    profils_bruts = (
        df.groupby("Cluster")[variables_disponibles]
        .mean()
    )

    # Standardisation des moyennes pour
    # comparer des variables d'echelles differentes

    moyennes = df[variables_disponibles].mean()
    ecarts_types = df[variables_disponibles].std()

    ecarts_types = ecarts_types.replace(0, 1)

    profils_normalises = (
        profils_bruts - moyennes
    ) / ecarts_types

    plt.figure(figsize=(12, 6))

    sns.heatmap(
        profils_normalises,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0
    )

    plt.title(
        "Validation : comparaison des profils"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES / "27_validation_profils.png",
        dpi=150
    )

    plt.close()

# ==========================================
# ETAPE 10 : SAUVEGARDE DES METRIQUES
# ==========================================

metriques = pd.DataFrame({
    "Metrique": [
        "Nombre de clients",
        "Nombre de clusters",
        "Score silhouette",
        "Davies-Bouldin",
        "Calinski-Harabasz",
        "Valeurs manquantes",
        "Doublons",
        "Clients sans recommandation"
    ],
    "Valeur": [
        len(df),
        nombre_clusters,
        silhouette,
        davies,
        calinski,
        valeurs_manquantes,
        doublons,
        nombre_sans_recommandation
    ]
})

metriques.to_csv(
    OUTPUTS / "model_validation_metrics.csv",
    index=False
)

validation_recommandations.to_csv(
    OUTPUTS / "validation_recommendations.csv",
    index=False
)

# ==========================================
# ETAPE 11 : BILAN FINAL
# ==========================================

print("\n========== BILAN FINAL ==========")

tests = {
    "Donnees sans valeurs manquantes":
        valeurs_manquantes == 0,

    "Nombre de clusters valide":
        nombre_clusters == 3,

    "Recommandations presentes":
        nombre_sans_recommandation == 0,

    "Segments presents":
        nombre_sans_segment == 0,

    "Produits preferes presents":
        nombre_sans_produit == 0,

    "Un segment par cluster":
        (validation_recommandations["Types_Segments"] == 1).all(),

    "Une recommandation par cluster":
        (
            validation_recommandations[
                "Types_Recommandations"
            ] == 1
        ).all()
}

for nom, resultat in tests.items():
    statut = "OK" if resultat else "A VERIFIER"
    print(f"{nom} : {statut}")

print("\nFichiers generes :")
print("- outputs/model_validation_metrics.csv")
print("- outputs/validation_cluster_profiles.csv")
print("- outputs/validation_recommendations.csv")
print("- outputs/figures/26_validation_clusters.png")
print("- outputs/figures/27_validation_profils.png")

print("\nValidation automatique terminee.")
print(
    "Les scores et les recommandations doivent "
    "aussi etre interpretes manuellement."
)

from segmentation_utils import load_cluster_labels
import joblib
model = joblib.load(OUTPUTS / "kmeans_model.pkl")
assert model.n_clusters == 3
assert np.array_equal(model.predict(X), labels.to_numpy())
assert recommandations["Segment"].equals(df["Cluster"].map(load_cluster_labels()))
assert all(tests.values()), "Echec de validation"
