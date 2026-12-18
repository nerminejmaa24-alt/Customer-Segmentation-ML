
import pandas as pd
import numpy as np
import matplotlib
import os
matplotlib.use("Agg" if os.environ.get("SEGMENTATION_HEADLESS") == "1" else "TkAgg")

import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import seaborn as sns

from pathlib import Path
from matplotlib.widgets import Button


# ==========================================
# ETAPE 1 : CONFIGURATION
# ==========================================

sns.set_theme(style="whitegrid")

dossier_outputs = Path("outputs")
dossier_figures = dossier_outputs / "figures"

dossier_figures.mkdir(parents=True, exist_ok=True)

fichier = dossier_outputs / "customers_segmented.csv"

if not fichier.exists():
    raise FileNotFoundError(
        "Le fichier customers_segmented.csv est introuvable. "
        "Execute d'abord 04_kmeans_clustering.py."
    )


# ==========================================
# ETAPE 2 : CHARGEMENT DES DONNEES
# ==========================================

print("\n=== ETAPE 1 : CHARGEMENT ===")

df = pd.read_csv(fichier)

if "Cluster" not in df.columns:
    raise ValueError("La colonne Cluster est absente.")

if df.empty:
    raise ValueError("Le fichier ne contient aucun client.")

print("Nombre de clients :", len(df))
print("Nombre de clusters :", df["Cluster"].nunique())


# ==========================================
# ETAPE 3 : VARIABLES NECESSAIRES
# ==========================================

variables = [
    "Income",
    "Total_Spending",
    "Total_Purchases",
    "Recency",
    "NumWebVisitsMonth"
]

produits = {
    "MntWines": "Vins",
    "MntFruits": "Fruits",
    "MntMeatProducts": "Viandes",
    "MntFishProducts": "Poissons",
    "MntSweetProducts": "Sucreries",
    "MntGoldProds": "Produits premium"
}

colonnes_requises = variables + list(produits.keys())

colonnes_manquantes = [
    col for col in colonnes_requises
    if col not in df.columns
]

if colonnes_manquantes:
    raise ValueError(
        f"Colonnes manquantes : {colonnes_manquantes}"
    )

for col in colonnes_requises:
    df[col] = pd.to_numeric(df[col], errors="coerce")

if df[colonnes_requises].isnull().any().any():
    raise ValueError(
        "Certaines colonnes contiennent des valeurs manquantes "
        "ou non numeriques."
    )


# ==========================================
# ETAPE 4 : PROFILS DES CLUSTERS
# ==========================================

print("\n=== ETAPE 2 : PROFILS DES CLUSTERS ===")

profils = df.groupby("Cluster")[variables].mean()

profils["Nombre_Clients"] = (
    df.groupby("Cluster").size()
)

profils["Pourcentage_Clients"] = (
    profils["Nombre_Clients"] / len(df) * 100
)

print(profils.round(2).to_string())


# ==========================================
# ETAPE 5 : PRODUITS PREFERES
# ==========================================

print("\n=== ETAPE 3 : PRODUITS PREFERES ===")

depenses_produits = (
    df.groupby("Cluster")[list(produits.keys())]
    .mean()
)

produit_prefere = depenses_produits.idxmax(axis=1)
produit_prefere = produit_prefere.map(produits)

profils["Produit_Prefere"] = produit_prefere

print(produit_prefere)


# ==========================================
# ETAPE 6 : CLASSIFICATION DES SEGMENTS
# ==========================================

print("\n=== ETAPE 4 : IDENTIFICATION DES SEGMENTS ===")

from segmentation_utils import load_cluster_labels
mapping = load_cluster_labels()
profils["Segment"] = profils.index.map(mapping)
assert profils["Segment"].notna().all() and len(profils) == 3

print(profils[["Segment", "Produit_Prefere"]])


# ==========================================
# ETAPE 7 : RECOMMANDATIONS MARKETING
# ==========================================

print("\n=== ETAPE 5 : RECOMMANDATIONS ===")


def generer_recommandation(segment, produit):
    offres = {
        "Clients VIP": f"Programme VIP et récompenses exclusives sur la gamme premium ({produit}).",
        "Clients réguliers": f"Points de fidélité et vente croisée personnalisée autour de la catégorie {produit} pour développer le panier moyen.",
        "Clients occasionnels": f"Coupon de découverte ciblé pour la catégorie {produit}. Relance si le délai depuis le dernier achat dépasse le seuil de campagne.",
    }
    return offres[segment]


profils["Recommandation"] = profils.apply(
    lambda row: generer_recommandation(row.Segment, row.Produit_Prefere), axis=1
)

print(
    profils[
        ["Segment", "Produit_Prefere", "Recommandation"]
    ].to_string()
)


# ==========================================
# ETAPE 8 : ASSOCIER LES RECOMMANDATIONS
# AUX CLIENTS
# ==========================================

print("\n=== ETAPE 6 : RECOMMANDATIONS PAR CLIENT ===")

df = df.drop(columns=["Segment"], errors="ignore").merge(
    profils[
        ["Segment", "Produit_Prefere", "Recommandation"]
    ],
    left_on="Cluster",
    right_index=True,
    how="left",
    validate="many_to_one"
)

print(
    df[
        ["Cluster", "Segment", "Produit_Prefere"]
    ].head()
)


# ==========================================
# ETAPE 9 : SAUVEGARDE DES RESULTATS
# ==========================================

print("\n=== ETAPE 7 : SAUVEGARDE ===")

profils.round(2).to_csv(
    dossier_outputs / "marketing_segment_profiles.csv",
    index_label="Cluster"
)

df.to_csv(
    dossier_outputs / "customers_recommendations.csv",
    index=False
)

profils[
    ["Segment", "Produit_Prefere", "Recommandation"]
].to_csv(
    dossier_outputs / "marketing_recommendations.csv",
    index_label="Cluster"
)

print("Fichiers CSV enregistres avec succes.")


# ==========================================
# ETAPE 10 : GRAPHIQUE DES SEGMENTS
# ==========================================

fig, ax = plt.subplots(figsize=(10, 5))

tailles = profils["Nombre_Clients"]

ax.bar(
    [str(x) for x in tailles.index],
    tailles.values
)

ax.set_title("Nombre de clients par cluster")
ax.set_xlabel("Cluster")
ax.set_ylabel("Nombre de clients")

fig.tight_layout()

fig.savefig(
    dossier_figures / "22_segments_marketing.png"
)

plt.close(fig)


# ==========================================
# ETAPE 11 : DEPENSES PAR SEGMENT
# ==========================================

fig, ax = plt.subplots(figsize=(10, 5))

ax.bar(
    [str(x) for x in profils.index],
    profils["Total_Spending"]
)

ax.set_title("Depenses moyennes par cluster")
ax.set_xlabel("Cluster")
ax.set_ylabel("Depenses moyennes")

fig.tight_layout()

fig.savefig(
    dossier_figures / "23_depenses_marketing.png"
)

plt.close(fig)


# ==========================================
# ETAPE 12 : PRODUITS PREFERES
# ==========================================

fig, ax = plt.subplots(figsize=(11, 6))

depenses_produits_renommees = (
    depenses_produits.rename(columns=produits)
)

depenses_produits_renommees.plot(
    kind="bar",
    ax=ax
)

ax.set_title("Depenses moyennes par produit et cluster")
ax.set_xlabel("Cluster")
ax.set_ylabel("Depenses moyennes")
ax.tick_params(axis="x", rotation=0)

fig.tight_layout()

fig.savefig(
    dossier_figures / "24_produits_marketing.png"
)

plt.close(fig)


# ==========================================
# ETAPE 13 : TAUX DE REPONSE MARKETING
# ==========================================

if "Response" in df.columns:

    fig, ax = plt.subplots(figsize=(10, 5))

    taux_reponse = (
        df.groupby("Cluster")["Response"]
        .mean() * 100
    )

    ax.bar(
        [str(x) for x in taux_reponse.index],
        taux_reponse.values
    )

    ax.set_title("Taux de reponse marketing par cluster")
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Taux de reponse (%)")

    fig.tight_layout()

    fig.savefig(
        dossier_figures / "25_reponse_marketing.png"
    )

    plt.close(fig)


# ==========================================
# ETAPE 14 : NAVIGATION ENTRE GRAPHIQUES
# ==========================================

graphiques = [
    ("Segments marketing", "22_segments_marketing.png"),
    ("Depenses par segment", "23_depenses_marketing.png"),
    ("Produits preferes", "24_produits_marketing.png")
]

if "Response" in df.columns:
    graphiques.append(
        ("Reponse marketing", "25_reponse_marketing.png")
    )

if os.environ.get("SEGMENTATION_HEADLESS") != "1":
    index = 0

    fig, ax = plt.subplots(figsize=(12, 7))

    fig.subplots_adjust(
        left=0.04,
        right=0.96,
        top=0.88,
        bottom=0.18
    )


    def afficher_graphique():

        ax.clear()

        titre, fichier_image = graphiques[index]

        image = mpimg.imread(
            dossier_figures / fichier_image
        )

        ax.imshow(image)
        ax.axis("off")

        fig.suptitle(
            f"{titre} - {index + 1}/{len(graphiques)}",
            fontsize=15,
            fontweight="bold"
        )

        fig.canvas.draw_idle()


    def suivant(event):
        global index

        index = (index + 1) % len(graphiques)
        afficher_graphique()


    def precedent(event):
        global index

        index = (index - 1) % len(graphiques)
        afficher_graphique()


    ax_precedent = fig.add_axes(
        (0.25, 0.05, 0.20, 0.07)
    )

    ax_suivant = fig.add_axes(
        (0.55, 0.05, 0.20, 0.07)
    )

    btn_precedent = Button(
        ax_precedent,
        "Precedent"
    )

    btn_suivant = Button(
        ax_suivant,
        "Suivant"
    )

    btn_precedent.on_clicked(precedent)
    btn_suivant.on_clicked(suivant)


    def navigation_clavier(event):

        if event.key == "right":
            suivant(event)

        elif event.key == "left":
            precedent(event)


    fig.canvas.mpl_connect(
        "key_press_event",
        navigation_clavier
    )


    # ==========================================
    # ETAPE 15 : RESULTAT FINAL
    # ==========================================

    print("\n===================================")
    print("RECOMMANDATIONS MARKETING TERMINEES !")
    print("===================================")

    print("Nombre de clients :", len(df))
    print("Nombre de segments :", len(profils))

    print("\nFichiers generes :")
    print("- outputs/marketing_segment_profiles.csv")
    print("- outputs/customers_recommendations.csv")
    print("- outputs/marketing_recommendations.csv")

    print("\nGraphiques disponibles dans outputs/figures/")

    afficher_graphique()

    if os.environ.get("SEGMENTATION_HEADLESS") != "1":
        plt.show()
    else:
        plt.close("all")
