
import pandas as pd
import matplotlib
import os
matplotlib.use("Agg" if os.environ.get("SEGMENTATION_HEADLESS") == "1" else "TkAgg")

import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ==========================================
# ETAPE 1 : CHARGEMENT DES DONNEES
# ==========================================

print("\n=== ETAPE 1 : CHARGEMENT ===")

fichier = Path("outputs/customers_segmented.csv")

if not fichier.exists():
    raise FileNotFoundError(
        "Le fichier customers_segmented.csv est introuvable. "
        "Execute d'abord 04_kmeans_clustering.py."
    )

df = pd.read_csv(fichier)

if "Cluster" not in df.columns:
    raise ValueError("La colonne Cluster est absente.")

dossier_figures = Path("outputs/figures")
dossier_figures.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

print("Nombre de clients :", len(df))
print("Nombre de clusters :", df["Cluster"].nunique())


# ==========================================
# ETAPE 2 : TAILLE DES CLUSTERS
# ==========================================

print("\n=== ETAPE 2 : TAILLE DES CLUSTERS ===")

tailles = df["Cluster"].value_counts().sort_index()

print(tailles)

fig, ax = plt.subplots(figsize=(9, 5))

sns.countplot(
    data=df,
    x="Cluster",
    hue="Cluster",
    palette="Set2",
    legend=False,
    ax=ax
)

ax.set_title("Nombre de clients par cluster")
ax.set_xlabel("Cluster")
ax.set_ylabel("Nombre de clients")

fig.tight_layout()
fig.savefig(dossier_figures / "17_taille_clusters.png")
plt.close(fig)


# ==========================================
# ETAPE 3 : PROFILS DES CLUSTERS
# ==========================================

print("\n=== ETAPE 3 : PROFILS DES CLUSTERS ===")

variables = [
    "Income",
    "Total_Spending",
    "Total_Purchases",
    "Recency",
    "NumWebVisitsMonth",
    "Age",
    "Children"
]

colonnes_manquantes = [
    col for col in variables if col not in df.columns
]

if colonnes_manquantes:
    raise ValueError(
        f"Colonnes manquantes : {colonnes_manquantes}"
    )

profils = df.groupby("Cluster")[variables].mean()

profils["Nombre_Clients"] = tailles
profils["Pourcentage_Clients"] = tailles / len(df) * 100
from segmentation_utils import load_cluster_labels
profils["Segment"] = profils.index.map(load_cluster_labels())
assert df["Cluster"].nunique() == 3
assert tailles.sum() == len(pd.read_csv("outputs/customers_cleaned.csv"))

profils = profils.round(2)

print(profils.to_string())

profils.to_csv("outputs/cluster_profiles.csv")


# ==========================================
# ETAPE 4 : REVENUS PAR CLUSTER
# ==========================================

print("\n=== ETAPE 4 : REVENUS ===")

fig, ax = plt.subplots(figsize=(9, 5))

sns.barplot(
    data=df,
    x="Cluster",
    y="Income",
    estimator="mean",
    errorbar=None,
    ax=ax
)

ax.set_title("Revenu moyen par cluster")
ax.set_xlabel("Cluster")
ax.set_ylabel("Revenu moyen")

fig.tight_layout()
fig.savefig(dossier_figures / "18_revenus_clusters.png")
plt.close(fig)


# ==========================================
# ETAPE 5 : DEPENSES PAR CLUSTER
# ==========================================

print("\n=== ETAPE 5 : DEPENSES ===")

fig, ax = plt.subplots(figsize=(9, 5))

sns.barplot(
    data=df,
    x="Cluster",
    y="Total_Spending",
    estimator="mean",
    errorbar=None,
    ax=ax
)

ax.set_title("Depenses moyennes par cluster")
ax.set_xlabel("Cluster")
ax.set_ylabel("Depenses moyennes")

fig.tight_layout()
fig.savefig(dossier_figures / "19_depenses_clusters.png")
plt.close(fig)


# ==========================================
# ETAPE 6 : VISUALISATION DES CLUSTERS
# ==========================================

print("\n=== ETAPE 6 : VISUALISATION ===")

fig, ax = plt.subplots(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x="Income",
    y="Total_Spending",
    hue="Cluster",
    palette="Set2",
    alpha=0.7,
    ax=ax
)

ax.set_title("Segmentation des clients")
ax.set_xlabel("Revenu annuel")
ax.set_ylabel("Depenses totales")

fig.tight_layout()
fig.savefig(dossier_figures / "20_segmentation_clients.png")
plt.close(fig)


# ==========================================
# ETAPE 7 : HEATMAP DES PROFILS
# ==========================================

print("\n=== ETAPE 7 : HEATMAP ===")

moyennes = df[variables].mean()
ecarts_types = df[variables].std(ddof=0).replace(0, 1)

profils_normalises = (
    profils[variables] - moyennes
) / ecarts_types

fig, ax = plt.subplots(figsize=(11, 6))

sns.heatmap(
    profils_normalises,
    annot=True,
    cmap="coolwarm",
    center=0,
    fmt=".2f",
    ax=ax
)

ax.set_title("Comparaison des profils des clusters")
ax.set_xlabel("Caracteristiques")
ax.set_ylabel("Cluster")

fig.tight_layout()
fig.savefig(dossier_figures / "21_heatmap_clusters.png")
plt.close(fig)


# ==========================================
# ETAPE 8 : SAUVEGARDE
# ==========================================

profils_normalises.to_csv(
    "outputs/cluster_profiles_normalized.csv"
)

print("\n===================================")
print("EVALUATION TERMINEE AVEC SUCCES !")
print("===================================")

print("Fichier : outputs/cluster_profiles.csv")
print("Fichier : outputs/cluster_profiles_normalized.csv")
print("Graphiques enregistres dans outputs/figures/")


# ==========================================
# ETAPE 9 : AFFICHAGE DES GRAPHIQUES
# ==========================================

fichiers_graphes = [
    "17_taille_clusters.png",
    "18_revenus_clusters.png",
    "19_depenses_clusters.png",
    "20_segmentation_clients.png",
    "21_heatmap_clusters.png"
]

from matplotlib.widgets import Button
import matplotlib.image as mpimg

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

        chemin = dossier_figures / fichiers_graphes[index]
        image = mpimg.imread(chemin)

        ax.imshow(image)
        ax.axis("off")

        fig.suptitle(
            f"Evaluation des clusters - {index + 1}/5",
            fontsize=15
        )

        fig.canvas.draw_idle()


    def suivant(event):
        global index
        index = (index + 1) % len(fichiers_graphes)
        afficher_graphique()


    def precedent(event):
        global index
        index = (index - 1) % len(fichiers_graphes)
        afficher_graphique()


    ax_precedent = fig.add_axes((0.25, 0.05, 0.20, 0.07))
    ax_suivant = fig.add_axes((0.55, 0.05, 0.20, 0.07))

    btn_precedent = Button(ax_precedent, "Precedent")
    btn_suivant = Button(ax_suivant, "Suivant")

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

    afficher_graphique()
    if os.environ.get("SEGMENTATION_HEADLESS") != "1":
        plt.show()
    else:
        plt.close("all")
