
import pandas as pd
import matplotlib
import os
matplotlib.use("Agg" if os.environ.get("SEGMENTATION_HEADLESS") == "1" else "TkAgg")

import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import seaborn as sns

from matplotlib.widgets import Button
from pathlib import Path


# ==========================================
# CONFIGURATION
# ==========================================

sns.set_theme(style="whitegrid")

dossier = Path("outputs/figures")
dossier.mkdir(parents=True, exist_ok=True)

df = pd.read_csv("outputs/customers_cleaned.csv")

print("\n=== CHARGEMENT DES DONNEES ===")
print("Dimensions :", df.shape)
print(df.head())


# ==========================================
# ETAPE 1 : STATISTIQUES DESCRIPTIVES
# ==========================================

print("\n=== STATISTIQUES DESCRIPTIVES ===")

print(df[[
    "Income",
    "Total_Spending",
    "Total_Purchases",
    "Recency"
]].describe())

print("\nValeurs manquantes :")
print(df.isnull().sum())


# ==========================================
# ETAPE 2 : DISTRIBUTION DES REVENUS
# ==========================================

fig, ax = plt.subplots(figsize=(9, 5))

sns.histplot(
    data=df,
    x="Income",
    bins=30,
    kde=True,
    ax=ax
)

ax.set_title("Distribution des revenus")
ax.set_xlabel("Revenu annuel")
ax.set_ylabel("Nombre de clients")

fig.tight_layout()
fig.savefig(dossier / "01_revenus.png")
plt.close(fig)


# ==========================================
# ETAPE 3 : DISTRIBUTION DES DEPENSES
# ==========================================

fig, ax = plt.subplots(figsize=(9, 5))

sns.histplot(
    data=df,
    x="Total_Spending",
    bins=30,
    kde=True,
    ax=ax
)

ax.set_title("Distribution des depenses totales")
ax.set_xlabel("Depenses totales")
ax.set_ylabel("Nombre de clients")

fig.tight_layout()
fig.savefig(dossier / "02_depenses.png")
plt.close(fig)


# ==========================================
# ETAPE 4 : NIVEAU D'EDUCATION
# ==========================================

fig, ax = plt.subplots(figsize=(9, 5))

sns.countplot(
    data=df,
    x="Education",
    order=df["Education"].value_counts().index,
    ax=ax
)

ax.set_title("Repartition par niveau d'education")
ax.set_xlabel("Education")
ax.set_ylabel("Nombre de clients")
ax.tick_params(axis="x", rotation=30)

fig.tight_layout()
fig.savefig(dossier / "03_education.png")
plt.close(fig)


# ==========================================
# ETAPE 5 : REVENUS ET DEPENSES
# ==========================================

fig, ax = plt.subplots(figsize=(9, 5))

sns.scatterplot(
    data=df,
    x="Income",
    y="Total_Spending",
    alpha=0.6,
    ax=ax
)

ax.set_title("Relation entre revenus et depenses")
ax.set_xlabel("Revenu annuel")
ax.set_ylabel("Depenses totales")

fig.tight_layout()
fig.savefig(dossier / "04_revenus_depenses.png")
plt.close(fig)


# ==========================================
# ETAPE 6 : CANAUX D'ACHAT
# ==========================================

canaux = [
    "NumWebPurchases",
    "NumCatalogPurchases",
    "NumStorePurchases"
]

achats_canaux = df[canaux].sum()

print("\n=== CANAUX D'ACHAT ===")
print(achats_canaux)

fig, ax = plt.subplots(figsize=(9, 5))

achats_canaux.plot(kind="bar", ax=ax)

ax.set_title("Nombre d'achats par canal")
ax.set_xlabel("Canal d'achat")
ax.set_ylabel("Nombre total d'achats")
ax.tick_params(axis="x", rotation=20)

fig.tight_layout()
fig.savefig(dossier / "05_canaux_achat.png")
plt.close(fig)


# ==========================================
# ETAPE 7 : MATRICE DE CORRELATION
# ==========================================

colonnes_correlation = [
    "Income",
    "Total_Spending",
    "Total_Purchases",
    "Recency",
    "NumWebVisitsMonth",
    "NumWebPurchases",
    "NumStorePurchases"
]

correlation = df[colonnes_correlation].corr()

print("\n=== CORRELATIONS ===")
print(correlation)

fig, ax = plt.subplots(figsize=(10, 7))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    ax=ax
)

ax.set_title("Matrice de correlation")

fig.tight_layout()
fig.savefig(dossier / "06_correlations.png")
plt.close(fig)


# ==========================================
# ETAPE 8 : ANALYSE DES AGES
# ==========================================

df["Age"] = 2026 - df["Year_Birth"]

print("\n=== ANALYSE DES AGES ===")
print(df["Age"].describe())

fig, ax = plt.subplots(figsize=(9, 5))

sns.histplot(
    data=df,
    x="Age",
    bins=25,
    kde=True,
    ax=ax
)

ax.set_title("Repartition des ages")
ax.set_xlabel("Age estime en 2026")
ax.set_ylabel("Nombre de clients")

fig.tight_layout()
fig.savefig(dossier / "07_ages.png")
plt.close(fig)


# ==========================================
# ETAPE 9 : SITUATION MATRIMONIALE
# ==========================================

print("\n=== SITUATION MATRIMONIALE ===")
print(df["Marital_Status"].value_counts())

fig, ax = plt.subplots(figsize=(9, 5))

sns.countplot(
    data=df,
    x="Marital_Status",
    order=df["Marital_Status"].value_counts().index,
    ax=ax
)

ax.set_title("Situation matrimoniale des clients")
ax.set_xlabel("Situation matrimoniale")
ax.set_ylabel("Nombre de clients")
ax.tick_params(axis="x", rotation=30)

fig.tight_layout()
fig.savefig(dossier / "08_situation_matrimoniale.png")
plt.close(fig)


# ==========================================
# ETAPE 10 : DEPENSES PAR PRODUIT
# ==========================================

produits = [
    "MntWines",
    "MntFruits",
    "MntMeatProducts",
    "MntFishProducts",
    "MntSweetProducts",
    "MntGoldProds"
]

depenses_produits = df[produits].sum().sort_values()

print("\n=== DEPENSES PAR PRODUIT ===")
print(depenses_produits)

fig, ax = plt.subplots(figsize=(9, 5))

depenses_produits.plot(kind="barh", ax=ax)

ax.set_title("Depenses par categorie de produit")
ax.set_xlabel("Montant total depense")
ax.set_ylabel("Categorie")

fig.tight_layout()
fig.savefig(dossier / "09_produits.png")
plt.close(fig)


# ==========================================
# ETAPE 11 : AGE ET DEPENSES
# ==========================================

fig, ax = plt.subplots(figsize=(9, 5))

sns.scatterplot(
    data=df,
    x="Age",
    y="Total_Spending",
    alpha=0.5,
    ax=ax
)

ax.set_title("Relation entre age et depenses")
ax.set_xlabel("Age estime en 2026")
ax.set_ylabel("Depenses totales")

fig.tight_layout()
fig.savefig(dossier / "10_age_depenses.png")
plt.close(fig)


# ==========================================
# ETAPE 12 : RECENCE DES ACHATS
# ==========================================

print("\n=== RECENCE DES ACHATS ===")
print(df["Recency"].describe())

fig, ax = plt.subplots(figsize=(9, 5))

sns.histplot(
    data=df,
    x="Recency",
    bins=20,
    kde=True,
    ax=ax
)

ax.set_title("Recence des achats")
ax.set_xlabel("Jours depuis le dernier achat")
ax.set_ylabel("Nombre de clients")

fig.tight_layout()
fig.savefig(dossier / "11_recence.png")
plt.close(fig)


# ==========================================
# ETAPE 13 : CAMPAGNES MARKETING
# ==========================================

campagnes = [
    "AcceptedCmp1",
    "AcceptedCmp2",
    "AcceptedCmp3",
    "AcceptedCmp4",
    "AcceptedCmp5",
    "Response"
]

taux_acceptation = df[campagnes].mean() * 100

print("\n=== TAUX D'ACCEPTATION ===")
print(taux_acceptation.round(2))

fig, ax = plt.subplots(figsize=(9, 5))

taux_acceptation.plot(kind="bar", ax=ax)

ax.set_title("Taux d'acceptation des campagnes")
ax.set_xlabel("Campagne")
ax.set_ylabel("Taux d'acceptation (%)")
ax.tick_params(axis="x", rotation=30)

fig.tight_layout()
fig.savefig(dossier / "12_campagnes.png")
plt.close(fig)


# ==========================================
# ETAPE 14 : REVENUS PAR EDUCATION
# ==========================================

print("\n=== REVENUS PAR EDUCATION ===")
print(df.groupby("Education")["Income"].median())

fig, ax = plt.subplots(figsize=(9, 5))

sns.boxplot(
    data=df,
    x="Education",
    y="Income",
    ax=ax
)

ax.set_title("Revenus selon le niveau d'education")
ax.set_xlabel("Education")
ax.set_ylabel("Revenu annuel")
ax.tick_params(axis="x", rotation=30)

fig.tight_layout()
fig.savefig(dossier / "13_revenus_education.png")
plt.close(fig)


# ==========================================
# ETAPE 15 : VISITES WEB ET ACHATS
# ==========================================

fig, ax = plt.subplots(figsize=(9, 5))

sns.scatterplot(
    data=df,
    x="NumWebVisitsMonth",
    y="NumWebPurchases",
    alpha=0.5,
    ax=ax
)

ax.set_title("Visites web et achats en ligne")
ax.set_xlabel("Visites web par mois")
ax.set_ylabel("Nombre d'achats web")

fig.tight_layout()
fig.savefig(dossier / "14_visites_achats.png")
plt.close(fig)


# ==========================================
# ETAPE 16 : SAUVEGARDE DES RESULTATS
# ==========================================

df.describe(include="all").to_csv(
    "outputs/statistiques_eda.csv"
)

df.to_csv(
    "outputs/customers_eda.csv",
    index=False
)

print("\n14 GRAPHIQUES GENERES AVEC SUCCES !")


# ==========================================
# NAVIGATION ENTRE LES 14 GRAPHIQUES
# ==========================================

graphiques = [
    ("Distribution des revenus", "01_revenus.png"),
    ("Distribution des depenses", "02_depenses.png"),
    ("Niveau d'education", "03_education.png"),
    ("Revenus et depenses", "04_revenus_depenses.png"),
    ("Canaux d'achat", "05_canaux_achat.png"),
    ("Matrice de correlation", "06_correlations.png"),
    ("Repartition des ages", "07_ages.png"),
    ("Situation matrimoniale", "08_situation_matrimoniale.png"),
    ("Produits preferes", "09_produits.png"),
    ("Age et depenses", "10_age_depenses.png"),
    ("Recence des achats", "11_recence.png"),
    ("Campagnes marketing", "12_campagnes.png"),
    ("Revenus par education", "13_revenus_education.png"),
    ("Visites web et achats", "14_visites_achats.png")
]

if os.environ.get("SEGMENTATION_HEADLESS") != "1":
    index = 0

    fig, ax = plt.subplots(figsize=(12, 7))
    fig.subplots_adjust(
        left=0.04,
        right=0.96,
        top=0.88,
        bottom=0.18
    )

    # Donner un titre a la fenetre
    try:
        fig.canvas.manager.set_window_title(
            "Analyse exploratoire - Segmentation clients"
        )
    except AttributeError:
        pass


    def afficher_graphique():
        ax.clear()

        titre, fichier = graphiques[index]
        chemin = dossier / fichier

        image = mpimg.imread(chemin)

        ax.imshow(image)
        ax.axis("off")

        fig.suptitle(
            f"{titre}  |  Graphique {index + 1}/{len(graphiques)}",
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


    # ==========================================
    # BOUTON PRECEDENT
    # ==========================================

    ax_precedent = fig.add_axes(
        (0.25, 0.05, 0.20, 0.07)
    )

    btn_precedent = Button(
        ax_precedent,
        "◀ Precedent"
    )

    btn_precedent.on_clicked(precedent)


    # ==========================================
    # BOUTON SUIVANT
    # ==========================================

    ax_suivant = fig.add_axes(
        (0.55, 0.05, 0.20, 0.07)
    )

    btn_suivant = Button(
        ax_suivant,
        "Suivant ▶"
    )

    btn_suivant.on_clicked(suivant)


    # ==========================================
    # NAVIGATION AVEC LE CLAVIER
    # ==========================================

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
    # AFFICHAGE FINAL
    # ==========================================

    afficher_graphique()

    print("\n===================================")
    print("ANALYSE EXPLORATOIRE TERMINEE !")
    print("===================================")
    print("Nombre de clients :", len(df))
    print("Nombre de graphiques :", len(graphiques))
    print("Navigation : boutons ou fleches du clavier")
    print("Dossier des graphiques : outputs/figures/")

    if os.environ.get("SEGMENTATION_HEADLESS") != "1":
        plt.show()
    else:
        plt.close("all")
