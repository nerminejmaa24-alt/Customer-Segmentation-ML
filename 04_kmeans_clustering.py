
import pandas as pd
import matplotlib
import os
matplotlib.use("Agg" if os.environ.get("SEGMENTATION_HEADLESS") == "1" else "TkAgg")

import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.cluster import KMeans
from segmentation_utils import FEATURES, KM_PARAMS, MARKETING_K, CHOICE_REASON, build_cluster_labels
from sklearn.metrics import silhouette_score
import joblib

# ==========================================
# ETAPE 1 : CHARGEMENT
# ==========================================

print("\n=== ETAPE 1 : CHARGEMENT ===")

X = pd.read_csv("outputs/customers_scaled.csv")
df = pd.read_csv("outputs/customers_features.csv")

if list(X.columns) != FEATURES:
    raise ValueError("Ordre des sept variables incorrect.")

if len(X) != len(df):
    raise ValueError("Nombre de clients different entre les fichiers.")

print("Nombre de clients :", len(X))
print("Nombre de variables :", X.shape[1])

Path("outputs/figures").mkdir(parents=True, exist_ok=True)


# ==========================================
# ETAPE 2 : TEST DES VALEURS DE K
# ==========================================

print("\n=== ETAPE 2 : METHODE DU COUDE ===")

valeurs_k = list(range(2, 11))
inerties = []
silhouettes = []

for k in valeurs_k:

    modele = KMeans(n_clusters=k, **KM_PARAMS)
    labels = modele.fit_predict(X)

    inerties.append(modele.inertia_)

    score = silhouette_score(
        X,
        labels
    )

    silhouettes.append(score)

    print(
        f"K={k} | Inertie={modele.inertia_:.2f} "
        f"| Silhouette={score:.4f}",
        flush=True
    )


# ==========================================
# ETAPE 3 : CHOIX DU MEILLEUR K
# ==========================================

meilleur_index = silhouettes.index(max(silhouettes))
meilleur_k = valeurs_k[meilleur_index]

print("\n=== RESULTAT ===")
print("Meilleur K :", meilleur_k)
print("Score de silhouette :", round(max(silhouettes), 4))


# ==========================================
# ETAPE 4 : K-MEANS FINAL
# ==========================================

kmeans = KMeans(n_clusters=MARKETING_K, **KM_PARAMS)
df["Cluster"] = kmeans.fit_predict(X)
cluster_labels = build_cluster_labels(df)
if not cluster_labels.Profils_Distincts.all():
    raise ValueError("Profils à réexaminer avant de remplacer le modèle marketing.")
cluster_labels.to_csv("outputs/cluster_labels.csv", index=False)
mapping = cluster_labels.set_index("Cluster")["Segment"]
df["Segment"] = df["Cluster"].map(mapping)
assert df["Segment"].notna().all() and df["Cluster"].nunique() == 3
print(CHOICE_REASON)
print(cluster_labels.to_string(index=False))

print("\nClients par cluster :")
print(df["Cluster"].value_counts().sort_index())


# ==========================================
# ETAPE 5 : SAUVEGARDE DES RESULTATS
# ==========================================

df.to_csv(
    "outputs/customers_segmented.csv",
    index=False
)

resultats = pd.DataFrame({
    "K": valeurs_k,
    "Inertie": inerties,
    "Silhouette": silhouettes
})

resultats.to_csv(
    "outputs/kmeans_evaluation.csv",
    index=False
)

joblib.dump(
    kmeans,
    "outputs/kmeans_model.pkl"
)

print("\nFICHIERS CSV ET MODELE SAUVEGARDES !")


# ==========================================
# ETAPE 6 : GRAPHIQUE DU COUDE
# ==========================================

fig1, ax1 = plt.subplots(figsize=(9, 5))

ax1.plot(
    valeurs_k,
    inerties,
    marker="o"
)

ax1.set_title("Methode du coude - K-Means")
ax1.set_xlabel("Nombre de clusters K")
ax1.set_ylabel("Inertie")
ax1.set_xticks(valeurs_k)
ax1.grid(True)

fig1.tight_layout()
fig1.savefig("outputs/figures/15_elbow_method.png")
plt.close(fig1)


# ==========================================
# ETAPE 7 : GRAPHIQUE SILHOUETTE
# ==========================================

fig2, ax2 = plt.subplots(figsize=(9, 5))

ax2.plot(
    valeurs_k,
    silhouettes,
    marker="o"
)

ax2.set_title("Score de silhouette")
ax2.set_xlabel("Nombre de clusters K")
ax2.set_ylabel("Score de silhouette")
ax2.set_xticks(valeurs_k)
ax2.grid(True)

fig2.tight_layout()
fig2.savefig("outputs/figures/16_silhouette_scores.png")
plt.close(fig2)


# ==========================================
# ETAPE 8 : AFFICHAGE DES GRAPHIQUES
# ==========================================

print("\nSEGMENTATION TERMINEE AVEC SUCCES !")
print("Nombre de clusters final :", kmeans.n_clusters)

print("\nGraphiques enregistres dans outputs/figures/")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].plot(valeurs_k, inerties, marker="o")
axes[0].set_title("Methode du coude")
axes[0].set_xlabel("K")
axes[0].set_ylabel("Inertie")
axes[0].grid(True)

axes[1].plot(valeurs_k, silhouettes, marker="o")
axes[1].set_title("Score de silhouette")
axes[1].set_xlabel("K")
axes[1].set_ylabel("Silhouette")
axes[1].grid(True)

plt.tight_layout()
if os.environ.get("SEGMENTATION_HEADLESS") != "1":
    plt.show()
else:
    plt.close("all")
