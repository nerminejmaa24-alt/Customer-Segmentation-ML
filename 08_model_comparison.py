
from time import perf_counter
import joblib
from sklearn.cluster import DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from segmentation_utils import FEATURES, CHOICE_REASON

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.cluster import KMeans, AgglomerativeClustering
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

OUTPUTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

RANDOM_STATE = 42
K_VALUES = range(2, 11)

# ==========================================
# ETAPE 2 : CHARGEMENT DES DONNEES
# ==========================================

print("\n======================================")
print("COMPARAISON DES ALGORITHMES CLUSTERING")
print("======================================")

fichier = OUTPUTS / "customers_scaled.csv"

if not fichier.exists():
    raise FileNotFoundError(
        "Le fichier customers_scaled.csv est introuvable. "
        "Execute d'abord 03_feature_engineering.py."
    )

X = pd.read_csv(fichier)

if X.empty:
    raise ValueError("Le fichier des donnees est vide.")

X = X.apply(pd.to_numeric, errors="coerce")

if X.isnull().any().any():
    raise ValueError(
        "Les donnees contiennent des valeurs "
        "manquantes ou non numeriques."
    )

if not np.isfinite(X.to_numpy()).all():
    raise ValueError(
        "Les donnees contiennent des valeurs infinies."
    )

print("\nNombre de clients :", len(X))
print("Nombre de variables :", X.shape[1])

if len(X) < 3:
    raise ValueError(
        "Au moins 3 clients sont necessaires."
    )

# ==========================================
# ETAPE 3 — Comparaison sur la même matrice standardisée
if list(X.columns) != FEATURES:
    raise ValueError("Vérifier les sept variables et leur ordre.")

rows = []
labels_pca = {}


def evaluate(name, estimator, k=None):
    start = perf_counter()
    labels = estimator.fit_predict(X)
    elapsed = perf_counter() - start
    mask = labels != -1
    n = int(mask.sum())
    groups = np.unique(labels[mask]).size
    row = dict(Modele=name, K=groups, Temps_s=elapsed, Clients_classes=n,
               Bruit=len(X)-n, Bruit_pct=100*(len(X)-n)/len(X),
               Couverture_pct=100*n/len(X))
    row["Raison"] = ""
    if name == "DBSCAN":
        row.update(eps=estimator.eps, min_samples=estimator.min_samples)
    if name == "GMM":
        if not estimator.converged_:
            row["Raison"] = "GMM non convergé"
        row.update(AIC=estimator.aic(X), BIC=estimator.bic(X))
    if k is not None and groups != k:
        row["Raison"] = f"{groups} groupes au lieu de {k}"
    if not 2 <= groups < n:
        row["Raison"] = "Moins de deux groupes ou un groupe par observation"
    row["Valide"] = not row["Raison"]
    if row["Valide"]:
        data, assigned = X.loc[mask], labels[mask]
        row.update(Silhouette=silhouette_score(data, assigned),
                   Davies_Bouldin=davies_bouldin_score(data, assigned),
                   Calinski_Harabasz=calinski_harabasz_score(data, assigned))
    if k == 3 or name == "DBSCAN":
        labels_pca[name] = labels
    rows.append(row)


for k in K_VALUES:
    evaluate("K-Means", KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10), k)
    evaluate("Agglomerative", AgglomerativeClustering(n_clusters=k, linkage="ward"), k)
    evaluate("GMM", GaussianMixture(n_components=k, random_state=RANDOM_STATE,
                                    n_init=5, max_iter=500), k)

evaluate("DBSCAN", DBSCAN(eps=1.15, min_samples=14))
final = joblib.load(OUTPUTS / "kmeans_model.pkl")
if final.n_clusters != 3 or not np.array_equal(final.predict(X), labels_pca["K-Means"]):
    raise ValueError("Le modèle métier ne correspond pas au K-Means réentraîné.")

results = pd.DataFrame(rows).sort_values(["Modele", "K"])
complete = results[results.Bruit.eq(0)].dropna(subset=["Silhouette"])
best = complete.nlargest(1, "Silhouette")
selected = complete.query("Modele == 'K-Means' and K == 3")
gmm = results[results.Modele.eq("GMM") & results.Valide].copy()
for criterion in ("AIC", "BIC"):
    gmm["Delta_" + criterion] = gmm[criterion] - gmm[criterion].min()

for name, frame in [("model_comparison", results), ("best_clustering_model", best),
                    ("selected_clustering_model", selected), ("gmm_criteria", gmm)]:
    frame.to_csv(OUTPUTS / f"{name}.csv", index=False)
print(results.round(4).to_string(index=False))
print("Meilleure silhouette à couverture complète", best.iloc[0].Modele, best.iloc[0].K)
print(CHOICE_REASON)

for index, (metric, title) in enumerate([
    ("Silhouette", "Silhouette ↑"), ("Davies_Bouldin", "Davies-Bouldin ↓"),
    ("Calinski_Harabasz", "Calinski-Harabasz ↑")], 28):
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    sns.lineplot(data=results[results.Modele.ne("DBSCAN")], x="K", y=metric,
                 hue="Modele", marker="o", ax=ax)
    ax.set(title=title, xlabel="Nombre de groupes imposé", ylabel=title, xticks=list(K_VALUES))
    fig.savefig(FIGURES / f"{index}_comparison_{metric.lower()}.png", dpi=180)
    plt.close(fig)

pca = PCA(n_components=2, svd_solver="full")
coords = pca.fit_transform(X)
export = pd.DataFrame(coords, columns=["PCA1", "PCA2"])
fig, axes = plt.subplots(2, 2, figsize=(13, 10), sharex=True, sharey=True, layout="constrained")
for ax, (name, labels) in zip(axes.flat, labels_pca.items()):
    export["Cluster_" + name.replace("-", "")] = labels
    for group in np.unique(labels):
        noise = group == -1
        ax.scatter(*coords[labels == group].T, s=12, alpha=.65,
                   color="#89929E" if noise else plt.get_cmap("tab10")(int(group) % 10),
                   label="Bruit" if noise else str(group))
    detail = f"{sum(labels == -1)} hors groupes" if name == "DBSCAN" else "K = 3"
    ax.set_title(f"{name} · {detail}")
    ax.legend(fontsize=8, ncol=3)
    ax.set_xlabel(f"CP1 ({pca.explained_variance_ratio_[0]:.1%})")
    ax.set_ylabel(f"CP2 ({pca.explained_variance_ratio_[1]:.1%})")
fig.suptitle("Projection commune des clients · identifiants propres à chaque modèle")
fig.savefig(FIGURES / "31_comparison_pca.png", dpi=180)
plt.close(fig)
export.to_csv(OUTPUTS / "comparison_cluster_labels.csv", index=False)
