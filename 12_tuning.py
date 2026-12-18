"""Recherche sur le développement uniquement, sans lecture des scores du test."""
import json
from itertools import product
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             calinski_harabasz_score, pairwise_distances)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from evaluation_utils import load_evaluation_split, make_preprocessor, RANDOM_STATE
from segmentation_utils import OUTPUTS, FEATURES

train, _ = load_evaluation_split()
X = make_preprocessor().fit_transform(train[FEATURES]).to_numpy()
D = pairwise_distances(X)
np.fill_diagonal(D, 0)
rows = []
figures = OUTPUTS / "figures"
figures.mkdir(exist_ok=True)


def trial(name, cls, **params):
    row = dict(Modele=name, Parametres=json.dumps(params), Valide=False, Raison="", **params)
    rows.append(row)
    start = perf_counter()
    try:
        model = cls(**params)
        y = model.fit_predict(X)
        row["Temps_s"] = perf_counter() - start
        ok = y != -1
        k = len(np.unique(y[ok]))
        row.update(Taille_min=int(np.unique(y[ok], return_counts=True)[1].min()) if k else 0,
                   K=k, Bruit=int((~ok).sum()), Couverture_pct=100*ok.mean())
        if not 1 < k < ok.sum():
            raise ValueError("Moins de deux groupes ou un groupe par point classé")
        if k != params.get("n_clusters", params.get("n_components", k)):
            raise ValueError("Nombre de groupes observés inférieur au nombre demandé")
        if name == "GMM":
            if not model.converged_:
                raise ValueError("EM non convergé")
            row.update(AIC=model.aic(X), BIC=model.bic(X))
        if name == "K-Means":
            row.update(Inertie=model.inertia_, Iterations=model.n_iter_)
        data, labels = X[ok], y[ok]
        distances = D if ok.all() else D[np.ix_(ok, ok)]
        row.update(Silhouette=silhouette_score(distances, labels, metric="precomputed"),
                   Davies_Bouldin=davies_bouldin_score(data, labels),
                   Calinski_Harabasz=calinski_harabasz_score(data, labels), Valide=True)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        row["Raison"] = str(exc)
    row.setdefault("Temps_s", perf_counter()-start)
    row["Total_s"] = perf_counter()-start


ks = range(2, 11)
for k, init, n, limit in product(ks, ["k-means++", "random"], [10, 20, 30], [300, 500]):
    trial("K-Means", KMeans, n_clusters=k, init=init, n_init=n, max_iter=limit, random_state=RANDOM_STATE)
for k, link, metric in product(ks, ["ward", "complete", "average", "single"],
                               ["euclidean", "manhattan", "cosine"]):
    if link != "ward" or metric == "euclidean":
        trial("Agglomerative", AgglomerativeClustering, n_clusters=k, linkage=link, metric=metric)

fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
for m in (7, 14, 21):
    distances = np.sort(NearestNeighbors(n_neighbors=m).fit(X).kneighbors(X)[0][:, -1])
    radii = np.unique(np.quantile(distances, [.25, .5, .75, .85, .9, .95, .99]).round(4))
    line, = ax.plot(distances, label=f"min_samples = {m}")
    ax.scatter(np.searchsorted(distances, radii), radii, color=line.get_color(), s=24)
    for eps in radii:
        trial("DBSCAN", DBSCAN, eps=float(eps), min_samples=m)
ax.set(title="DBSCAN · rayons testés aux quantiles des distances",
       xlabel="Clients par distance croissante", ylabel="Distance au voisin de rang m (soi inclus)")
ax.legend()
fig.savefig(figures / "32_k_distance.png", dpi=300)
plt.close(fig)

for k, cov, n in product(ks, ["full", "tied", "diag", "spherical"], [1, 5]):
    trial("GMM", GaussianMixture, n_components=k, covariance_type=cov, n_init=n,
          random_state=RANDOM_STATE, max_iter=500)

results = pd.DataFrame(rows)
results.to_csv(OUTPUTS / "hyperparameter_results.csv", index=False)
best = {}
fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
for ax, (name, group) in zip(axes.flat, results.groupby("Modele", sort=False)):
    valid = group[group.Valide]
    metric = "BIC" if name == "GMM" else "Silhouette"
    if name == "DBSCAN":
        valid = valid[valid.Couverture_pct >= 80]
    if not valid.empty:
        winner = valid.sort_values(metric, ascending=metric == "BIC", kind="stable").iloc[0]
        best[name] = dict(params=json.loads(winner.Parametres), critere=metric,
                          valeur=winner[metric], couverture=winner.Couverture_pct)
    else:
        best[name] = None
    field = "eps" if name == "DBSCAN" else "K"
    for label, part in group[group.Valide].groupby({"K-Means":"init","Agglomerative":"linkage",
                                                   "DBSCAN":"min_samples","GMM":"covariance_type"}[name]):
        ax.scatter(part[field], part[metric], alpha=.7, label=label)
    ax.set(title=name, xlabel=field, ylabel=metric)
    ax.legend(fontsize=8)
fig.savefig(figures / "33_tuning.png", dpi=300)
plt.close(fig)
(OUTPUTS / "best_hyperparameters.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
print(results.groupby("Modele").Valide.agg(["size","sum"]), best)
