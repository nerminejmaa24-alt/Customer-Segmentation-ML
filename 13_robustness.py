"""Validation inductive, stabilité sur intersections et sensibilité descriptive."""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import (adjusted_rand_score, silhouette_score,
                             calinski_harabasz_score, davies_bouldin_score)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from evaluation_utils import load_evaluation_split, make_preprocessor
from segmentation_utils import FEATURES, OUTPUTS, KM_PARAMS

best = json.loads((OUTPUTS / "best_hyperparameters.json").read_text())
train, test = load_evaluation_split()
assert set(train.ID).isdisjoint(test.ID)
prep = make_preprocessor()
x = prep.fit_transform(train[FEATURES])
z = prep.transform(test[FEATURES])


def scores(data, labels):
    k = len(np.unique(labels))
    if not 1 < k < len(labels):
        return dict(Raison="Nombre de groupes incompatible avec les indices")
    return dict(Silhouette=silhouette_score(data, labels),
                Davies_Bouldin=davies_bouldin_score(data, labels),
                Calinski_Harabasz=calinski_harabasz_score(data, labels))


def km(k, seed=42):
    return KMeans(n_clusters=k, **{**KM_PARAMS, "random_state": seed})


def record(rows, name, split, data, labels):
    mask = labels != -1
    counts = np.unique(labels[mask], return_counts=True)[1]
    rows.append(dict(Modele=name, Jeu=split, N=len(data), K=len(counts),
                     Effectifs=" / ".join(map(str, sorted(counts, reverse=True))),
                     Bruit=int((~mask).sum()), **scores(data[mask], labels[mask])))


validation = []
models = {"K-Means 2": km(2), "K-Means 3": km(3),
          "K-Means optimisé": KMeans(**best["K-Means"]["params"]),
          "GMM": GaussianMixture(**best["GMM"]["params"])}
for name, estimator in models.items():
    estimator.fit(x)
    for split, data in [("Train", x), ("Test", z)]:
        record(validation, name, split, data, estimator.predict(data))
for name, cls in [("Agglomerative", AgglomerativeClustering), ("DBSCAN", DBSCAN)]:
    if best[name]:
        labels = cls(**best[name]["params"]).fit_predict(x)
        record(validation, name, "Train", x, labels)
validation = pd.DataFrame(validation)
validation.to_csv(OUTPUTS / "train_test_results.csv", index=False)

stability = []
for k in (2, 3):
    baseline = km(k).fit_predict(x)
    for seed in range(10):
        y = km(k, seed).fit_predict(x)
        stability.append([k, "Initialisation", seed, len(x), adjusted_rand_score(baseline, y)])
        partitions = []
        for state in (seed, seed+100):
            sample = train.sample(frac=.8, random_state=state)
            data = make_preprocessor().fit_transform(sample[FEATURES])
            partitions.append(pd.Series(km(k).fit_predict(data), index=sample.ID))
        common = pd.concat(partitions, axis=1, join="inner")
        stability.append([k, "Sous-échantillons", seed, len(common), adjusted_rand_score(*common.values.T)])
stability = pd.DataFrame(stability, columns=["K", "Variation", "Graine", "Communs", "ARI"])
stability.to_csv(OUTPUTS / "model_stability_results.csv", index=False)
summary = stability.groupby(["K", "Variation"]).ARI.agg(["mean","std","min","max"]).reset_index()
summary.to_csv(OUTPUTS / "stability_summary.csv", index=False)

# Diagnostic après gel des réglages, sans retirer de clients.
raw = pd.read_csv(OUTPUTS / "customers_features.csv")[FEATURES]
q1, q3 = raw.Income.quantile([.25, .75])
bounds = (q1-1.5*(q3-q1), q3+1.5*(q3-q1))
limited = raw.assign(Income=raw.Income.clip(*bounds))
impact, centers, profiles = [], [], []
for k in (2, 3):
    for name, frame in [("Original", raw), ("Revenus bornés", limited)]:
        scaler = StandardScaler()
        data = scaler.fit_transform(frame)
        if name == "Original":
            data = pd.read_csv(OUTPUTS / "customers_scaled.csv").to_numpy()
        model = km(k).fit(data)
        labels = model.labels_
        if name == "Original":
            reference = labels
            grouped = raw.assign(Cluster=labels).groupby("Cluster")
            profiles.append(grouped.mean().assign(K=k, Nombre=grouped.size()).reset_index())
        means = pd.DataFrame(scaler.inverse_transform(model.cluster_centers_), columns=FEATURES)
        means = means.sort_values("Total_Spending", ascending=False)
        centers.append(means.assign(K=k, Scenario=name, Rang=range(1, k+1)))
        impact.append(dict(K=k, Scenario=name, Modifies=int(frame.Income.ne(raw.Income).sum()),
                           Inertie=model.inertia_, ARI=adjusted_rand_score(reference, labels),
                           **scores(data, labels)))
impact = pd.DataFrame(impact)
impact.to_csv(OUTPUTS / "outlier_sensitivity_results.csv", index=False)
pd.concat(centers).to_csv(OUTPUTS / "outlier_centroids.csv", index=False)
pd.concat(profiles).to_csv(OUTPUTS / "k_profiles.csv", index=False)
print(summary.round(4), validation.round(4).to_string(index=False), impact.round(4), sep="\n")
fig, axes = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")
stability.pivot_table(index="Variation", columns="K", values="ARI").plot.bar(
    ax=axes[0], rot=0, yerr=summary.pivot(index="Variation", columns="K", values="std"), capsize=3)
validation[validation.Modele.isin(models)].pivot(index="Modele", columns="Jeu", values="Silhouette").plot.bar(
    ax=axes[1], rot=20)
impact.pivot(index="K", columns="Scenario", values="Silhouette").plot.bar(ax=axes[2], rot=0)
for ax, title in zip(axes, ["ARI moyen ± écart-type", "Silhouette · train et test", "Silhouette · revenus extrêmes"]):
    ax.set_title(title)
fig.savefig(OUTPUTS / "figures/34_validation.png", dpi=300)
plt.close(fig)
