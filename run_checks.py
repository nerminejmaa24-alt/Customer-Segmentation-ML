"""Verifications simples sans re-entrainement des modeles."""
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent
OUT = BASE / "outputs"
required = ["customers_cleaned.csv", "customers_scaled.csv", "customers_segmented.csv",
            "customers_recommendations.csv", "model_comparison.csv", "best_clustering_model.csv",
            "marketing_strategy_plan.csv"]
for name in required:
    assert (OUT / name).exists(), f"Fichier absent : outputs/{name}"
    assert (OUT / name).stat().st_size > 0, f"Fichier vide : {name}"
clients = pd.read_csv(OUT / "customers_recommendations.csv")
assert not clients.empty
assert {"Cluster", "Segment", "Recommandation"}.issubset(clients.columns)
assert clients["Cluster"].notna().all()
assert clients["Recommandation"].notna().all()
plan = pd.read_csv(OUT / "marketing_strategy_plan.csv")
assert plan["Cluster"].is_unique
assert set(plan["Cluster"]) == set(clients["Cluster"])
assert int(plan["Nombre_Clients"].sum()) == len(clients)
assert {"Objectif_Marketing", "Action_Marketing", "Canal", "KPI"}.issubset(plan.columns)
print(f"VERIFICATIONS REUSSIES : {len(clients)} clients, {len(plan)} segments, fichiers presents.")

# Contrat de bout en bout : lignes, catégories, modèle, scaler et scores.
import joblib
import numpy as np
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from segmentation_utils import FEATURES, SEGMENTS, build_cluster_labels, load_cluster_labels, predict_customer

clean = pd.read_csv(OUT / "customers_cleaned.csv")
features = pd.read_csv(OUT / "customers_features.csv")
scaled = pd.read_csv(OUT / "customers_scaled.csv")
segmented = pd.read_csv(OUT / "customers_segmented.csv")
model = joblib.load(OUT / "kmeans_model.pkl")
scaler = joblib.load(OUT / "scaler.pkl")
mapping = load_cluster_labels()
assert model.n_clusters == 3 and model.init == "k-means++" and model.random_state == 42
assert list(scaler.feature_names_in_) == list(model.feature_names_in_) == list(scaled.columns) == FEATURES
assert model.n_features_in_ == scaler.n_features_in_ == 7
assert len(clean) == len(features) == len(scaled) == len(segmented) == len(clients)
assert clean["ID"].is_unique
for frame in [features, segmented, clients]:
    assert frame["ID"].equals(clean["ID"]), "Ordre des clients incorrect"
np.testing.assert_allclose(scaler.transform(features[FEATURES]), scaled, atol=1e-12)
assert set(segmented["Cluster"]) == set(mapping) == set(range(3))
assert np.array_equal(model.predict(scaled), segmented["Cluster"])
assert (segmented.groupby("Cluster").size() > 0).all()
for frame in [segmented, clients, plan]:
    assert frame["Segment"].notna().all()
    assert frame["Segment"].equals(frame["Cluster"].map(mapping))
assert set(clients["Segment"]) == set(SEGMENTS)
rebuilt = build_cluster_labels(segmented).set_index("Cluster")["Segment"].to_dict()
assert rebuilt == mapping
# Les numéros de clusters peuvent être permutés sans changer les noms commerciaux.
permuted = segmented.copy()
permuted["Cluster"] = permuted["Cluster"].map({0: 2, 1: 0, 2: 1})
renamed = build_cluster_labels(permuted).set_index("Cluster")["Segment"]
assert permuted["Cluster"].map(renamed).equals(segmented["Segment"])
profiles = pd.read_csv(OUT / "cluster_profiles.csv").set_index("Cluster")
assert profiles["Nombre_Clients"].sum() == len(clean)
assert np.isclose(profiles["Pourcentage_Clients"].sum(), 100, atol=.02)
np.testing.assert_allclose(profiles[FEATURES], segmented.groupby("Cluster")[FEATURES].mean(), atol=.0051)
marketing = pd.read_csv(OUT / "marketing_segment_profiles.csv").set_index("Cluster")
for name in ["marketing_recommendations.csv", "validation_recommendations.csv"]:
    table = pd.read_csv(OUT / name).set_index("Cluster")
    assert table["Segment"].to_dict() == mapping
    assert table["Recommandation"].to_dict() == marketing["Recommandation"].to_dict()
for cluster, group in clients.groupby("Cluster"):
    assert group["Recommandation"].nunique() == 1
    assert group["Recommandation"].iloc[0] == marketing.loc[cluster, "Recommandation"]
    customer = features.loc[segmented["Cluster"] == cluster, FEATURES].iloc[0].to_dict()
    prediction = predict_customer(customer)
    assert prediction["Cluster"] == cluster and prediction["Segment"] == mapping[cluster]
for bad in [{}, dict(zip(FEATURES, [-1]*7)), dict(zip(FEATURES, [float('nan')]*7))]:
    try:
        predict_customer(bad)
    except ValueError:
        pass
    else:
        raise AssertionError("Entrée invalide acceptée")
actual = [silhouette_score(scaled, segmented["Cluster"]),
          davies_bouldin_score(scaled, segmented["Cluster"]),
          calinski_harabasz_score(scaled, segmented["Cluster"])]
comparison = pd.read_csv(OUT / "model_comparison.csv")
selected = pd.read_csv(OUT / "selected_clustering_model.csv")
validation = pd.read_csv(OUT / "model_validation_metrics.csv").set_index("Metrique")["Valeur"]
np.testing.assert_allclose(actual, validation.loc[["Score silhouette", "Davies-Bouldin", "Calinski-Harabasz"]].astype(float))
for table in [selected, comparison[(comparison["Modele"] == "K-Means") & (comparison["K"] == 3)]]:
    np.testing.assert_allclose(table[["Silhouette", "Davies_Bouldin", "Calinski_Harabasz"]].iloc[0], actual)
assert set(comparison.Modele) == {"K-Means", "Agglomerative", "GMM", "DBSCAN"}
for name in ("K-Means", "Agglomerative", "GMM"):
    part = comparison[comparison.Modele.eq(name)]
    assert sorted(part.K) == list(range(2, 11)) and part.Bruit.eq(0).all()
assert comparison.Temps_s.gt(0).all()
assert (comparison.Clients_classes + comparison.Bruit).eq(len(scaled)).all()
np.testing.assert_allclose(comparison.Couverture_pct, comparison.Clients_classes * 100 / len(scaled))
np.testing.assert_allclose(comparison.Couverture_pct + comparison.Bruit_pct, 100)
gmm = pd.read_csv(OUT / "gmm_criteria.csv")
for key in ("AIC", "BIC"):
    assert comparison[key].notna().equals(comparison.Modele.eq("GMM"))
    np.testing.assert_allclose(gmm["Delta_" + key], gmm[key] - gmm[key].min())
winner = pd.read_csv(OUT / "best_clustering_model.csv").iloc[0]
assert winner.Bruit == 0 and winner.Silhouette == comparison.loc[comparison.Bruit.eq(0), "Silhouette"].max()
pca = pd.read_csv(OUT / "comparison_cluster_labels.csv")
assert pca["Cluster_KMeans"].equals(segmented["Cluster"])
db = comparison[comparison.Modele.eq("DBSCAN")].iloc[0]
mask = pca.Cluster_DBSCAN.ne(-1)
assert (~mask).sum() == db.Bruit and pca.Cluster_DBSCAN[mask].nunique() == db.K
if 2 <= db.K < mask.sum():
    np.testing.assert_allclose(db.Silhouette, silhouette_score(scaled[mask], pca.Cluster_DBSCAN[mask]))
else:
    assert pd.isna(db.Silhouette)
assert pca.Cluster_GMM.nunique() == pca.Cluster_Agglomerative.nunique() == 3
print("COHÉRENCE K=3 RÉUSSIE : catégories, effectifs, artefacts, prédictions et métriques.")

from sklearn.base import clone
np.testing.assert_allclose(scaled.mean(), 0, atol=1e-10)
np.testing.assert_allclose(scaled.std(ddof=0), 1, atol=1e-10)
assert np.array_equal(clone(model).fit_predict(scaled), segmented.Cluster)
assert not features[FEATURES].isna().any().any()
assert pd.read_csv(OUT / "cluster_labels.csv").Profils_Distincts.all()
assert not set(pd.read_csv(OUT / "customers_train_split.csv").ID) & set(pd.read_csv(OUT / "customers_test_split.csv").ID)
tuning = pd.read_csv(OUT / "hyperparameter_results.csv")
assert "Taille_min" in tuning and len(tuning) == 291 and tuning.loc[~tuning.Valide, "Raison"].notna().all()
assert tuning.loc[tuning.Valide, "Silhouette"].between(-1,1).all()
assert not ((tuning.linkage=="ward") & (tuning.metric!="euclidean")).any()
stability = pd.read_csv(OUT / "model_stability_results.csv")
assert len(stability) == 40 and stability.ARI.between(-1,1).all()
assert pd.read_csv(OUT / "train_test_results.csv").query("Jeu=='Test'").N.eq(448).all()
np.testing.assert_allclose(pd.read_csv(OUT / "centroids.csv")[FEATURES], model.cluster_centers_)
for path in OUT.glob("*.csv"):
    frame = pd.read_csv(path)
    assert not frame.empty and frame.columns.is_unique, path
for i in range(1,35):
    assert any(p.stat().st_size > 1000 for p in (OUT/"figures").glob(f"{i:02d}_*.png")), i
for key, value in [("Income",1e30), ("Age",0), ("Age",127), ("Children",1.5), ("Recency",np.inf)]:
    try:
        predict_customer({**customer, key:value})
    except ValueError:
        continue
    raise AssertionError(key)
assert predict_customer({**customer,"Income":1e7})["Cluster"] in mapping

if __name__ == "__main__":
    import sys
    if "--dashboard" in sys.argv:
        from check_dashboard import check_dashboard
        check_dashboard()
