"""Centroïdes réels, rang des écarts et exemples prédits."""
import joblib
import pandas as pd
import numpy as np
from segmentation_utils import OUTPUTS, FEATURES, load_cluster_labels, explain_point

model = joblib.load(OUTPUTS / "kmeans_model.pkl")
scale = joblib.load(OUTPUTS / "scaler.pkl")
mapping = load_cluster_labels()
data = pd.read_csv(OUTPUTS / "customers_segmented.csv")
scaled = pd.DataFrame(scale.transform(data[FEATURES]), columns=FEATURES)
labels = model.predict(scaled)
assert np.array_equal(labels, data.Cluster)
centers = pd.DataFrame(model.cluster_centers_, columns=FEATURES)
centers.index.name = "Cluster"
centers.insert(0, "Segment", centers.index.map(mapping))
centers.to_csv(OUTPUTS / "centroids.csv")
spread = centers[FEATURES].max()-centers[FEATURES].min()
spread.sort_values(ascending=False).rename("Amplitude_z").to_csv(OUTPUTS / "centroid_spread.csv", index_label="Variable")
examples = []
for cluster, name in mapping.items():
    indices = np.flatnonzero(labels == cluster)
    distances = model.transform(scaled.iloc[indices])[:, cluster]
    i = indices[distances.argmin()]
    examples.append(data.iloc[i][["Segment", "Cluster", *FEATURES]])
    d, detail, _ = explain_point(scaled.iloc[i], model, mapping, cluster)
    np.testing.assert_allclose(d, model.transform(scaled.iloc[[i]])[0], atol=1e-8)
    for j in mapping:
        if j != cluster:
            np.testing.assert_allclose(detail[mapping[j]].sum(), d[j]**2-d[cluster]**2)
pd.DataFrame(examples).to_csv(OUTPUTS / "prediction_examples.csv", index=False)
print(spread.sort_values(ascending=False))
