"""Évalue le modèle marketing fixé à K=3 sur les 20 % réservés."""
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from evaluation_utils import MARKETING_K, RANDOM_STATE, load_evaluation_split, make_preprocessor
from segmentation_utils import KM_PARAMS, FEATURES, OUTPUTS, build_cluster_labels


def main():
    train, test = load_evaluation_split()
    preprocessor = make_preprocessor()
    train_scaled = preprocessor.fit_transform(train[FEATURES])
    test_scaled = preprocessor.transform(test[FEATURES])

    model = KMeans(n_clusters=MARKETING_K, **KM_PARAMS)
    train = train.assign(Cluster=model.fit_predict(train_scaled))
    mapping = build_cluster_labels(train).set_index("Cluster")["Segment"]
    test = test.assign(Cluster_Predit=model.predict(test_scaled))
    test["Segment"] = test["Cluster_Predit"].map(mapping)

    observed = test["Cluster_Predit"].nunique()
    score = (
        silhouette_score(test_scaled, test["Cluster_Predit"])
        if 1 < observed < len(test)
        else float("nan")
    )
    metrics = pd.DataFrame([{
        "Nombre_clients_entrainement": len(train),
        "Nombre_clients_test": len(test),
        "K_final_marketing": MARKETING_K,
        "Silhouette_test": score,
        "Clusters_observes_dans_test": observed,
    }])

    train.to_csv(OUTPUTS / "customers_train_split.csv", index=False)
    test.to_csv(OUTPUTS / "customers_test_split.csv", index=False)
    metrics.to_csv(OUTPUTS / "holdout_validation_metrics.csv", index=False)
    groups = test.groupby(["Cluster_Predit", "Segment"])
    profiles = groups[FEATURES].mean().round(2)
    profiles.insert(0, "Nombre_Clients", groups.size())
    profiles.to_csv(OUTPUTS / "holdout_test_cluster_profiles.csv")
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
