"""Compare K=2 et K=3 sur cinq plis de validation communs."""
from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.model_selection import KFold
from evaluation_utils import MARKETING_K, RANDOM_STATE, load_evaluation_split, make_preprocessor
from segmentation_utils import KM_PARAMS, FEATURES, SEGMENTS, build_cluster_labels


OUTPUTS = Path(__file__).resolve().parent / "outputs"


def main():
    development, _ = load_evaluation_split()
    features = development[FEATURES]
    folds = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results = []
    segment_profiles = []

    for fold, (train, test) in enumerate(folds.split(features), start=1):
        preprocessor = make_preprocessor()
        train_features = features.iloc[train]
        test_features = features.iloc[test]
        train_scaled = preprocessor.fit_transform(train_features)
        test_scaled = preprocessor.transform(test_features)

        for k in (2, MARKETING_K):
            model = KMeans(n_clusters=k, **KM_PARAMS)
            model.fit(train_scaled)
            labels = model.predict(test_scaled)
            observed_clusters = len(set(labels))
            score = (
                silhouette_score(test_scaled, labels)
                if 1 < observed_clusters < len(test)
                else float("nan")
            )
            results.append({
                "Pli": fold,
                "K": k,
                "Clients_entrainement": len(train),
                "Clients_test": len(test),
                "Clusters_observes": observed_clusters,
                "Silhouette_test": score,
            })
            if k == MARKETING_K:
                training_profiles = build_cluster_labels(
                    train_features.assign(Cluster=model.labels_)
                )
                segment_mapping = training_profiles.set_index("Cluster")["Segment"]
                segments = pd.Series(labels, index=test_features.index).map(segment_mapping)
                profiles = test_features.assign(Segment=segments).groupby("Segment").agg(
                    Nombre_Clients=("Income", "size"),
                    Depenses_Moyennes=("Total_Spending", "mean"),
                    Achats_Moyens=("Total_Purchases", "mean"),
                ).reindex(SEGMENTS)
                profiles["Nombre_Clients"] = profiles["Nombre_Clients"].fillna(0).astype(int)
                profiles["Part_Clients_Pct"] = 100 * profiles["Nombre_Clients"] / len(test)
                profiles.insert(0, "Pli", fold)
                segment_profiles.append(profiles.reset_index())

    scores = pd.DataFrame(results)
    summary = scores.groupby("K", as_index=False).agg(
        Plis_valides=("Silhouette_test", "count"),
        Silhouette_moyenne=("Silhouette_test", "mean"),
        Silhouette_ecart_type=("Silhouette_test", "std"),
    )
    scores.to_csv(OUTPUTS / "cross_validation_scores.csv", index=False)
    summary.to_csv(OUTPUTS / "cross_validation_summary.csv", index=False)
    pd.concat(segment_profiles, ignore_index=True).to_csv(
        OUTPUTS / "cross_validation_segment_profiles.csv", index=False
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
