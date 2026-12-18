"""Scientific views based on saved pipeline outputs."""
import pandas as pd
import plotly.express as px
import streamlit as st
from segmentation_utils import SOURCE, FEATURES
from ui_english import COLORS, HEADERS
from ui_common import LABELS, csv, metrics, plot, table, number, download


def result(name, *columns):
    return csv(name + ".csv", columns, "run_pipeline.py")


@st.cache_data(max_entries=2)
def raw_data(revision):
    return pd.read_csv(SOURCE, sep="\t")


def eda():
    raw = raw_data(SOURCE.stat().st_mtime_ns)
    clean = result("customers_features", *FEATURES)
    metrics([("Raw rows", len(raw)), ("After cleaning", len(clean)),
             ("Missing incomes imputed before filtering", int(raw.Income.isna().sum()))])
    st.caption("Missing incomes were filled with the median. Checks cover duplicates, dates and birth years from 1900 to 2026.")
    with st.expander("Preview and quality checks"):
        table(raw.head(12), "First rows of raw data")
        table(pd.DataFrame({"Variable": raw.columns, "Missing before": raw.isna().sum().values,
                            "Missing after": clean.reindex(columns=raw.columns).isna().sum().values}),
              "Missing values by stage")
        table(clean[FEATURES].describe().round(2).rename_axis("Statistic").reset_index(), "Descriptive statistics")
    field = st.selectbox("Distribution", FEATURES, format_func=LABELS.get)
    plot(px.histogram(clean, x=field, marginal="box", labels=LABELS), "Distribution and outliers")
    q1, q3 = clean[field].quantile([.25, .75])
    count = (~clean[field].between(q1-1.5*(q3-q1), q3+1.5*(q3-q1))).sum()
    st.caption(f"{count} observations fall outside the Tukey fences (1.5 times the interquartile range). The model retains them.")
    plot(px.imshow(clean[FEATURES].rename(columns=LABELS).corr(), zmin=-1, zmax=1,
                   color_continuous_scale="RdBu_r", text_auto=".2f", title="Pearson correlations"),
         "Correlations among the seven features")


def compare_k():
    st.subheader("Two versus three clusters · full dataset")
    frame = result("outlier_sensitivity_results", "Scenario", "K")
    table(frame[frame.Scenario.eq("Original")].drop(columns=["Scenario","Modifies","ARI"]).round(4),
          "Inertia and internal scores by K")
    table(result("k_profiles", "K", "Nombre").round(2), "Counts and averages for both partitions")
    st.caption("Two clusters separate customers more clearly. Three allow a mid-tier offer. "
               "Purchase counts alone cannot establish how regularly customers buy.")


def tuning():
    st.subheader("Hyperparameter search on development data")
    data = result("hyperparameter_results", "Modele", "Valide", "Raison")
    st.caption("Maximize silhouette with at least 80% coverage for DBSCAN. Minimize BIC for GMM. "
               "Invalid configurations remain visible. Separation scores use Euclidean distances.")
    name = st.selectbox("Method", data.Modele.unique(), key="tuning_model")
    part = data[data.Modele.eq(name)].dropna(axis=1, how="all")
    valid = part[part.Valide]
    if name == "DBSCAN":
        valid = valid[valid.Couverture_pct >= 80]
        neighbor_distances(part)
    key = "BIC" if name == "GMM" else "Silhouette"
    if len(valid):
        winner = valid.sort_values(key, ascending=key=="BIC", kind="stable").iloc[0]
        st.write(f"{key} · {number(winner[key],4)}")
        st.json(winner.Parametres)
        plot(px.scatter(valid, x="eps" if name=="DBSCAN" else "K", y=key,
                        labels=HEADERS, hover_data=["Parametres", "Temps_s", "Couverture_pct"]), "Eligible configurations")
    st.warning("The highest silhouette score for hierarchical clustering on development data isolates one customer. "
               "Check cluster sizes under Validation before drawing business conclusions.")
    table(part.round(5), "Configurations and rejection reasons")
    download(data, "hyperparameter_results.csv", "Download trials")
    scores = result("kmeans_evaluation", "K", "Inertie", "Silhouette")
    for column, field in zip(st.columns(2), ["Inertie","Silhouette"]):
        with column:
            plot(px.line(scores, x="K", y=field, markers=True, labels=HEADERS, title=HEADERS.get(field, field)), "Score by K")


def validation():
    st.subheader("Cluster stability")
    data = result("model_stability_results", "K", "Variation", "ARI")
    plot(px.box(data, x="Variation", y="ARI", color=data.K.astype(str), points="all",
                labels={"color":"K"}), "ARI by scenario and cluster count")
    table(result("stability_summary", "K").round(4), "ARI averages and spread")
    st.caption("The adjusted Rand index (ARI) measures agreement beyond chance for shared customers. "
               "Results for K = 3 vary more across samples. Ground truth labels are unavailable.")
    st.subheader("Training and held-out test sets")
    test = result("train_test_results", "Jeu", "Effectifs", "Silhouette")
    table(test.round(4), "Scores and cluster counts sorted by size")
    st.caption("Transformations are fitted on training data. Only K-Means and GMM predict on the test set. "
               "The other two algorithms are evaluated on development data only.")
    st.subheader("Sensitivity to income outliers")
    table(result("outlier_sensitivity_results", "Scenario").round(4), "Sensitivity to IQR capping")
    table(result("outlier_centroids", "Rang").round(2), "Centroids ranked by decreasing spending")
    st.caption("All customers are retained. IQR limits apply only to the sensitivity analysis.")
    compare_k()


def centers():
    data = result("centroids", "Segment", *FEATURES).set_index("Segment")[FEATURES]
    st.subheader("Full model centroids")
    st.caption("Standardized scale. Zero represents the overall mean. Customer filters do not affect centroids.")
    long = data.rename(columns=LABELS).reset_index().melt("Segment", var_name="Feature", value_name="z")
    radar = px.line_polar(long, r="z", theta="Feature", color="Segment", line_close=True,
                          color_discrete_map=COLORS, range_r=[min(-1.2, long.z.min()-.1), max(1.2,long.z.max()+.1)])
    radar.update_layout(margin=dict(l=95,r=95,t=45,b=55))
    st.plotly_chart(radar, alt="Centroid radar chart in standard deviations")
    plot(px.imshow(data.rename(columns=LABELS), color_continuous_scale="RdBu_r",
                   color_continuous_midpoint=0, text_auto=".2f", aspect="auto"), "Centroid heatmap")


def explain():
    centers()
    spread = result("centroid_spread", "Variable", "Amplitude_z")
    spread["Variable"] = spread.Variable.map(LABELS)
    plot(px.bar(spread, y="Variable", x="Amplitude_z", orientation="h",
                labels={"Amplitude_z":"Centroid range (standard deviations)"}),
         "Centroid range by feature")
    table(result("cluster_profiles", "Segment").round(2), "Averages in original units")
    st.write("For each feature, subtract the squared distance to the assigned centroid from the squared distance to the alternative. "
             "A positive difference favors the assigned segment. See Customer prediction for individual results. "
             "PCA is used only for visualization.")


def about():
    st.subheader("From customer analysis to campaign testing")
    st.write("This academic project uses the Customer Personality Analysis dataset to identify purchasing patterns "
             "without predefined labels and design personalized campaigns.")
    st.code("CSV → cleaning → 7 features → standardization → K-Means → profiles → marketing rules")
    st.write("Python, pandas and NumPy prepare the data. Scikit-learn fits the models. "
             "Joblib and CSV files connect the offline pipeline to Streamlit and Plotly. Matplotlib and Seaborn generate figures.")
    compare_k()
    st.write("The three profiles support offer testing. Next steps include validation over time, "
             "stability monitoring and controlled campaign experiments.")


def model_projections():
    models = {"Cluster_KMeans": "K-Means", "Cluster_Agglomerative": "Agglomerative",
              "Cluster_GMM": "GMM", "Cluster_DBSCAN": "DBSCAN"}
    coords = result("comparison_cluster_labels", "PCA1", "PCA2", *models)
    points = coords.rename(columns=models).melt(["PCA1", "PCA2"], var_name="Model", value_name="Cluster")
    points["Cluster"] = points.Cluster.astype(str).replace({"-1": "Noise"})
    fig = px.scatter(points, x="PCA1", y="PCA2", color="Cluster", facet_col="Model",
                     facet_col_wrap=2, opacity=.6, height=580, color_discrete_map={"Noise": "#888888"},
                     labels={"PCA1": "PC 1", "PCA2": "PC 2"}, title="PCA projections by model")
    fig.update_traces(marker_size=4)
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    plot(fig, "Four models on the same axes with DBSCAN noise in gray")


def neighbor_distances(trials):
    import numpy as np
    from sklearn.neighbors import NearestNeighbors
    from evaluation_utils import load_evaluation_split, make_preprocessor

    train, _ = load_evaluation_split()
    x = make_preprocessor().fit_transform(train[FEATURES]).to_numpy()
    fig = px.line(title="DBSCAN · tested radii by neighbor distance")
    for m, group in trials.groupby("min_samples"):
        distances = np.sort(NearestNeighbors(n_neighbors=int(m)).fit(x).kneighbors(x)[0][:, -1])
        radii = np.sort(group.eps.unique())
        color = px.colors.qualitative.Plotly[len(fig.data) // 2]
        fig.add_scatter(y=distances, mode="lines", name=f"min_samples = {int(m)}", line_color=color)
        fig.add_scatter(x=np.searchsorted(distances, radii), y=radii, mode="markers",
                        marker_color=color, name="Tested radii", showlegend=False)
    fig.update_layout(xaxis_title="Customers sorted by distance",
                      yaxis_title="Distance to neighbor m (including self)")
    plot(fig, "DBSCAN radii based on nearest-neighbor distances")
