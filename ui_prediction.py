import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from segmentation_utils import FEATURES, predict_cluster, explain_point
from ui_common import (LABELS, artifact, segments_for, customers, recommendations,
                       plot, download, table, number, metrics)
import ui_science as science

def predict():
    fields = [
        ("Age", "pred_age", 40), ("Income", "pred_income", 50000.0),
        ("Total_Spending", "pred_spending", 500.0), ("Total_Purchases", "pred_purchases", 10),
        ("Recency", "pred_recency", 30), ("NumWebVisitsMonth", "pred_visits", 5),
        ("Children", "pred_children", 1),
    ]
    examples = science.result("prediction_examples", "Segment", *FEATURES)

    def fill(row=None):
        for field, key, default in fields:
            st.session_state[key] = default if row is None else type(default)(row[field])

    st.caption("Load a sample customer near a centroid, then run the prediction.")
    with st.container(horizontal=True):
        for i, row in examples.iterrows():
            st.button(row.Segment, key=f"example_{i}", on_click=fill, args=(row,))
        st.button("Reset", key="reset_prediction", icon=":material/restart_alt:", on_click=fill)
    values = {}
    with st.form("prediction_form"):
        for heading, group in [("Customer profile", fields[:2] + fields[-1:]),
                               ("Purchase behavior", fields[2:-1])]:
            st.markdown(f"**{heading}**")
            with st.container(horizontal=True, gap="small"):
                for name, key, default in group:
                    values[name] = st.number_input(
                        LABELS[name], min_value=1 if name == "Age" else type(default)(0),
                        max_value=126 if name == "Age" else None, value=None if key in st.session_state else default, key=key, width=185,
                        help="Number of days since the last purchase." if name == "Recency" else None,
                    )
        submitted = st.form_submit_button("Predict customer segment", key="predict_submit", type="primary",
                                          icon=":material/target:")
    model = artifact("kmeans_model.pkl", KMeans, "04_kmeans_clustering.py")
    scaler = artifact("scaler.pkl", StandardScaler, "03_feature_engineering.py")
    if not submitted:
        return
    try:
        cluster = predict_cluster(values, scaler, model)
    except ValueError as error:
        raise ValueError("Check the seven inputs and model feature order. Values must be finite, "
                         "nonnegative and at most 10¹². Age must be between 1 and 126.") from error
    mapping = segments_for(model)
    st.success(f"{mapping[cluster]} · cluster {cluster}")
    point = scaler.transform(pd.DataFrame([values], columns=FEATURES))[0]
    distances, detail, rival = explain_point(point, model, mapping, cluster)
    if np.max(np.abs(point)) > 5:
        st.warning("At least one value is more than five standard deviations from the mean. Interpret this prediction with caution.")
    st.caption("Distances to centroids use all seven standardized features. "
               "The shortest distance determines the segment. These distances do not represent probabilities.")
    table(pd.DataFrame({"Segment": [mapping[i] for i in np.argsort(distances)],
                        "Distance": np.sort(distances).round(4)}), "Distances in ascending order")
    detail["Variable"] = detail.Variable.map(LABELS)
    factors = detail[detail[rival] > 0].nlargest(2, rival).Variable.tolist()
    st.write(f"The nearest centroid belongs to {mapping[cluster]}. Compared with {rival}, "
             + ("the main factors supporting this assignment are " + " and ".join(factors) + "."
                if factors else "the distances are equal."))
    st.caption("For each alternative, a positive value favors the predicted cluster. "
               "The column sum equals the difference between the two squared distances.")
    plot(px.bar(detail, x=rival, y="Variable", orientation="h",
                labels={rival:"Squared distance difference relative to the second closest centroid"}),
         "Feature contributions relative to the nearest alternative centroid")
    table(detail.round(4), "Squared distance per feature and differences from other centroids")
    download(pd.DataFrame([{**values, "Cluster": cluster, "Segment": mapping[cluster],
                            **{f"Distance {mapping[i]}": d for i, d in enumerate(distances)}}]),
             "prediction.csv", "Download prediction")
    try:
        frame = customers(mapping)
        group = frame.loc[frame["Cluster"].eq(cluster)]
        means = group[FEATURES].mean()
        st.subheader("Segment profile")
        metrics([("Customers in segment", number(len(group))),
                 ("Average spending", number(means["Total_Spending"], 2)),
                 ("Average purchases", number(means["Total_Purchases"], 1))])
        profile = pd.DataFrame({"Feature": [LABELS[name] for name in FEATURES],
                                "This customer": [values[name] for name in FEATURES],
                                "Segment average": means.round(2).to_numpy()})
        table(profile, "Customer features and segment averages")
    except ValueError as error:
        st.warning(str(error))
    if model.n_clusters == 3:
        try:
            recommendation = recommendations(mapping).set_index("Cluster").loc[cluster]
            with st.container(border=True):
                st.subheader("Marketing recommendation")
                st.write(recommendation["Recommandation"])
                st.markdown(f"**Top category by spending** · {recommendation['Produit_Prefere']}")
                st.caption("This category has the highest average spending in the segment.")
        except ValueError as error:
            st.warning(str(error))
    else:
        st.info("VIP, regular and occasional customer campaigns require three segments.")


