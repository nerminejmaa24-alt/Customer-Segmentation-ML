import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from segmentation_utils import FEATURES, MAIN_MODEL
from ui_english import SEGMENTS, COLORS
from ui_common import (PRODUCTS, LABELS, METRICS, csv, artifact, segments_for, customers, recommendations,
                       with_segments, project_pca, plot, download, table, number, metrics, profile_means)
import ui_science as science

from ui_prediction import predict

st.set_page_config(page_title="Customer Analytics", page_icon=":material/insights:", layout="wide")

PAGES = [
    "Overview", "K-Means segmentation", "Customer profiles", "Spending by product",
    "Marketing recommendations", "Marketing plan & KPIs", "Model evaluation",
    "Customer explorer", "Customer prediction",
    "Data analysis", "Validation", "Explainability", "About",
]
def evaluate():
    comparison = csv("model_comparison.csv", ["Modele", "K", *METRICS, "Bruit", "Bruit_pct", "Couverture_pct", "Temps_s", "AIC", "BIC"], "08_model_comparison.py")
    focused = comparison.loc[comparison["Modele"].eq("K-Means") & comparison["K"].isin([2, 3])].sort_values("K")
    focused = focused[["Modele", "K", *METRICS]].copy()
    focused[list(METRICS)] = focused[list(METRICS)].apply(pd.to_numeric, errors="coerce")
    if focused["K"].tolist() != [2, 3] or not np.isfinite(focused[list(METRICS)].to_numpy()).all():
        raise ValueError("model_comparison.csv must include numeric K-Means scores for K = 2 and K = 3.")
    table(focused.rename(columns={key: f"{label} {direction}" for key, (label, direction, _) in METRICS.items()})
          .round(4), "Internal scores for two and three K-Means clusters")
    download(focused, "evaluation_kmeans_k2_k3.csv", "Download scores for K = 2 and K = 3")
    st.caption("↑ Higher is better · ↓ Lower is better. All three scores include every assigned customer.")
    with st.container(horizontal=True):
        for key, (label, direction, meaning) in METRICS.items():
            k2, k3 = focused[key]
            best = "Tie" if k2 == k3 else f"K = {2 if (k2 > k3) == (direction == '↑') else 3}"
            with st.container(border=True, width=240):
                st.metric(f"{label} {direction}", best, help=meaning)
    st.markdown(
        "**K = 2.** Two groups simplify targeting but may combine "
        "regular and occasional customers.\n\n"
        "**K = 3.** Three groups support more targeted campaigns when profiles are distinct enough. "
        "Separation may decrease and more campaigns may be needed.\n\n"
        "These scores describe the structure of the observed clusters. "
        "Run a campaign test to measure the impact of offers on purchases."
    )
    try:
        model = artifact("kmeans_model.pkl", KMeans, "04_kmeans_clustering.py")
        st.info(f"Prediction model · K-Means, K = {model.n_clusters}.")
        if model.n_clusters == 3:
            st.caption("K = 3 was chosen to distinguish three marketing profiles.")
    except ValueError as error:
        st.warning(str(error))

    st.subheader("Comparison of four algorithms")
    full = comparison[comparison.Bruit.eq(0)].dropna(subset=["Silhouette"])
    best = full.loc[full.Silhouette.idxmax()]
    st.write(f"Highest silhouette score with full coverage · {best.Modele}, "
             f"K = {best.K} ({number(best.Silhouette, 4)}).")
    st.caption("K-Means assigns each new customer to the nearest centroid. "
               "This makes the three marketing profiles easy to explain.")
    fixed = comparison[comparison.Modele.ne("DBSCAN")]
    indicators = {**METRICS, "Temps_s": ("Training time (s)", "↓", "")}
    chosen = st.selectbox("Metric to compare", list(indicators), format_func=lambda key: indicators[key][0])
    label, direction, _ = indicators[chosen]
    plot(px.line(fixed, x="K", y=chosen, color="Modele", markers=True,
                 labels={chosen: f"{label} {direction}", "K": "Specified cluster count", **LABELS},
                 title=f"{label} by algorithm"), f"{label} by specified cluster count")
    st.subheader("DBSCAN · density-based clusters")
    db = comparison.loc[comparison.Modele.eq("DBSCAN")].iloc[0]
    metrics([("Clusters", number(db.K)), ("Noise", f"{number(db.Bruit)} ({number(db.Bruit_pct, 2)}%)"),
             ("Coverage", f"{number(db.Couverture_pct, 2)}%")])
    st.caption(f"Radius {number(db.eps, 2)} · minimum {number(db.min_samples)} points. "
               "Scores exclude noise and remain blank if fewer than two clusters are detected. "
               "Only configurations with full coverage qualify for the overall ranking.")
    columns = ["Modele", "K", *METRICS, "Temps_s", "Clients_classes", "Couverture_pct"]
    table(comparison[columns].round(4), "Scores, runtime in seconds and coverage by configuration")
    st.subheader("GMM · selecting the number of components")
    gmm = fixed.loc[fixed.Modele.eq("GMM"), ["K", "AIC", "BIC"]]
    st.write("Lowest values across tested GMM configurations · " + " · ".join(
        f"{key} at K = {gmm.loc[gmm[key].idxmin(), 'K']}" for key in ("AIC", "BIC")))
    table(gmm.round(2), "Information criteria to minimize for GMM")
    science.model_projections()
    st.caption("Colors identify clusters within each model. Scores use all seven dimensions.")
    download(comparison, "model_comparison.csv", "Download full comparison")


def overview(frame, mapping):
    indicators = [
        ("Customers", number(len(frame))),
        ("Visible segments", frame["Cluster"].nunique()),
        ("Average spending", number(frame["Total_Spending"].mean(), 2)),
        ("Average income", number(frame["Income"].mean(), 2)),
    ]
    st.html("""
        <style>
        @media (max-width: 600px) {
            .st-key-overview_metrics [data-testid="stMetricValue"] {
                font-size: 1.35rem;
            }
        }
        </style>
    """)
    with st.grid(4, min_column_width=158, gap="xsmall", key="overview_metrics"):
        for label, value in indicators:
            st.metric(label, value, border=True, height="stretch")
    if frame.empty:
        return
    summary = profile_means(frame)
    summary["Share (%)"] = (100 * summary["Nombre_Clients"] / len(frame)).round(1)
    if len(mapping) == 3:
        summary = summary.set_index("Segment").reindex(
            [segment for segment in SEGMENTS if segment in summary["Segment"].values]
        ).reset_index()
    st.subheader("Segment comparison")
    left, right = st.columns([1, 1.35])
    with left:
        share = px.pie(summary, names="Segment", labels=LABELS, values="Nombre_Clients", color="Segment",
                       color_discrete_map=COLORS, hole=.68, title="Customer distribution")
        share.update_layout(height=285)
        share.update_traces(sort=False, textinfo="percent", textposition="inside")
        share.add_annotation(x=.5, y=.5, text=f"<b>{number(len(frame))}</b><br>customers",
                             showarrow=False, font=dict(size=16))
        plot(share, "Share of customers by segment")
    with right:
        spending = px.bar(summary.iloc[::-1], x="Total_Spending", y="Segment", color="Segment",
                          orientation="h", color_discrete_map=COLORS,
                          labels={**LABELS, "Total_Spending": "Average spending"},
                          title="Average spending by segment")
        spending.update_layout(height=285)
        spending.update_yaxes(title_text=None)
        plot(spending, "Average spending by segment", color_legend=False)
    if len(mapping) == 3:
        try:
            offers = recommendations(mapping).set_index("Cluster")["Produit_Prefere"]
            summary["Produit_Prefere"] = summary["Cluster"].map(offers)
        except ValueError as error:
            st.warning(str(error))
    st.subheader("Segment summary")
    table(summary.round(2), "Customer counts and average profiles for filtered segments")
    download(summary.round(2), "segment_summary.csv", "Download summary")

    st.subheader("Segmentation quality")
    selected = science.result("selected_clustering_model", *METRICS).iloc[0]
    st.caption(f"Full model · {MAIN_MODEL} · {len(FEATURES)} standardized features")
    for column, (key, (label, _, meaning)) in zip(st.columns(len(METRICS)), METRICS.items()):
        column.metric(label, number(selected[key], 4), border=True, help=meaning)


def segmentation(frame, all_clients):
    if not frame.empty:
        plot(px.scatter(frame, x="Income", y="Total_Spending", color="Segment", hover_data=["ID"],
                        labels=LABELS, color_discrete_map=COLORS, title="Income and spending by segment"),
             "Customer income versus spending")
        try:
            scaler = artifact("scaler.pkl", StandardScaler, "03_feature_engineering.py")
            coordinates, explained = project_pca(scaler.transform(all_clients[FEATURES]))
            view = frame.join(pd.DataFrame(coordinates, index=all_clients.index, columns=["PCA1", "PCA2"]))
            plot(px.scatter(view, x="PCA1", y="PCA2", color="Segment", hover_data=["ID"],
                            color_discrete_map=COLORS, title="PCA projection by segment",
                            labels={"PCA1": f"PC 1 ({explained[0]:.1%})", "PCA2": f"PC 2 ({explained[1]:.1%})"}),
                 "Customers projected onto the first two principal components")
        except ValueError as error:
            st.warning(str(error))
        summary = profile_means(frame).round(2)
        table(summary, "Seven feature averages by cluster")
        download(summary, "cluster_profiles.csv", "Download filtered profiles")
    st.subheader("Choosing the number of clusters")
    evaluation = csv("kmeans_evaluation.csv", ["K", "Inertie", "Silhouette"], "04_kmeans_clustering.py")
    for column, metric in zip(st.columns(2), ["Inertie", "Silhouette"]):
        with column:
            plot(px.line(evaluation, x="K", y=metric, markers=True, labels={"Inertie": "Inertia"}, title=metric.replace("Inertie", "Inertia")), "Score by K")


def profiles(frame):
    with st.container(horizontal=True):
        for item in profile_means(frame).itertuples():
            with st.container(border=True, width=275):
                st.markdown(f"**{item.Segment}**")
                st.metric("Average spending", number(item.Total_Spending, 2))
                st.caption(f"{item.Nombre_Clients} customers · {number(item.Total_Purchases,1)} purchases on average")
    variable = st.selectbox("Feature", FEATURES, format_func=LABELS.get)
    summary = profile_means(frame).round(2)
    left, right = st.columns(2)
    with left:
        plot(px.bar(summary, x="Segment", y=variable, color="Segment", labels=LABELS,
                    color_discrete_map=COLORS, title="Average by segment"), "Averages by segment", color_legend=False)
    with right:
        plot(px.box(frame, x="Segment", y=variable, color="Segment", labels=LABELS,
                    color_discrete_map=COLORS, title="Distribution by segment"), "Distribution by segment", color_legend=False)
    table(summary, "Average profiles and counts for filtered customers")
    download(summary, "customer_profiles.csv", "Download profile comparison")


def products(frame):
    available = [column for column in PRODUCTS if column in frame]
    if not available:
        raise ValueError("Product spending columns are missing from customers_segmented.csv.")
    selected = st.multiselect("Product categories", available, default=available, format_func=PRODUCTS.get,
                              key="product_categories")
    if not selected:
        st.info("Select at least one product category.")
        return
    spending = frame.groupby("Segment")[selected].mean().rename(columns=PRODUCTS).reset_index()
    long = spending.melt(id_vars="Segment", var_name="Product", value_name="Average spending")
    plot(px.bar(long, x="Product", y="Average spending", color="Segment", barmode="group",
                color_discrete_map=COLORS), "Average spending by category and segment")
    table(spending.round(2), "Average spending by product category")
    download(spending.round(2), "product_spending.csv", "Download spending by product")


def marketing(mapping, clusters):
    frame = recommendations(mapping)
    frame = frame.loc[frame["Cluster"].isin(clusters)]
    st.caption("K-Means identifies customer groups. The proposed offers still need to be tested against the KPIs.")
    plans = science.result("marketing_strategy_plan", "Cluster","Canal","KPI").set_index("Cluster")
    for row in frame.itertuples():
        with st.container(border=True):
            st.subheader(row.Segment)
            st.markdown(f"**Top category by spending** · {row.Produit_Prefere}")
            st.write(row.Recommandation)
            plan = plans.loc[row.Cluster]
            st.write(plan.Profil_Segment)
            st.caption(f"{plan.Objectif_Marketing} · {plan.Canal} · KPI to track · {plan.KPI}")
    download(frame, "marketing_recommendations.csv", "Download recommendations")


def action_plan(mapping, clusters):
    if len(mapping) != 3:
        raise ValueError("The marketing plan requires three segments.")
    required = ["Cluster", "Segment", "Nombre_Clients", "Revenu_Moyen", "Depenses_Moyennes",
                "Objectif_Marketing", "Action_Marketing", "Canal", "KPI", "Frequence_Suivi"]
    plan = with_segments(csv("marketing_strategy_plan.csv", required, "09_marketing_strategy.py"),
                         mapping, "marketing_strategy_plan.csv")
    if not plan["Cluster"].is_unique or set(plan["Cluster"]) != set(mapping):
        raise ValueError("The marketing plan must include each cluster exactly once.")
    plan = plan.loc[plan["Cluster"].isin(clusters)]
    st.caption("Test these proposals and measure KPIs in real campaigns. Counts and averages "
               "refer to each full segment.")
    for row in plan.itertuples():
        with st.expander(f"{row.Segment} · {row.Priorite}", expanded=True):
            metrics([("Customers", number(row.Nombre_Clients)), ("Average income", number(row.Revenu_Moyen, 2)),
                     ("Average spending", number(row.Depenses_Moyennes, 2))])
            st.markdown(f"**Objective** · {row.Objectif_Marketing}\n\n**Action** · {row.Action_Marketing}\n\n"
                        f"**Channel** · {row.Canal}\n\n**KPI** · {row.KPI} ({row.Frequence_Suivi})")
            if all(pd.notna(getattr(row, field, None))
                   for field in ("Action_A_B", "Groupe_Temoin", "KPI_A_B", "Mesure_Effet")):
                st.markdown(f"**A/B test** · {row.Action_A_B}\n\n**Control group** · {row.Groupe_Temoin}\n\n"
                            f"**Outcome** · {row.KPI_A_B}\n\n**Calculation** · {row.Mesure_Effet}")
    table(plan, "Marketing plan for selected segments")
    download(plan, "marketing_strategy_plan.csv", "Download marketing plan")


def explore(frame, mapping):
    if len(mapping) == 3:
        try:
            frame = frame.merge(recommendations(mapping).drop(columns="Segment"), on="Cluster", how="left")
        except ValueError as error:
            st.warning(str(error))
    search = st.text_input("Search by ID or value", key="customer_search").strip()
    if search:
        match = frame.astype(str).apply(lambda col: col.str.contains(search, case=False, regex=False)).any(axis=1)
        frame = frame.loc[match]
    st.caption(f"{number(len(frame))} results")
    table(frame, "Customers matching the filters and search")
    download(frame, "filtered_customers.csv", "Download filtered data")


def reset_filters():
    for key in ("cluster_filter", "enable_spending_filter", "spending_range", "Income_range",
                "Age_range", "customer_search", "product_categories"):
        st.session_state.pop(key, None)


def filter_clients(frame, mapping):
    st.sidebar.divider()
    st.sidebar.subheader("Customer filters")
    st.sidebar.button("Reset all filters", key="reset_filters", icon=":material/restart_alt:",
                      on_click=reset_filters, width="stretch")
    clusters = st.sidebar.multiselect("Segments", list(mapping), default=list(mapping),
                                      format_func=mapping.get, key="cluster_filter")
    subset = frame.loc[frame["Cluster"].isin(clusters)]
    if page not in {PAGES[4], PAGES[5]} and st.sidebar.checkbox("Filter by spending", key="enable_spending_filter"):
        minimum, maximum = float(frame["Total_Spending"].min()), float(frame["Total_Spending"].max())
        if minimum < maximum:
            low, high = st.sidebar.slider("Total spending", minimum, maximum, (minimum, maximum), key="spending_range")
            subset = subset.loc[subset["Total_Spending"].between(low, high)]
    if page not in {PAGES[4], PAGES[5]}:
        for field in ["Income", "Age"]:
            lo, hi = float(frame[field].min()), float(frame[field].max())
            if lo < hi:
                bounds = st.sidebar.slider(LABELS[field], lo, hi, (lo, hi), key=field+"_range")
                subset = subset[subset[field].between(*bounds)]
    st.sidebar.caption(f"{number(len(subset))} / {number(len(frame))} customers")
    if subset.empty:
        st.info("No customers match the selected filters.")
    return subset, clusters


NAV_GROUPS = {
    ":material/dashboard: Customer insights": [0, 2, 3, 7],
    ":material/campaign: Marketing actions": [8, 4, 5],
    ":material/science: Data and modeling": [9, 1, 6, 10, 11, 12],
}


def select_page(active):
    for group in NAV_GROUPS:
        if group != active:
            st.session_state[group] = None


st.sidebar.header(":material/insights: Customer Analytics")
with st.sidebar.container(gap="small"):
    for group, indices in NAV_GROUPS.items():
        if group not in st.session_state:
            st.session_state[group] = PAGES[0] if 0 in indices else None
        st.radio(group, [PAGES[i] for i in indices], index=None, key=group,
                 on_change=select_page, args=(group,))
page = next(st.session_state[group] for group in NAV_GROUPS if st.session_state[group])
st.title(page)
if page == PAGES[0]:
    st.caption("Customer segmentation · distribution, spending and purchasing patterns")
elif page == PAGES[8]:
    st.caption("Enter customer details for the same time period used in the training data.")
try:
    if page == PAGES[6]:
        evaluate()
        science.tuning()
    elif page in PAGES[9:]:
        [science.eda, science.validation, science.explain, science.about][PAGES.index(page)-9]()
    elif page == PAGES[8]:
        predict()
    else:
        model = artifact("kmeans_model.pkl", KMeans, "04_kmeans_clustering.py")
        mapping = segments_for(model)
        all_clients = customers(mapping)
        filtered, clusters = filter_clients(all_clients, mapping)
        if page == PAGES[0]:
            overview(filtered, mapping)
        elif page == PAGES[1]:
            segmentation(filtered, all_clients)
            science.compare_k()
            explore(filtered, mapping)
        elif page == PAGES[7]:
            explore(filtered, mapping)
        elif not filtered.empty:
            if page == PAGES[2]:
                profiles(filtered)
                science.centers()
                products(filtered)
            elif page == PAGES[3]:
                products(filtered)
            elif page == PAGES[4]:
                marketing(mapping, clusters)
            elif page == PAGES[5]:
                action_plan(mapping, clusters)
except ValueError as error:
    st.error(str(error))
except (OSError, KeyError, IndexError, AttributeError):
    import logging
    logging.exception("Missing or incompatible dashboard resource")
    st.error("Missing or incompatible resource. Check the application logs and run run_pipeline.py again.")

