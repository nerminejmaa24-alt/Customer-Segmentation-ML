"""Test the deployable dashboard without intermediate training files."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from segmentation_utils import FEATURES, OUTPUTS as OUT, load_cluster_labels
from ui_english import HEADERS, SEGMENT_NAMES

BASE = Path(__file__).resolve().parent


def check_dashboard():
    mapping = load_cluster_labels()
    segmented = pd.read_csv(OUT / "customers_segmented.csv")
    features = pd.read_csv(OUT / "customers_features.csv")
    assert segmented["ID"].equals(features["ID"])
    comparison = pd.read_csv(OUT / "model_comparison.csv")
    app = AppTest.from_file(str(BASE / "app.py"), default_timeout=60).run()
    assert not app.exception
    assert [m.value for m in app.metric if m.label == "Visible segments"] == ["3"]
    assert len(app.get("plotly_chart")) >= 2
    distribution = json.loads(app.get("plotly_chart")[0].proto.spec)
    assert set(distribution["data"][0]["labels"]) == {
        "VIP customers", "Regular customers", "Occasional customers"
    }

    def navigate(page):
        menu = next(menu for menu in app.sidebar.radio if page in menu.options)
        menu.set_value(page).run()
        assert [m.value for m in app.sidebar.radio if m.value] == [page]
        assert app.title[0].value == page

    pages = [page for menu in app.sidebar.radio for page in menu.options]
    assert len(pages) == 13
    for page in pages:
        navigate(page)
        assert not app.exception and not app.error, (page, app.exception, app.error)
        for grid in app.dataframe:
            assert not set(grid.value.columns).intersection(HEADERS), page
        if page == "K-Means segmentation":
            specs = [json.loads(chart.proto.spec) for chart in app.get("plotly_chart")]
            pca_chart = next(spec for spec in specs if spec["layout"].get("title",{}).get("text","").startswith("PCA projection"))
            assert len(pca_chart["data"]) == 3
            assert len({trace["marker"]["color"] for trace in pca_chart["data"]}) == 3
        if page == "Customer prediction":
            assert len(app.number_input) == 7
            for i, example in pd.read_csv(OUT / "prediction_examples.csv").iterrows():
                app.button(key=f"example_{i}").click().run()
                app.button(key="predict_submit").click().run()
                assert not app.exception and app.success and SEGMENT_NAMES[example.Segment] in app.success[0].value, app.exception
                assert len(app.dataframe[1].value) == 7
                assert app.get("download_button")
            app.button(key="reset_prediction").click().run()
            assert app.number_input(key="pred_age").value == 40
            keys = dict(zip(FEATURES, ["pred_income","pred_spending","pred_purchases","pred_recency","pred_visits","pred_age","pred_children"]))
            for cluster in mapping:
                values = features.loc[segmented["Cluster"] == cluster, FEATURES].iloc[0].to_dict()
                for name, key in keys.items():
                    value = values[name] if name in ["Income", "Total_Spending"] else int(values[name])
                    app.number_input(key=key).set_value(value)
                app.button(key="predict_submit").click().run()
                assert not app.exception and not app.error
                distances = app.dataframe[0].value
                assert distances["Segment"].iloc[0] == SEGMENT_NAMES[mapping[cluster]]
                assert distances["Distance"].is_monotonic_increasing
                assert any(SEGMENT_NAMES[mapping[cluster]] in item.value for item in app.success)
        if page == "Model evaluation":
            assert set(app.dataframe[1].value.Model) == set(comparison.Modele)
            assert list(app.dataframe[2].value.columns) == ["K", "AIC", "BIC"]
            shown = app.dataframe[0].value
            assert shown["K"].tolist() == [2, 3]
            expected = comparison.loc[(comparison["Modele"] == "K-Means") & comparison["K"].isin([2, 3])]
            np.testing.assert_allclose(shown.iloc[:, 2:], expected[["Silhouette", "Davies_Bouldin", "Calinski_Harabasz"]].round(4))
            assert len(app.get("download_button")) == 3
            app.selectbox(key="tuning_model").set_value("DBSCAN").run()
            assert not app.exception and not app.error
            assert any("tested radii" in chart.proto.spec for chart in app.get("plotly_chart"))

    navigate("Overview")
    app.sidebar.multiselect(key="cluster_filter").set_value([next(iter(mapping))]).run()
    assert [m.value for m in app.metric if m.label == "Visible segments"] == ["1"]
    app.sidebar.multiselect(key="cluster_filter").set_value(list(mapping)).run()
    navigate("Customer explorer")
    for field in ["Income","Age"]:
        slider = app.sidebar.slider(key=field+"_range")
        original = slider.value
        bounds = (float(segmented[field].min()), float(segmented[field].median()))
        slider.set_value(bounds).run()
        assert len(app.dataframe[0].value) == segmented[field].between(*bounds).sum()
        app.sidebar.slider(key=field+"_range").set_value(original).run()
    cluster = next(iter(mapping))
    app.sidebar.multiselect(key="cluster_filter").set_value([cluster]).run()
    assert set(app.dataframe[0].value["Cluster"]) == {cluster}
    app.sidebar.checkbox(key="enable_spending_filter").check().run()
    spending = segmented.loc[segmented["Cluster"] == cluster, "Total_Spending"]
    low, high = float(spending.min()), float(spending.median())
    app.sidebar.slider(key="spending_range").set_value((low, high)).run()
    shown = app.dataframe[0].value
    assert len(shown) == spending.between(low, high).sum()
    app.text_input(key="customer_search").set_value("aucun-client-[test]").run()
    assert app.dataframe[0].value.empty and app.get("download_button")[0].proto.disabled
    app.text_input(key="customer_search").set_value("").run()
    assert not app.get("download_button")[0].proto.disabled
    app.sidebar.multiselect(key="cluster_filter").set_value([]).run()
    assert not app.exception and not app.error and app.dataframe[0].value.empty
    app.sidebar.button(key="reset_filters").click().run()
    assert not app.exception and not app.error
    assert len(app.dataframe[0].value) == len(segmented)
    assert not app.sidebar.checkbox(key="enable_spending_filter").value
    assert set(app.sidebar.multiselect(key="cluster_filter").value) == set(mapping)
    app.text_input(key="customer_search").set_value("no-match-test").run()
    app.sidebar.button(key="reset_filters").click().run()
    assert not app.text_input(key="customer_search").value
    assert len(app.dataframe[0].value) == len(segmented)
    navigate("Spending by product")
    app.multiselect(key="product_categories").set_value([]).run()
    app.sidebar.button(key="reset_filters").click().run()
    assert len(app.multiselect(key="product_categories").value) == 6
    assert not app.exception and not app.error
    print("Dashboard checks passed: 13 pages, predictions, charts, filters, reset and exports.")


if __name__ == "__main__":
    check_dashboard()
