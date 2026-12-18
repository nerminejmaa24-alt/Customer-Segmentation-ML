"""Contrat commun aux scripts, au dashboard et aux predictions."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
OUTPUTS = BASE / "outputs"
SOURCE = BASE / "data" / "marketing_campaign.csv"
ASSETS = BASE / "report_assets"
MAIN_MODEL = "K-Means"
MARKETING_K = 3
RANDOM_STATE = 42
KM_PARAMS = dict(init="k-means++", n_init=10, max_iter=300, random_state=RANDOM_STATE)
FEATURES = ["Income", "Total_Spending", "Total_Purchases", "Recency",
            "NumWebVisitsMonth", "Age", "Children"]
SEGMENTS = ["Clients VIP", "Clients réguliers", "Clients occasionnels"]
COLORS = dict(zip(SEGMENTS, ["#B48611", "#2456B8", "#DD5922"]))
CHOICE_REASON = ("K = 3 est retenu pour distinguer trois segments marketing. "
                 "Le meilleur score statistique est présenté séparément ; "
                 "ce choix ne signifie pas que K = 3 maximise la silhouette.")


def build_cluster_labels(data):
    """Valeur = moyenne des dépenses et achats rapportés aux moyennes globales.

    Les revenus, la récence et les visites sont conservés pour interprétation.
    Les rangs sont relatifs : ils ne prouvent pas une séparation individuelle.
    """
    if data["Cluster"].isna().any() or data["Cluster"].nunique() != 3:
        raise ValueError("Trois clusters non vides sont requis.")
    profiles = data.groupby("Cluster")[FEATURES].mean()
    profiles["Nombre_Clients"] = data.groupby("Cluster").size()
    profiles["Pourcentage_Clients"] = profiles["Nombre_Clients"] / len(data) * 100
    commercial = ["Total_Spending", "Total_Purchases"]
    scale = data[commercial].mean().replace(0, 1)
    profiles["Valeur_Commerciale"] = profiles[commercial].div(scale).mean(axis=1)
    profiles = profiles.sort_values(["Valeur_Commerciale", "Total_Spending", "Total_Purchases"],
                                    ascending=False, kind="stable")
    profiles["Segment"] = SEGMENTS
    ordered = profiles[commercial].to_numpy()
    monotonic = bool((np.diff(ordered, axis=0) < 0).all())
    # Un écart inférieur à 10 % sur l'un des deux indicateurs est signalé.
    relative_gaps = (ordered[:-1] - ordered[1:]) / np.maximum(ordered[:-1], 1)
    clear = monotonic and bool((relative_gaps >= .10).all())
    profiles["Profils_Distincts"] = clear
    profiles["Diagnostic"] = (
        "Trois niveaux relatifs cohérents sur dépenses et achats ; chevauchements possibles."
        if clear else
        "ATTENTION : trois niveaux commerciaux insuffisamment distincts ou contradictoires ; "
        "les noms sont des rangs relatifs, à valider avant campagne."
    )
    return profiles.reset_index()


def cluster_mapping(labels):
    if set(labels["Cluster"]) != set(range(3)) or len(labels) != 3 or set(labels["Segment"]) != set(SEGMENTS):
        raise ValueError("Correspondance invalide : régénérer le pipeline.")
    return labels.set_index("Cluster")["Segment"].to_dict()


def load_cluster_labels(outputs=OUTPUTS):
    return cluster_mapping(pd.read_csv(Path(outputs) / "cluster_labels.csv"))


def predict_cluster(values, scaler, model):
    """Transforme sans fit, puis prédit avec les artefacts sauvegardés."""
    if set(values) != set(FEATURES):
        raise ValueError("Les sept variables sont obligatoires.")
    frame = pd.DataFrame([values], columns=FEATURES).apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(frame.to_numpy()).all() or (frame < 0).any().any():
        raise ValueError("Saisir sept nombres finis et positifs ou nuls.")
    if not 1 <= frame.at[0, "Age"] <= 126:
        raise ValueError("L'âge doit être compris entre 1 et 126 ans.")
    for name in ["Age", "Total_Purchases", "Recency", "NumWebVisitsMonth", "Children"]:
        if frame.at[0, name] % 1:
            raise ValueError(f"{name} doit être un entier.")
    if frame.to_numpy().max() > 1e12:
        raise ValueError("Valeur extrême hors plage numérique admise (10¹²).")
    for estimator in (scaler, model):
        if (getattr(estimator, "n_features_in_", None) != len(FEATURES)
                or list(getattr(estimator, "feature_names_in_", ())) != FEATURES):
            raise ValueError("L’ordre des variables des artefacts ne correspond pas à l’entraînement.")
    scaled = pd.DataFrame(scaler.transform(frame), columns=FEATURES)
    return int(model.predict(scaled)[0])


def predict_customer(values, outputs=OUTPUTS):
    outputs = Path(outputs)
    scaler = joblib.load(outputs / "scaler.pkl")
    model = joblib.load(outputs / "kmeans_model.pkl")
    cluster = predict_cluster(values, scaler, model)
    if model.n_clusters != 3:
        return {"Cluster": cluster, "Segment": f"Cluster {cluster}",
                "Description": f"Groupe K-Means {cluster}",
                "Recommandation": None, "Offres": None}
    mapping = load_cluster_labels(outputs)
    profiles = pd.read_csv(outputs / "marketing_segment_profiles.csv").set_index("Cluster")
    profile = profiles.loc[cluster]
    if profile["Segment"] != mapping[cluster]:
        raise ValueError("Recommandations incohérentes avec le modèle.")
    return {"Cluster": cluster, "Segment": mapping[cluster],
            "Description": (f"Profil moyen du groupe : dépenses {profile['Total_Spending']:.2f}, "
                            f"achats {profile['Total_Purchases']:.1f}, récence {profile['Recency']:.1f} jours."),
            "Recommandation": profile["Recommandation"], "Offres": profile["Produit_Prefere"]}


def explain_point(point, model, mapping, cluster):
    """Écarts additifs de distance carrée, concurrents moins groupe prédit."""
    squared = (model.cluster_centers_ - np.asarray(point)) ** 2
    distances = np.sqrt(squared.sum(axis=1))
    rivals = [i for i in np.argsort(distances) if i != cluster]
    details = pd.DataFrame({"Variable": FEATURES, "Distance² retenue": squared[cluster]})
    for rival in rivals:
        details[mapping[rival]] = squared[rival] - squared[cluster]
    return distances, details, mapping[rivals[0]]
