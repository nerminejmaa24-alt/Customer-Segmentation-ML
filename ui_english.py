"""English presentation of pipeline outputs. Keep source column names for calculations."""
from segmentation_utils import COLORS as SOURCE_COLORS

SEGMENT_NAMES = {
    "Clients VIP": "VIP customers",
    "Clients réguliers": "Regular customers",
    "Clients occasionnels": "Occasional customers",
}
SEGMENTS = list(SEGMENT_NAMES.values())
COLORS = {SEGMENT_NAMES[name]: color for name, color in SOURCE_COLORS.items()}

HEADERS = {
    "Year_Birth": "Birth year", "Marital_Status": "Marital status",
    "Kidhome": "Children at home (excluding teens)", "Teenhome": "Teenagers at home",
    "Dt_Customer": "Enrollment date", "MntWines": "Wine spending", "MntFruits": "Fruit spending",
    "MntMeatProducts": "Meat spending", "MntFishProducts": "Fish spending",
    "MntSweetProducts": "Sweets spending", "MntGoldProds": "Gold product spending",
    "NumDealsPurchases": "Discount purchases", "NumWebPurchases": "Online purchases",
    "NumCatalogPurchases": "Catalog purchases", "NumStorePurchases": "In-store purchases",
    **{f"AcceptedCmp{i}": f"Accepted campaign {i}" for i in range(1, 6)},
    "Complain": "Complaint", "Z_CostContact": "Contact cost", "Z_Revenue": "Revenue",
    "Response": "Latest campaign response",
    "Produit_Prefere": "Top category", "Recommandation": "Recommendation",
    "Revenu_Moyen": "Average income", "Depenses_Moyennes": "Average spending",
    "Priorite": "Priority", "Profil_Segment": "Segment profile",
    "Objectif_Marketing": "Marketing objective", "Action_Marketing": "Marketing action",
    "Canal": "Channel", "Frequence_Suivi": "Review frequency", "Action_A_B": "A/B test",
    "Groupe_Temoin": "Control group", "KPI_A_B": "Test KPI", "Fenetre_Jours": "Window (days)",
    "Mesure_Effet": "Effect measure", "Statut": "Status", "Temps_s": "Runtime (s)",
    "Clients_classes": "Assigned customers", "Bruit": "Noise", "Bruit_pct": "Noise (%)",
    "Couverture_pct": "Coverage (%)", "Raison": "Reason", "Valide": "Valid",
    "Parametres": "Parameters", "Taille_min": "Minimum size", "Inertie": "Inertia",
    "Jeu": "Dataset", "Effectifs": "Cluster sizes", "Modifies": "Modified records",
    "Rang": "Rank", "Nombre": "Count", "Pourcentage_Clients": "Customer share (%)",
    "Distance² retenue": "Assigned squared distance", "Davies_Bouldin": "Davies–Bouldin",
    "Calinski_Harabasz": "Calinski–Harabasz", "Total_s": "Total time (s)",
}

VALUES = {
    "Initialisation": "Initialization", "Sous-échantillons": "Subsamples",
    "K-Means optimisé": "Tuned K-Means", "Revenus bornés": "Capped income",
    "Moins de deux groupes ou un groupe par point classé": "Fewer than two clusters or one cluster per assigned point",
    "Panier moyen": "Average order value", "Nouvel achat": "Repeat purchase",
    "Fidélisation": "Retention", "Augmenter le panier moyen et fidéliser": "Increase average order value and retention",
    "Encourager un nouvel achat": "Encourage repeat purchases",
    "Fidéliser les clients à forte valeur": "Retain high-value customers",
    "Email / programme de fidélité": "Email / loyalty program", "Email / site web": "Email / website",
    "E-mail personnalisé / CRM": "Personalized email / CRM",
    "Panier moyen et taux de rétention": "Average order value and retention rate",
    "Taux de conversion": "Conversion rate", "Taux de réachat": "Repeat purchase rate",
    "Trimestriel": "Quarterly", "Mensuel": "Monthly",
    "Tester une offre de points de fidélité sur le prochain achat": "Test loyalty points on the next purchase",
    "Tester un coupon de réactivation chez les clients éligibles selon leur récence":
        "Test a win-back coupon for customers who qualify based on time since their last purchase",
    "Tester un avantage exclusif sur le produit préféré": "Test an exclusive benefit in the top category",
    "Communication habituelle, sans l'offre testée": "Usual communication without the test offer",
    "Part des clients ayant racheté sous 90 jours": "Share of customers buying again within 90 days",
    "Part des clients ayant racheté sous 60 jours": "Share of customers buying again within 60 days",
    "Part des clients ayant effectué un achat sous 30 jours": "Share of customers buying within 30 days",
    "Taux du groupe test moins taux témoin, en points de pourcentage":
        "Test group rate minus control group rate in percentage points",
    "Strategie proposee - non testee": "Proposed strategy, yet to be tested",
}

PHRASES = {
    "Revenu ": "Income ", ", dépenses ": ", spending ", ", achats ": ", purchases ",
    ", récence ": ", time since last purchase ", " jours, visites web ": " days, web visits ",
    "Programme de fidélité, points de récompense et vente croisée personnalisée autour de ":
        "Loyalty program, reward points and personalized cross-selling in ",
    "Promotions ciblées, coupons et offres de découverte sur ": "Targeted promotions, coupons and introductory offers in ",
    " ; réactivation selon la récence": ". Follow up based on time since the last purchase.",
    "Programme VIP, avantages exclusifs, offres premium et haut de gamme sur ":
        "VIP program, exclusive benefits and premium offers in ",
    "Points de fidélité et vente croisée personnalisée autour de la catégorie ":
        "Offer loyalty points and personalized cross-selling in ",
    " pour développer le panier moyen.": " to increase average order value.",
    "Coupon de découverte ciblé pour la catégorie ": "Offer a targeted introductory coupon for ",
    ". Relance si le délai depuis le dernier achat dépasse le seuil de campagne.":
        ". Follow up when the time since the last purchase exceeds the campaign threshold.",
    "Programme VIP et récompenses exclusives sur la gamme premium": "VIP program and exclusive premium rewards",
    "Vins": "Wine", "Viandes": "Meat", "Poissons": "Fish", "Sucreries": "Sweets",
    "Produits premium": "Gold products",
}


def english_text(value):
    if not isinstance(value, str):
        return value
    for source, target in PHRASES.items():
        value = value.replace(source, target)
    return value


def display_values(frame):
    if "Segment" in frame:
        frame["Segment"] = frame["Segment"].replace(SEGMENT_NAMES)
    for column in frame.select_dtypes(include=["object", "str"]):
        if column in {"Profil_Segment", "Action_Marketing", "Recommandation", "Produit_Prefere"}:
            frame[column] = frame[column].map(english_text)
        elif column in {"Variation", "Modele", "Scenario", "Raison", "Priorite", "Objectif_Marketing",
                        "Canal", "KPI", "Frequence_Suivi", "Action_A_B", "Groupe_Temoin", "KPI_A_B",
                        "Mesure_Effet", "Statut"}:
            frame[column] = frame[column].replace(VALUES)
    return frame
