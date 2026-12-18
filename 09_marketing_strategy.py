"""Generation d'un plan marketing explicable a partir des profils existants."""
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent
OUTPUTS = BASE / "outputs"

STRATEGIES = {
    "Clients VIP": ("Fidéliser les clients à forte valeur", "Programme VIP, avantages exclusifs, offres premium et haut de gamme sur {produit}", "E-mail personnalisé / CRM", "Taux de réachat", "Mensuel"),
    "Clients occasionnels": ("Encourager un nouvel achat", "Promotions ciblées, coupons et offres de découverte sur {produit} ; réactivation selon la récence", "Email / site web", "Taux de conversion", "Mensuel"),
    "Clients a reactiver": ("Reactiver les clients inactifs", "Campagne de reactivation avec une offre limitee sur {produit}", "Email", "Taux de reactivation", "Mensuel"),
    "Clients réguliers": ("Augmenter le panier moyen et fidéliser", "Programme de fidélité, points de récompense et vente croisée personnalisée autour de {produit}", "Email / programme de fidélité", "Panier moyen et taux de rétention", "Trimestriel"),
    "Clients petits budgets": ("Faciliter un achat adapte au budget", "Packs economiques et promotions sur {produit}", "Site web / email", "Taux de conversion", "Mensuel"),
}

EXPERIMENTS = {
    "Clients VIP": ("Tester un avantage exclusif sur le produit préféré",
                    "Part des clients ayant racheté sous 60 jours", 60),
    "Clients réguliers": ("Tester une offre de points de fidélité sur le prochain achat",
                         "Part des clients ayant racheté sous 90 jours", 90),
    "Clients occasionnels": ("Tester un coupon de réactivation chez les clients éligibles selon leur récence",
                             "Part des clients ayant effectué un achat sous 30 jours", 30),
}


def generer_plan(profils: pd.DataFrame) -> pd.DataFrame:
    colonnes = ["Cluster", "Segment", "Nombre_Clients", "Income", "Total_Spending", "Produit_Prefere"]
    manquantes = sorted(set(colonnes) - set(profils.columns))
    if manquantes:
        raise ValueError(f"Colonnes manquantes dans les profils : {manquantes}")
    lignes = []
    for _, ligne in profils.iterrows():
        segment = str(ligne["Segment"])
        produit = str(ligne["Produit_Prefere"])
        objectif, action, canal, kpi, frequence = STRATEGIES.get(segment, (
            "Ameliorer l'engagement", "Tester des offres ciblees sur {produit}",
            "Email / site web", "Taux de conversion", "Mensuel"))
        test, critere, jours = EXPERIMENTS.get(segment, (
            action.format(produit=produit), "Part des clients ayant acheté sous 30 jours", 30))
        lignes.append({
            "Cluster": int(ligne["Cluster"]), "Segment": segment,
            "Nombre_Clients": int(ligne["Nombre_Clients"]),
            "Revenu_Moyen": round(float(ligne["Income"]), 2),
            "Depenses_Moyennes": round(float(ligne["Total_Spending"]), 2),
            "Produit_Prefere": produit,
            "Priorite": {"Clients VIP": "Fidélisation", "Clients réguliers": "Panier moyen", "Clients occasionnels": "Nouvel achat"}[segment],
            "Profil_Segment": f"Revenu {ligne['Income']:.2f}, dépenses {ligne['Total_Spending']:.2f}, achats {ligne['Total_Purchases']:.1f}, récence {ligne['Recency']:.1f} jours, visites web {ligne['NumWebVisitsMonth']:.1f}",
            "Objectif_Marketing": objectif,
            "Action_Marketing": action.format(produit=produit),
            "Canal": canal, "KPI": kpi, "Frequence_Suivi": frequence,
            "Action_A_B": test,
            "Groupe_Temoin": "Communication habituelle, sans l'offre testée",
            "KPI_A_B": critere,
            "Fenetre_Jours": jours,
            "Mesure_Effet": "Taux du groupe test moins taux témoin, en points de pourcentage",
            "Statut": "Strategie proposee - non testee"
        })
    return pd.DataFrame(lignes).sort_values("Cluster").reset_index(drop=True)

def main():
    source = OUTPUTS / "marketing_segment_profiles.csv"
    if not source.exists():
        raise FileNotFoundError(f"{source} absent : executer 06_marketing_recommendations.py")
    profils = pd.read_csv(source)
    plan = generer_plan(profils)
    sortie = OUTPUTS / "marketing_strategy_plan.csv"
    plan.to_csv(sortie, index=False, encoding="utf-8-sig")
    print(f"Plan marketing genere : {sortie} ({len(plan)} segments)")
    print(plan[["Cluster", "Segment", "Objectif_Marketing", "KPI"]].to_string(index=False))

if __name__ == "__main__":
    main()
