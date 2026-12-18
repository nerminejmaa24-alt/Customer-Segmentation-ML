# Customer Segmentation and Personalized Marketing Recommendations Using Machine Learning

**Deux groupes sont plus stables. Trois profils permettent de tester des offres distinctes.**

Mise en page proposée en trois colonnes. Retenir en priorité les figures 01, 13, 14, 18, 21 et 22. Les autres références servent de variantes selon la surface disponible.

## Colonne 1 · Problème et méthode

### Abstract

Nous comparons quatre méthodes non supervisées sur 2 238 clients. K-Means à deux groupes offre une meilleure séparation dans le banc de référence. Trois groupes distinguent des niveaux d’achats et de dépenses exploitables pour des campagnes pilotes. L’analyse de stabilité impose une réserve sur la reproductibilité de ces trois profils.

### Problem Statement et Proposed Solution

Comment personnaliser une offre en l’absence de catégories connues ? Nous apprenons une partition à partir des comportements et du profil du foyer. Une règle de campagne relie ensuite chaque groupe à une action testable.

### Dataset et Preprocessing

2 240 observations initiales, 24 revenus imputés et deux années de naissance hors plage. Les huit revenus extrêmes sont conservés. Sept variables standardisées décrivent le revenu, les dépenses, les achats, la récence, les visites web, l’âge estimé et les enfants.

*Visuel proposé — [03 · Données](report_assets/03_dataset.png).*

### ML Pipeline et Hyperparameter Tuning

1 790 clients de développement et 448 de test. Les transformations sont apprises sur l’entraînement. La grille compte 291 essais, dont 280 valides. L’analyse de stabilité compare des partitions sur leurs clients communs.

*Visuels — [01 · Pipeline](report_assets/01_pipeline.png) et [11 · Optimisation](report_assets/11_optimisation.png).*

## Colonne 2 · Résultats

### Model Comparison

Sur la population complète à trois groupes imposés, la silhouette vaut 0,2227 pour K-Means, 0,2120 pour GMM et 0,2069 pour Ward. DBSCAN détecte cinq groupes avec 86,19 % de couverture et une silhouette de 0,0955 hors bruit. Sur le développement, le meilleur score hiérarchique de 0,8550 correspond à un groupe d’un seul client.

*Visuel — [09 · Méthodes](report_assets/09_modeles.png).*

### Final Model et validation

| K-Means | Silhouette globale | Silhouette test | ARI moyen sur sous-échantillons |
|---|---:|---:|---:|
| K=2 | 0,3203 | 0,3259 | 0,9771 |
| K=3 | 0,2227 | 0,2296 | 0,6436 |

Le choix opérationnel K=3 rend possible une offre intermédiaire. Il impose de surveiller les changements d’affectation lorsque la population évolue.

*Visuels — [13 · K=2 ou K=3](report_assets/13_k2_k3.png) et [18 · Stabilité](report_assets/18_stabilite.png).*

### Cluster Analysis

| Profil | Clients | Dépenses moyennes | Achats moyens |
|---|---:|---:|---:|
| VIP | 892 | 1 217,83 | 19,54 |
| Réguliers | 669 | 275,74 | 9,47 |
| Occasionnels | 677 | 124,58 | 6,35 |

Les appellations expriment des niveaux commerciaux. Le nombre d’achats ne renseigne pas sur leur espacement dans le temps.

*Visuels — [14 · PCA](report_assets/14_pca.png) et [21 · Profils](report_assets/21_profils.png).*

## Colonne 3 · Interprétation et décision

### Explainable AI

Le nouveau client rejoint le centroïde le plus proche sur sept variables. Pour chaque variable, la différence de distance carrée entre un concurrent et le centre choisi mesure sa contribution à cet écart. Les achats et les dépenses présentent les plus grands écarts entre centres. Les explications individuelles dépendent du client.

*Visuels — [17 · Centroïdes](report_assets/17_centroides.png) et [20 · Contributions](report_assets/20_explication.png).*

### Marketing Recommendations

- VIP · tester des avantages exclusifs et suivre le réachat à 60 jours.
- Réguliers · tester fidélité et vente croisée, suivre le panier et le réachat à 90 jours.
- Occasionnels · tester un coupon ciblé et suivre les achats à 30 jours.

Les offres sont proposées par des règles. Leur effet reste à mesurer contre un groupe témoin.

*Visuel — [22 · Campagnes](report_assets/22_marketing.png).*

### Web Application et Deployment

Streamlit et Plotly permettent de filtrer les profils, d’examiner les distances et d’exporter les résultats. Le serveur utilise le scaler et le modèle sauvegardés. Insérer une capture réelle de Prédiction client après lancement. Réserver le QR code à une URL publique vérifiée après autorisation.

### Conclusion

Les profils différencient des niveaux de valeur observée. Avant extension à une nouvelle clientèle, vérifier leur stabilité temporelle et mesurer l’effet des offres.

### References

- [Akash Patel, Customer Personality Analysis, Kaggle](https://www.kaggle.com/imakash3011/customer-personality-analysis).
- [Scikit-learn, Clustering](https://scikit-learn.org/stable/modules/clustering.html).
- [Scikit-learn, Gaussian mixture models](https://scikit-learn.org/stable/modules/mixture.html).
- [Scikit-learn, règles de prévention des fuites de données](https://scikit-learn.org/stable/common_pitfalls.html).
- [Streamlit, déploiement Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).
