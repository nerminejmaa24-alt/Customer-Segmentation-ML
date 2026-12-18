# Plan de rapport scientifique

**Customer Segmentation and Personalized Marketing Recommendations Using Machine Learning**

Question directrice — Quel compromis entre séparation statistique, stabilité et utilité marketing permet de proposer des offres adaptées sans cible étiquetée ?

Les numéros renvoient aux fichiers PNG du dossier [report_assets](report_assets). Les données exactes des tableaux sont dans outputs.

| Section | Argument à développer | Preuve à intégrer |
|---|---|---|
| 1. Abstract | Résumer l’objectif, les 2 238 clients, les quatre méthodes et le compromis K=2/K=3 en 150 à 200 mots. | Silhouettes et ARI du bilan |
| 2. Introduction | Relier l’hétérogénéité des dépenses au besoin de personnalisation. | Figure 04 |
| 3. Problem Statement | Distinguer création de groupes, prédiction de segment et mesure d’effet d’une campagne. | Objectifs et critères définis à l’avance |
| 4. Proposed Solution | Séparer apprentissage, explication et règles marketing. | Figures 01 et 02 |
| 5. Dataset and Preprocessing | Présenter la source, les ID, la médiane, les deux exclusions, le calcul des sept variables et la séparation des jeux. | Figure 03 et dictionnaire des variables |
| 6. Exploratory Data Analysis | Examiner les distributions, la corrélation achats–dépenses et les huit revenus extrêmes. | Figures 04 à 06 |
| 7. Modeling and Optimization | Décrire distances, inertie, initialisations, EM, liaison et densité. Justifier les grilles et les cas invalides. | Figures 07, 08, 10, 11 et hyperparameter_results.csv |
| 8. Model Comparison | Distinguer les essais de développement du banc descriptif. Discuter le singleton et la couverture DBSCAN. | Figure 09, model_comparison.csv, gmm_criteria.csv |
| 9. Evaluation and Validation | Détailler cinq plis, test réservé, ARI sur intersections et bornage IQR. | Figures 12, 13, 18, 19 et outlier_centroids.csv |
| 10. Explainable AI | Décomposer une distance carrée réelle face au deuxième centre. Expliquer la portée limitée de la PCA. | Figures 16, 17, 20 et prediction_examples.csv |
| 11. Customer Segmentation Results | Comparer effectifs, moyennes et interprétabilité des deux partitions. | Figures 14, 15, 21 et k_profiles.csv |
| 12. Marketing Recommendations | Formuler trois hypothèses, définir témoins, canaux, fenêtres et KPI. | Figure 22 et marketing_strategy_plan.csv |
| 13. Web Application | Présenter les filtres, le cache, les exports et la prédiction sans réentraînement. | Captures réelles de Vue générale et Prédiction client |
| 14. Deployment | Décrire le point d’entrée, les versions, la licence et la recette. | Figure 02 et DEPLOYMENT_GUIDE.md |
| 15. Limitations | Discuter stabilité, corrélations, ancienneté, âge estimé, absence de vérité terrain et de test de campagne. | Figure 18 et valeurs minimales d’ARI |
| 16. Future Work | Proposer une cohorte temporelle, un suivi de dérive et une expérimentation contrôlée. | Protocole A/B |
| 17. Conclusion | Répondre à la question en distinguant le résultat scientifique du choix métier. | Deux chiffres clés et une limite |
| 18. References | Donner auteurs, titres, versions et dates de consultation. | Sources ci-dessous |

## Annexes conseillées

Inclure les paramètres complets, les 11 motifs de rejet, les scores par pli, le plan de test et les commandes PowerShell. Réserver les sorties individuelles à l’environnement pédagogique autorisé.

## Sources

- [Akash Patel, Customer Personality Analysis, Kaggle](https://www.kaggle.com/imakash3011/customer-personality-analysis).
- [Scikit-learn, Clustering](https://scikit-learn.org/stable/modules/clustering.html).
- [Scikit-learn, Gaussian mixture models](https://scikit-learn.org/stable/modules/mixture.html).
- [Scikit-learn, règles de prévention des fuites de données](https://scikit-learn.org/stable/common_pitfalls.html).
- [Streamlit, déploiement Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).
