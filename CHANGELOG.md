# Inventaire de livraison

Différence binaire par rapport à la sauvegarde initiale avant_comparaison.zip, toutes phases comprises. Les chemins sont relatifs au dossier du projet. Les fichiers régénérés à contenu identique et les journaux temporaires ne sont pas comptés. Les temps d’exécution et les métadonnées des figures peuvent changer entre deux essais.

| Avant | Après |
|---|---|
| K-Means et Ward, 18 configurations | 4 méthodes, 28 références et 291 essais de développement |
| Silhouette sur 1 000 clients | Tous les clients classés, bruit indiqué |
| Test K-Means et cinq plis | Ajout du GMM, ARI, sensibilité IQR et comparaison des centroïdes |
| 9 pages Streamlit | 13 pages et explication individuelle face à chaque concurrent |
| 31 figures numérotées | 34 figures numérotées et 22 figures d’édition à 300 DPI |

Les 2 238 affectations de K-Means restent inchangées. Les offres ont été révisées. Les sauvegardes avant_comparaison.zip et avant_optimisation.zip se trouvent dans le dossier parent et excluent l’environnement virtuel.

## Fichiers modifiés

- `.gitignore`
- `.streamlit/config.toml`
- `03_feature_engineering.py`
- `04_kmeans_clustering.py`
- `06_marketing_recommendations.py`
- `07_model_validation.py`
- `08_model_comparison.py`
- `09_marketing_strategy.py`
- `10_holdout_validation.py`
- `11_cross_validation.py`
- `README.md`
- `app.py`
- `evaluation_utils.py`
- `launch_dashboard.bat`
- `outputs/best_clustering_model.csv`
- `outputs/comparison_cluster_labels.csv`
- `outputs/customers_recommendations.csv`
- `outputs/figures/16_silhouette_scores.png`
- `outputs/figures/28_comparison_silhouette.png`
- `outputs/figures/29_comparison_davies_bouldin.png`
- `outputs/figures/30_comparison_calinski_harabasz.png`
- `outputs/figures/31_comparison_pca.png`
- `outputs/kmeans_evaluation.csv`
- `outputs/marketing_recommendations.csv`
- `outputs/marketing_segment_profiles.csv`
- `outputs/marketing_strategy_plan.csv`
- `outputs/model_comparison.csv`
- `outputs/model_validation_metrics.csv`
- `outputs/selected_clustering_model.csv`
- `outputs/validation_recommendations.csv`
- `requirements.txt`
- `run_checks.py`
- `run_pipeline.py`
- `segmentation_utils.py`

## Fichiers ajoutés

- `12_tuning.py`
- `13_robustness.py`
- `14_explain.py`
- `15_report_assets.py`
- `CHANGELOG.md`
- `DEPLOYMENT_GUIDE.md`
- `POSTER_CONTENT.md`
- `REPORT_OUTLINE.md`
- `RESULTS_SUMMARY.md`
- `REVISION_GUIDE.md`
- `TECHNICAL_DOCUMENTATION.md`
- `outputs/best_hyperparameters.json`
- `outputs/centroid_spread.csv`
- `outputs/centroids.csv`
- `outputs/figures/32_k_distance.png`
- `outputs/figures/33_tuning.png`
- `outputs/figures/34_validation.png`
- `outputs/gmm_criteria.csv`
- `outputs/hyperparameter_results.csv`
- `outputs/k_profiles.csv`
- `outputs/model_stability_results.csv`
- `outputs/outlier_centroids.csv`
- `outputs/outlier_sensitivity_results.csv`
- `outputs/prediction_examples.csv`
- `outputs/stability_summary.csv`
- `outputs/train_test_results.csv`
- `report_assets/01_pipeline.png`
- `report_assets/02_architecture.png`
- `report_assets/03_dataset.png`
- `report_assets/04_distributions.png`
- `report_assets/05_correlations.png`
- `report_assets/06_atypiques.png`
- `report_assets/07_Inertie.png`
- `report_assets/08_Silhouette.png`
- `report_assets/09_modeles.png`
- `report_assets/10_k_distance.png`
- `report_assets/11_optimisation.png`
- `report_assets/12_validation.png`
- `report_assets/13_k2_k3.png`
- `report_assets/14_pca.png`
- `report_assets/15_repartition.png`
- `report_assets/16_radar.png`
- `report_assets/17_centroides.png`
- `report_assets/18_stabilite.png`
- `report_assets/19_train_test.png`
- `report_assets/20_explication.png`
- `report_assets/21_profils.png`
- `report_assets/22_marketing.png`
- `ui_common.py`
- `ui_prediction.py`
- `ui_science.py`
