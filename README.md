# Customer Intelligence AI — Segmentation des clients et recommandations marketing

Étude non supervisée sur [Customer Personality Analysis](https://www.kaggle.com/imakash3011/customer-personality-analysis), publiée par Akash Patel sous CC0.

**Parcours de lecture** · [Bilan chiffré](RESULTS_SUMMARY.md) · [Révision](REVISION_GUIDE.md) · [Architecture](TECHNICAL_DOCUMENTATION.md) · [Plan de rapport](REPORT_OUTLINE.md) · [Poster](POSTER_CONTENT.md) · [Déploiement](DEPLOYMENT_GUIDE.md) · [Inventaire](CHANGELOG.md)

Le projet identifie des profils de clients avec K-Means et propose des **actions marketing fondees sur des regles explicables**. Les recommandations ne sont pas des predictions de conversion et n'ont pas ete testees sur des campagnes reelles.

## Résultats recalculés : modèle final K = 3

2 238 clients, sept variables standardisées par StandardScaler. Le dataset original reste inchangé.

| Cluster | Catégorie | Clients | Part | Dépenses moyennes | Achats moyens |
|---|---|---:|---:|---:|---:|
| 2 | VIP | 892 | 39,86 % | 1 217,83 | 19,54 |
| 0 | Réguliers | 669 | 29,89 % | 275,74 | 9,47 |
| 1 | Occasionnels | 677 | 30,25 % | 124,58 | 6,35 |

- Silhouette K = 3 : **0,2226660568** (tous les clients).
- Davies-Bouldin : **1,6368756590** (tous les clients).
- Calinski-Harabasz : **808,5385284227** (tous les clients).
- K = 2 garde le meilleur score Silhouette : **0,3202664633**. K = 3 est retenu pour détailler les actions marketing, et non pour maximiser la séparation statistique.
- Le modèle utilise `init="k-means++"`, `random_state=42`, `n_init=10` et les variables, dans l'ordre : `Income`, `Total_Spending`, `Total_Purchases`, `Recency`, `NumWebVisitsMonth`, `Age`, `Children`.

Les noms sont attribués dynamiquement : chaque cluster reçoit un score égal à la moyenne de ses dépenses et achats moyens rapportés aux moyennes globales. Le meilleur score reçoit VIP, le second Réguliers, le dernier Occasionnels. Les revenus, récences et visites web sont également exportés pour interprétation dans `outputs/cluster_labels.csv`. Si les dépenses et achats ne décroissent pas ensemble, ou si un écart adjacent est inférieur à 10 % sur l'un des deux indicateurs, un avertissement est enregistré et affiché. Ce seuil est une règle descriptive, pas un test de significativité. Les profils actuels suivent ces trois niveaux relatifs ; des chevauchements individuels subsistent. La récence moyenne est similaire entre les groupes : elle ne justifie pas de les nommer actifs ou inactifs.

Les produits préférés sont mesurés par les **dépenses moyennes par catégorie**, car les colonnes `Mnt*` ne donnent pas le nombre d'articles. Le vin arrive en tête des trois groupes. Les offres diffèrent selon le niveau commercial ; la réactivation dépend de la récence observée.

## Structure

- `data/marketing_campaign.csv` : dataset source (tabulations).
- `01_data_cleaning.py` : nettoyage.
- `02_data_analysis.py` : exploration et visualisations.
- `03_feature_engineering.py` : selection et standardisation.
- `04_kmeans_clustering.py` : comparaison de K=2 à 10, modèle final K=3 et correspondance dynamique.
- `05_cluster_evaluation.py` : profils de clusters.
- `06_marketing_recommendations.py` : etiquettes et recommandations initiales.
- `07_model_validation.py` : metriques et verifications.
- `08_model_comparison.py` : comparaison de K-Means, Ward, DBSCAN et GMM.
- `09_marketing_strategy.py` : plan d'action, canaux et KPI proposes.
- `11_cross_validation.py` : comparaison de K=2 et K=3 à cinq plis sur les 80 % de développement.
- `10_holdout_validation.py` : évaluation du modèle K=3 sur les 20 % réservés.
- `12_tuning.py` lance 291 essais sur le développement. La meilleure silhouette hiérarchique isole un seul individu. Vérifier Taille_min avant interprétation.
- `13_robustness.py` compare les graines, les sous-échantillons, le train/test et le bornage des revenus.
- `14_explain.py` exporte les centres et les exemples de prédiction.
- `15_report_assets.py` crée et vérifie les 22 PNG à 300 DPI de report_assets.
- `ui_common.py`, `ui_science.py` et `ui_prediction.py` séparent les composants et les vues.
- `app.py` : dashboard Streamlit, treize pages dont Prédiction client, filtres et exports CSV.
- `run_checks.py` : tests de cohérence des fichiers, artefacts, métriques et prédictions ; `--dashboard` teste les pages et le formulaire.
- `run_pipeline.py` : régénération complète sans fenêtres, puis tests.
- `segmentation_utils.py` : variables, correspondance commerciale et prédiction communes.
- `test_cleaning.py` : tests de nettoyage historiques.
- `outputs/` : resultats CSV, modeles serialises et figures (deja fournis).

## Demarrage rapide sur Windows

1. Installer Python 3.13 et ouvrir le dossier dans VS Code.
2. Double-cliquer sur `launch_dashboard.bat`. Le script cree `.venv`, installe les dependances et lance Streamlit.
3. Ouvrir `http://localhost:8501` si le navigateur ne s'ouvre pas automatiquement.

Ou, depuis PowerShell dans le dossier du projet :

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -X utf8 check_dashboard.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Si vous utilisez deja un environnement virtuel dans le dossier parent, adaptez le chemin de `python.exe`.

## Régénérer les résultats

Depuis le dossier `Customer_Segmentation_ML`, exécuter :

```powershell
.\.venv\Scripts\python.exe run_pipeline.py
```

La chaîne exécute 01–03, 12, 11, 10, 13, 04–09, 14, les contrôles de nettoyage et du dashboard, puis 15. Elle définit `SEGMENTATION_HEADLESS=1` pour éviter les fenêtres Matplotlib. Les scripts 02, 04, 05 et 06 gardent leurs galeries interactives lorsqu'ils sont lancés individuellement sans cette variable. Les artefacts livrés sont déjà régénérés : aucun entraînement n'est nécessaire pour ouvrir le dashboard.

La page **Prédiction client** demande sept valeurs non négatives, des comptes entiers et un âge entre 1 et 126 ans. Elle construit les variables dans l'ordre d'entraînement, charge `scaler.pkl`, applique `transform()` sans `fit()`, puis `kmeans_model.pkl.predict()`. Le nom commercial et les offres proviennent de la correspondance et des profils sauvegardés. Les montants et achats doivent couvrir la même période que les données d'entraînement. Les produits proposés sont ceux du segment, et non des préférences individuelles prédites.

`outputs/best_clustering_model.csv` décrit le meilleur score Silhouette ; `outputs/selected_clustering_model.csv` décrit le modèle marketing K=3 réellement utilisé. Les 28 essais de `outputs/model_comparison.csv` utilisent les sept mêmes variables standardisées. Les trois indices portent sur tous les clients classés. Les anciennes silhouettes calculées sur 1 000 observations ne sont donc plus directement comparables. La colonne `Temps_s` chronomètre un appel à `fit_predict`, initialisations comprises, hors scores et figures. Ces durées dépendent de la machine et de sa charge.

### Comparaison pour le rapport

| Méthode | Groupes | Couverture | Silhouette ↑ | Davies-Bouldin ↓ | Calinski-Harabasz ↑ |
|---|---:|---:|---:|---:|---:|
| K-Means | 2 | 100 % | 0,3203 | 1,2800 | 1 187,74 |
| K-Means | 3 | 100 % | 0,2227 | 1,6369 | 808,54 |
| Ward | 3 | 100 % | 0,2069 | 1,7477 | 717,73 |
| GMM | 3 | 100 % | 0,2120 | 1,7566 | 714,25 |
| DBSCAN | 5 détectés | 86,19 % | 0,0955 | 1,6706 | 307,24 |

La silhouette mesure la séparation relative de chaque client, Davies-Bouldin compare la dispersion des groupes à la distance entre leurs centres et Calinski-Harabasz rapporte la dispersion entre groupes à la dispersion interne. Ces indices géométriques peuvent avantager les groupes compacts. La meilleure silhouette à couverture intégrale détermine le classement statistique. K-Means à deux groupes arrive aussi en tête sur les deux autres indices. À trois groupes imposés, K-Means domine également les deux autres méthodes testées sur ces indices.

- **K-Means** minimise la somme des distances quadratiques aux centroïdes. Sa simplicité et la règle du centroïde le plus proche permettent d’expliquer chaque nouvelle affectation sans réentraînement. Il reste sensible aux valeurs extrêmes et privilégie les groupes compacts. Le troisième groupe sert à différencier les campagnes, au prix d’une séparation moindre.
- **Classification ascendante de Ward** fusionne les groupes qui augmentent le moins l’inertie interne. La hiérarchie facilite l’examen de plusieurs découpages. Les fusions sont irréversibles et le modèle utilisé ne propose pas de prédiction directe pour un nouveau client.
- **DBSCAN** relie les zones denses et peut isoler des formes irrégulières. Le rayon de 1,15 en unités standardisées et le minimum de 14 points sont des choix exploratoires fixes. Le résultat dépend de ces seuils. Les 309 points de bruit (13,81 %, étiquette −1) restent visibles en gris sur la figure et sont exclus des indices. Les 1 929 clients classés constituent une population différente, ce qui exclut cet essai du classement à couverture intégrale.
- **GMM** estime un mélange de gaussiennes à covariances complètes avec cinq initialisations. Les probabilités permettent de représenter les chevauchements. Les indices utilisent la composante la plus probable. La qualité de l’ajustement dépend des hypothèses de distribution, notamment pour les variables discrètes. Dans `outputs/gmm_criteria.csv`, les écarts à chaque minimum permettent de comparer les GMM de 2 à 10 composantes. AIC et BIC pénalisent la complexité et atteignent ici leur minimum à 10, limite supérieure explorée. Cela ne prouve pas un optimum global ni l’utilité de dix campagnes.

![Projection commune des quatre partitions](outputs/figures/31_comparison_pca.png)

La PCA sert uniquement à la visualisation. Les trois méthodes à nombre de groupes imposé sont présentées à K = 3 pour comparer la même granularité. Les numéros des groupes sont propres à chaque méthode. Les coordonnées et les quatre affectations figurent dans `outputs/comparison_cluster_labels.csv`, dans l’ordre de `customers_scaled.csv`.

## Stabilité et limites du choix métier

L’ARI moyen sur dix paires de sous-échantillons passe de 0,9771 à deux groupes à 0,6436 à trois. La correspondance commerciale est une interprétation des niveaux moyens. Le nombre d’achats ne mesure pas la régularité temporelle. Le tableau des trois campagnes justifie un pilote à suivre, avec vérification de la dérive des profils.

## Protocole d'évaluation

1. Réserver 448 clients (20 %) et utiliser les 1 790 autres pour le développement.
2. Comparer K=2 et K=3 sur les mêmes cinq plis de développement. À chaque tour, 1 432 clients servent à l'entraînement et 358 à la validation. L'imputation du revenu par la médiane, la standardisation et les centres K-means sont ajustés sur le pli d'entraînement. Les noms des segments sont aussi dérivés de ce pli.
3. Entraîner le modèle d'évaluation avec K=3, fixé par l'objectif marketing, sur les 1 790 clients de développement. Mesurer sa silhouette et décrire ses segments sur les 448 clients réservés.

Les 448 clients sont exclus de la validation croisée dans ce protocole. Ils avaient déjà été analysés dans la version précédente du projet. Une confirmation sur des clients réellement inédits nécessiterait un nouveau lot. Le modèle opérationnel du tableau de bord est ajusté séparément sur les 2 238 clients. Les mesures du test décrivent le modèle entraîné sur les 1 790 clients.

```powershell
.\.venv\Scripts\python.exe 11_cross_validation.py
.\.venv\Scripts\python.exe 10_holdout_validation.py
```

### Résultats et choix du modèle

| K | Silhouette moyenne sur cinq plis | Écart-type |
|---:|---:|---:|
| 2 | 0,3173 | 0,0145 |
| 3 | 0,2150 | 0,0174 |

K=2 obtient la meilleure silhouette sur les cinq plis. K=3 est retenu pour proposer des actions distinctes aux clients VIP, réguliers et occasionnels. Sur le test réservé, les trois segments sont représentés et la silhouette de K=3 vaut **0,2296**.

Sur les cinq plis, les dépenses et le nombre moyen d'achats suivent le même ordre (VIP, réguliers, occasionnels). Le pli 5 montre que la composition varie. Les VIP représentent **23,2 %** des clients du pli, contre **37,2 à 44,1 %** sur les autres plis. Les réguliers y effectuent **17,0 achats** en moyenne, contre **9,2 à 10,1** sur les autres plis.

Les CSV `cross_validation_scores.csv`, `cross_validation_summary.csv` et `cross_validation_segment_profiles.csv` détaillent la comparaison et la stabilité. Les fichiers `holdout_validation_metrics.csv` et `holdout_test_cluster_profiles.csv` décrivent le test final. Les deux fichiers `customers_*_split.csv` permettent de vérifier la séparation par identifiant.

## Mesure des actions marketing

Dans chaque segment, répartir aléatoirement les clients éligibles entre un groupe recevant l'offre et un groupe témoin recevant la communication habituelle. Mesurer la part des clients ayant effectué au moins un achat dans la fenêtre indiquée, sur l'ensemble des clients assignés à chaque groupe. Calculer l'écart de taux en points de pourcentage et l'accompagner d'un intervalle de confiance. Fixer la taille des groupes et la fenêtre avant le lancement.

| Segment | Offre testée | Fenêtre |
|---|---|---:|
| VIP | Avantage exclusif sur le produit préféré | 60 jours |
| Réguliers | Points de fidélité sur le prochain achat | 90 jours |
| Occasionnels | Coupon de réactivation, selon la récence | 30 jours |

Les actions et critères figurent dans `outputs/marketing_strategy_plan.csv`. Les campagnes sont proposées et leur effet reste à mesurer.

## Vérification

Sur une copie du dépôt avec les résultats fournis, tester les 13 pages sans réentraîner les modèles.

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -X utf8 check_dashboard.py
```

Les [figures du rapport](report_assets/), les [graphiques scientifiques](outputs/figures/) et les [résultats du pipeline](outputs/) sont inclus. Après installation des dépendances, les commandes suivantes vérifient les fichiers fournis. Exécuter `run_pipeline.py` uniquement pour recalculer les résultats.

```powershell
.\.venv\Scripts\python.exe run_checks.py --dashboard
.\.venv\Scripts\python.exe test_cleaning.py
```

## Limites et bonnes pratiques

- Jeu de donnees pedagogique : ne pas extrapoler sans validation sur des clients actuels.
- Les clusters sont des regroupements statistiques, pas des etiquettes vraies.
- Le plan marketing fournit des hypotheses de campagnes et des KPI a mesurer, pas des performances observees.
- Ne pas publier de donnees clients identifiantes ni utiliser les recommandations pour des decisions sensibles.
- Les dépendances directes sont fixées dans requirements.txt pour Python 3.13. Charger uniquement les fichiers Joblib de confiance.

## Vérifications exécutées

- Scripts 01 à 15 exécutés avec 34 figures numérotées dans outputs/figures et 22 PNG dans report_assets.
- Nettoyage : six vérifications réussies.
- Cohérence : effectifs, identifiants, trois catégories non vides, recommandations, plan, ordre des variables, transformations du scaler, prédictions du modèle et égalité des métriques entre scripts.
- Attribution commerciale inchangée si les identifiants de clusters sont permutés.
- AppTest : treize pages, filtre vide, PCA à trois couleurs et soumissions du formulaire produisant chacune des trois catégories.
- Serveur Streamlit réel sur localhost : chargement et soumission du formulaire réussis via son API de test ; serveur temporaire arrêté ensuite. La vue générale a été vérifiée dans Chrome sur ordinateur et en émulation mobile.
- Versions utilisées : Streamlit 1.67.0, scikit-learn 1.9.1. Aucun contrôle statique mypy/ty n'a été exécuté (outils absents).

Une alerte `missing ScriptRunContext` apparaît dans AppTest hors serveur ; les tests passent. La faible silhouette limite l'interprétation individuelle des segments. Les actions et KPI restent des propositions à valider en campagne réelle.
