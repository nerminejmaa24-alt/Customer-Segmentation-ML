# Documentation technique

## Contrat des données et architecture

`segmentation_utils.py` réunit les chemins, FEATURES, les paramètres KM_PARAMS, la graine, le nombre de groupes métier, les noms, les couleurs et les fonctions de prédiction. Le contrat actuel comporte trois campagnes. Une modification de K exige de redéfinir les règles métier et les tests. La variable MARKETING_K seule ne crée pas de nouvelles campagnes.

`run_pipeline.py` fixe le répertoire de travail, le backend Matplotlib sans fenêtre, un fil OpenMP et OpenBLAS et interrompt l’exécution sur erreur. Les scripts écrivent dans outputs. Une exécution interrompue peut laisser des artefacts de générations différentes. Exécuter le pipeline jusqu’au bout avant de relancer le serveur.

| Ordre | Scripts | Entrées et sorties principales |
|---|---|---|
| 1 | 01, 02, 03 | CSV tabulé, nettoyage, EDA, customers_features, customers_scaled, scaler.pkl |
| 2 | 12 | Matrice de développement, grilles et best_hyperparameters.json |
| 3 | 11, 10, 13 | Cinq plis, test réservé, ARI et sensibilité |
| 4 | 04, 05 | Ajustement final, kmeans_model.pkl, cluster_labels et profils |
| 5 | 06, 07, 08, 09 | Offres, contrôle interne, comparaison descriptive et plan |
| 6 | 14 | Centroïdes, amplitudes et exemples réels |
| 7 | test_cleaning, run_checks --dashboard, 15 | Contrôles, AppTest et figures du rapport |

## Préparation et validation

Income est imputé par la médiane. Les sommes des six familles de dépenses et des trois canaux d’achat forment Total_Spending et Total_Purchases. Les achats avec remise ne constituent pas un quatrième canal. Children additionne Kidhome et Teenhome. Age utilise 2026 comme année de référence, une approximation distincte de l’âge lors des campagnes historiques.

Le scaler ajusté en 03 sur toute la population est réservé à la description et au déploiement. `evaluation_utils.py` rétablit Income depuis la source par ID avant la séparation aléatoire 80/20. Aucune ligne de customers_scaled ne sert à sélectionner les réglages. La médiane et le scaler sont réappris dans chaque pli et sous-échantillon. L’affectation sur les 448 clients utilise uniquement predict. Les profils descriptifs et la sensibilité sur la population complète sont calculés séparément.

## Modélisation

K-Means alterne affectation au centre le plus proche et recalcul des moyennes. L’ajustement final utilise k-means++, dix initialisations et 300 itérations maximum, graine 42. Les identifiants sont arbitraires. Le score commercial est la moyenne des rapports dépenses du groupe / dépenses globales et achats du groupe / achats globaux. Après tri décroissant, la cohérence requiert une baisse d’au moins 10 % de chaque indicateur entre rangs adjacents. Ce seuil est descriptif.

La hiérarchie fusionne les observations selon la liaison choisie. Ward accepte ici uniquement la distance euclidienne. DBSCAN développe des régions denses, marque le bruit −1 et ne reçoit aucun K. GMM ajuste des composantes gaussiennes par EM et attribue la composante de probabilité postérieure maximale. Les deux méthodes sans predict natif sont étudiées sur le développement, sans pseudo-prédiction du test.

Le script 12 réutilise une matrice de distances euclidiennes pour les silhouettes des 291 essais. Les indices restent euclidiens même lorsque la liaison utilise une autre distance. Cette convention compare la même géométrie mais peut désavantager certaines partitions. Le coût mémoire quadratique est adapté à ce volume. Temps_s mesure fit_predict, Total_s inclut l’évaluation de l’essai hors préparation commune. Les ex æquo sont départagés par ordre de grille. Les critères, les limites de couverture et les résultats figurent dans RESULTS_SUMMARY.md. Le script 08 est un banc de référence distinct sur toutes les données. Il ne modifie jamais les paramètres du modèle déployé.

## Stabilité et sensibilité

Dix graines 0 à 9 sont confrontées à 42 sur le développement. Dix paires de tirages sans remise de 80 % du développement utilisent les graines i et i+100. Les transformations sont ajustées séparément et K-Means conserve la graine 42. L’ARI est calculé après jointure interne par ID. L’écart-type est empirique avec diviseur n−1. Les tirages se recouvrent, ces dispersions ne sont pas des intervalles de confiance.

L’expérience IQR borne les revenus hors limites puis réajuste l’échelle et K-Means. Les centres sont exprimés en unités d’origine et alignés par rang décroissant des dépenses. La population initiale reste dans le système opérationnel. Les centroïdes de l’estimateur peuvent différer légèrement des moyennes recalculées après l’ultime affectation.

## Inférence et application

`app.py` pilote la navigation, les profils et les filtres. `ui_common.py` centralise les lectures CSV, le cache des modèles, les contrôles de schéma et les composants. La date de modification invalide le cache. `ui_science.py` gère l’EDA, les diagnostics et l’explicabilité. `ui_prediction.py` utilise le formulaire et les exemples d’observations les plus proches des centroïdes dans leur groupe.

Les sept valeurs sont réordonnées via FEATURES. Les entrées non finies, négatives, les compteurs fractionnaires, l’âge hors 1–126 et les valeurs supérieures à 10¹² sont rejetés. Cette dernière borne est une protection numérique. Au-delà de cinq écarts-types, une alerte signale l’extrapolation. L’application transforme, prédit et lit cluster_labels.csv. Pour chaque concurrent, les contributions sont les écarts de distances carrées par variable. Les exemples sont soumis au même predict. Aucune étape fit dans le formulaire.

Les règles de 06 utilisent notamment la catégorie la plus dépensée. Le script 09 décrit objectif, offre, canal, indicateurs et protocole témoin. Les canaux proposés restent des hypothèses. Les contrôles comparent les fichiers, permutent les numéros de groupe et reproduisent les prédictions. L’export CSV reflète les filtres de la vue active.
