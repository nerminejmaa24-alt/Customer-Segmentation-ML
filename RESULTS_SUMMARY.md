# Résultats de la segmentation client

## Décision

Sur 2 238 clients, **K-Means à deux groupes sépare mieux les observations et résiste mieux au rééchantillonnage**. Le modèle de démonstration reste K-Means à trois groupes. Les deux indicateurs commerciaux diminuent à chaque rang, y compris sur les 448 clients réservés. Cela permet de proposer trois expériences marketing. Les bénéfices commerciaux restent à établir.

## Données

[Customer Personality Analysis, Akash Patel, Kaggle](https://www.kaggle.com/imakash3011/customer-personality-analysis) contient 2 240 lignes et 29 colonnes. Le pipeline contrôle les doublons et les ID, convertit les dates, impute 24 revenus manquants par la médiane et retire deux années de naissance hors plage 1900–2026. Huit revenus atypiques selon la règle de Tukey sont conservés. Les 2 238 ID distincts incluent des clients aux mêmes caractéristiques.

Les sept variables dans l’ordre sont Income, Total_Spending, Total_Purchases, Recency, NumWebVisitsMonth, Age et Children. Revenus et dépenses restent exprimés en unités du fichier. Les six catégories de dépenses sont additionnées, comme les achats web, magasin et catalogue. StandardScaler réduit l’effet des différences d’unité.

## Recherche sur les 1 790 clients de développement

| Méthode | Grille | Essais valides / total | Meilleur réglage selon le critère annoncé |
|---|---|---:|---|
| K-Means | K de 2 à 10, k-means++ ou random, 10/20/30 départs, 300/500 itérations | 108/108 | K=2, random, 10, 300. Silhouette 0,3180 |
| Hiérarchique | K de 2 à 10, Ward euclidien, complete/average/single avec euclidean/manhattan/cosine | 90/90 | Complete euclidien, K=2. Silhouette 0,8550 |
| DBSCAN | 7, 14 ou 21 voisins, quantiles 25/50/75/85/90/95/99 % des distances de rang correspondant | 10/21 | eps=1,2753, min_samples=14. Silhouette 0,1259, couverture 89,33 % |
| GMM | 2 à 10 composantes, full/tied/diag/spherical, 1 ou 5 départs, 500 itérations | 72/72 | 10 composantes, full, 5 départs. BIC 3 180,20 |

Les 11 essais invalides de DBSCAN sont conservés avec leur motif. Le seuil exploratoire de 80 % de couverture s’applique seulement au choix interne de DBSCAN. Une partition valide peut rester inutilisable pour le marketing. Le meilleur résultat hiérarchique isole un client contre 1 789, ce qui explique la silhouette exceptionnellement élevée. Le score ne mesure pas l’intérêt d’une campagne. AIC et BIC atteignent tous deux leur minimum GMM à la limite supérieure de cette grille. Il ne faut pas en déduire un optimum global. Les temps et les tailles minimales figurent dans [la grille complète](outputs/hyperparameter_results.csv).

## Comparaison descriptive sur les 2 238 clients

Le protocole de référence de 08 conserve les trois méthodes paramétrées de K=2 à 10 et un DBSCAN fixe. Cette étude sur l’ensemble de la population est distincte de la sélection précédente. Le classement repose sur la silhouette à couverture intégrale.

| Partition | Silhouette ↑ | Davies-Bouldin ↓ | Calinski-Harabasz ↑ | Inertie K-Means |
|---|---:|---:|---:|---:|
| K-Means 2 | 0,3203 | 1,2800 | 1 187,74 | 10 231,26 |
| K-Means 3 | 0,2227 | 1,6369 | 808,54 | 9 089,52 |
| Ward 3 | 0,2069 | 1,7477 | 717,73 | — |
| GMM 3 | 0,2120 | 1,7566 | 714,25 | — |
| DBSCAN 5 | 0,0955 | 1,6706 | 307,24 | — |

DBSCAN avec eps=1,15 et min_samples=14 classe 1 929 personnes et laisse 309 points hors groupes. Ses indices excluent le bruit. Les comparaisons intégrales utilisent tous les clients au lieu de l’ancien échantillon de 1 000. Les anciennes silhouettes 0,3225 et 0,2190 diffèrent donc légèrement. Le meilleur essai de référence est K-Means à deux groupes. Les configurations, temps et critères GMM figurent dans [model_comparison.csv](outputs/model_comparison.csv).

## Stabilité et test

| K | ARI initialisation | ARI sous-échantillons | Silhouette sur cinq plis | Train | Test |
|---|---:|---:|---:|---:|---:|
| 2 | 0,9955 ± 0,0000 | 0,9771 ± 0,0147 | 0,3173 ± 0,0145 | 0,3179 | 0,3259 |
| 3 | 0,9897 ± 0,0093 | 0,6436 ± 0,2814 | 0,2150 ± 0,0174 | 0,2207 | 0,2296 |

L’ARI compare les partitions sur les mêmes individus, indépendamment des numéros de groupe. Les dix paires de sous-échantillons donnent des ARI de 0,3727 à 0,9700 à K=3. Le principal risque vient de la composition de l’échantillon. Sur le test, les groupes VIP, réguliers et occasionnels comptent 184, 123 et 141 clients et dépensent respectivement 1 247,46, 272,85 et 125,36 en moyenne. Le GMM ajusté à dix composantes passe de 0,0676 à 0,0923 de silhouette, avec sept composantes représentées sur le test. Le test a été exclu de cette recherche, mais ses clients figuraient déjà dans les explorations historiques. Une nouvelle cohorte est nécessaire pour une confirmation indépendante.

Le bornage IQR des huit revenus, sans retrait, porte les silhouettes à 0,3275 et 0,2254. Les ARI par rapport aux partitions originales valent 0,9787 et 0,9226. À K=3, le centre de revenu du profil supérieur passe de 72 490,47 à 72 200,41 et ses dépenses de 1 217,83 à 1 240,48. Le changement de composition modifie même les variables non bornées. Le gain de silhouette est faible et le Davies-Bouldin à trois groupes augmente légèrement. Le modèle livré conserve les revenus originaux.

## Profils et actions à tester

| K | Groupe | Effectif | Revenu moyen | Dépenses | Achats |
|---|---|---:|---:|---:|---:|
| 2 | Niveau supérieur | 960 | 71 852,01 | 1 183,87 | 19,32 |
| 2 | Niveau inférieur | 1 278 | 37 473,72 | 171,05 | 7,45 |
| 3 | VIP · 2 | 892 | 72 490,47 | 1 217,83 | 19,54 |
| 3 | Réguliers · 0 | 669 | 46 885,78 | 275,74 | 9,47 |
| 3 | Occasionnels · 1 | 677 | 30 784,73 | 124,58 | 6,35 |

Les groupes sont nommés après ajustement. Le volume d’achats ne prouve aucune régularité temporelle. L’amplitude entre centres atteint 1,832 écart-type pour les achats et 1,817 pour les dépenses, contre 0,068 pour la récence. La catégorie Vins arrive en tête des dépenses des trois segments. Cela décrit une moyenne de groupe.

- VIP — tester un avantage premium par e-mail CRM. Suivre le réachat à 60 jours.
- Réguliers — tester des points de fidélité et une vente croisée. Suivre le panier et le réachat à 90 jours.
- Occasionnels — tester un coupon de découverte par e-mail ou sur le site. Réserver la relance aux clients éligibles selon leur récence. Suivre les achats à 30 jours.

Comparer chaque offre à un groupe témoin randomisé. Les KPI sont prospectifs. Le projet ne démontre ni rentabilité ni causalité. Prévoir une validation temporelle, des contrôles de dérive et un examen de l’équité du ciblage.
