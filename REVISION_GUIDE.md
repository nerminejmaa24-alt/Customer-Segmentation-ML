# Fiche de soutenance

## Présentation en une minute

« J’ai étudié 2 238 clients sans étiquette de segmentation. Après nettoyage, j’ai standardisé sept variables et comparé quatre familles de modèles. Deux groupes K-Means offrent la meilleure séparation du banc de référence. J’ai retenu trois niveaux pour tester des actions différentes, en signalant leur stabilité plus faible. L’application montre comment chaque variable rapproche un client du centre choisi. Les campagnes restent à évaluer par expérimentation. »

## Fil conducteur

1. Montrer les 2 240 lignes, les 24 revenus manquants et les deux dates de naissance hors plage. Expliquer la médiane, moins sensible aux extrêmes que la moyenne.
2. Décrire les dépenses par six familles, les achats par trois canaux, le revenu, la récence, les visites mensuelles, l’âge estimé et les enfants. Écarter l’ID des calculs de distance.
3. Montrer les distributions et la corrélation achats–dépenses. Deux variables corrélées peuvent donner davantage de poids au comportement commercial malgré la standardisation.
4. Expliquer le développement 80 %, les cinq plis et les 20 % réservés. Chaque transformation est apprise sur la partie d’entraînement correspondante.
5. Comparer les algorithmes et la grille du [bilan](RESULTS_SUMMARY.md). K-Means et la hiérarchie balaient K=2…10. K-Means teste deux initialisations, trois nombres de départs et deux plafonds d’itérations. La hiérarchie teste dix couples liaison–distance. DBSCAN croise trois voisinages et sept rayons par voisinage. GMM croise neuf nombres de composantes, quatre structures de covariance et deux nombres de départs.
6. Présenter les indices, le cas du singleton, puis les ARI. Justifier trois profils par les dépenses et les volumes avant de montrer les offres.
7. Ouvrir Prédiction client, charger un exemple, lancer le calcul, lire les deux distances les plus faibles et commenter le signe des contributions.
8. Terminer par les limites et un protocole A/B. Proposer l’offre à un groupe tiré au sort et comparer le réachat à celui du témoin dans la même fenêtre.

## Formules à connaître

| Quantité | Formule | Sens |
|---|---|---|
| Standardisation | zⱼ = (xⱼ − μⱼ) / σⱼ | Moyenne et écart-type d’apprentissage, variance avec diviseur n |
| IQR | Q3 − Q1 | Bornes Q1 − 1,5 IQR et Q3 + 1,5 IQR |
| Distance | d²(z,c) = Σⱼ (zⱼ − cⱼ)² | Minimiser d² ou d donne le même gagnant |
| Inertie | W = Σᵢ ‖zᵢ − cₗ₍ᵢ₎‖² | Dispersion interne. Elle tend à diminuer quand K augmente |
| Silhouette | s = (b − a) / max(a,b) | a moyenne des distances au groupe propre, b plus petite moyenne vers un autre groupe. Entre −1 et 1, singleton conventionnellement à zéro |
| Davies-Bouldin | moyenneᵢ maxⱼ≠ᵢ (Sᵢ + Sⱼ)/d(cᵢ,cⱼ) | S dispersion moyenne au centre. Plus bas est préférable |
| Calinski-Harabasz | [B/(K−1)] / [W/(n−K)] | B dispersion intergroupes. Plus haut est préférable à population comparable |
| ARI | (RI − espérance du RI) / (1 − espérance du RI) | Accord des paires corrigé du hasard, 1 pour deux partitions identiques à permutation près |
| AIC et BIC | 2p − 2 log L et p log n − 2 log L | p paramètres, L vraisemblance maximisée. Minima entre GMM sur les mêmes observations |
| Contribution | Δⱼ = (zⱼ − cᵣⱼ)² − (zⱼ − cₚⱼ)² | p prédit, r concurrent. Δ positif favorise p et ΣΔ = dᵣ² − dₚ² |

## Questions possibles

**Supervisé ou non supervisé ?** Une tâche supervisée apprend une cible connue. Ici on cherche une structure sans classes véritables. Une réponse à une campagne serait une autre cible et une autre question.

**Pourquoi aucune accuracy ?** Les noms commerciaux sont attribués après la partition. Comparer le modèle à ses propres noms serait circulaire. Les indices internes et la stabilité répondent à des questions distinctes.

**Pourquoi ne pas retenir la silhouette 0,8550 ?** La liaison complète sépare 1 789 clients d’un seul individu sur le développement. Les autres clients sont en moyenne bien plus proches entre eux que de cet individu. Vérifier les effectifs avant de conclure.

**Pourquoi K-Means ?** Une règle d’affectation déterministe et lisible une fois les centres appris, un coût d’inférence faible et une méthode predict native. Ses limites sont la sensibilité aux extrêmes et la préférence pour des groupes compacts.

**Que fait k-means++ ?** Après un premier centre, les nouveaux centres sont tirés en privilégiant les observations éloignées des centres déjà choisis. n_init répète les départs et conserve la plus faible inertie. max_iter borne chaque optimisation.

**Pourquoi Ward en euclidien ?** Ward minimise l’augmentation de variance interne lors d’une fusion. Single utilise la distance minimale, complete la maximale et average la moyenne entre points des deux groupes.

**Comment régler DBSCAN ?** Trier les distances au voisin de rang min_samples en comptant le point lui-même. Tester plusieurs quantiles de cette courbe. Les points de bruit ne forment pas un segment commercial. Afficher systématiquement la couverture.

**Pourquoi quatre covariances GMM ?** Full autorise une matrice par groupe, tied la partage, diag annule les covariances croisées et spherical utilise une variance par groupe. EM alterne estimation des responsabilités et mise à jour des paramètres. Le BIC minimal à dix composantes est en bord de grille.

**Deux ou trois ?** Sur les 2 238 clients, 0,3203 contre 0,2227 de silhouette. Sur le test, 0,3259 contre 0,2296. L’ARI moyen sur sous-échantillons passe de 0,9771 à 0,6436. Les trois profils ont néanmoins 19,54, 9,47 et 6,35 achats moyens. Ils justifient trois campagnes pilotes, avec suivi de la stabilité.

**Quel sens donner à “régulier” ?** Un niveau intermédiaire de volume et de dépenses. Il faudrait les dates des transactions pour juger de la régularité dans le temps.

**Pourquoi le client reçoit-il cette offre ?** Le modèle choisit un centre sur sept dimensions. Les écarts de distance expliquent le groupe. Une règle propose l’offre à partir du profil moyen. Le modèle ne calcule ni probabilité de conversion ni confiance.

**Pourquoi une PCA ?** Les deux premiers axes résument une partie de la variance pour une visualisation. Une proximité sur le dessin ne garantit pas la même affectation dans les sept dimensions.

**Quels outils ?** Python et VS Code sous Windows, PowerShell pour l’automatisation, pandas et NumPy pour les calculs, scikit-learn pour la préparation et les modèles, Joblib pour la persistance, Matplotlib et Seaborn pour les figures, Pillow pour vérifier les PNG, Plotly et Streamlit pour la consultation et AppTest pour la régression.
