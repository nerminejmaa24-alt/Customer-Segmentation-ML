# Déploiement sur Streamlit Community Cloud

Aucun dépôt distant ni aucune application publique n’ont été créés. Le point d’entrée est `app.py` à la racine du dossier Customer_Segmentation_ML.

## 1. Vérifier les droits puis créer un dépôt

La [fiche Kaggle d’Akash Patel](https://www.kaggle.com/imakash3011/customer-personality-analysis) indique CC0 pour Customer Personality Analysis. La [déclaration CC0](https://creativecommons.org/publicdomain/zero/1.0/deed.fr) permet la réutilisation et la redistribution dans la mesure des droits cédés. Les droits des tiers et la vie privée restent à vérifier. Cette indication concerne la fiche publique. La correspondance binaire de la copie locale avec l’original distant n’a pas été certifiée. Conserver la référence dans le rapport.

Créer un dépôt GitHub vide, privé au départ, sans README automatique. Vérifier que les données sont bien la version pédagogique autorisée. L’application lit les lignes individuelles et permet des exports. Ne jamais y substituer un fichier CRM réel dans une application publique. Les ID du jeu pédagogique sont des clés de ligne. Aucun identifiant de compte n’est requis dans le code.

## 2. Préparer et publier depuis PowerShell

Ouvrir le dossier contenant app.py. Exécuter les commandes du README pour installer et vérifier le projet avant la publication. Le dépôt local est initialisé sur la branche main. Sur une nouvelle copie sans dépôt, exécuter d’abord `git init -b main`.

```powershell
git add .gitignore .streamlit/config.toml *.py *.md requirements.txt launch_dashboard.bat data/marketing_campaign.csv outputs report_assets
git status --short
git diff --cached --stat
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -X utf8 check_dashboard.py
```

Examiner le contenu indexé et vérifier les données autorisées. Si un dépôt existe déjà, vérifier sa racine, sa branche et ses remotes avant toute opération. Les exclusions de .gitignore ne retirent pas de l’historique un fichier déjà suivi. Les PNG du dossier report_assets sont facultatifs sur le Cloud.

Conserver les CSV utilisés par les vues, les exemples et les deux fichiers Joblib de confiance `outputs/kmeans_model.pkl` et `outputs/scaler.pkl`. Les graphiques sont générés par Plotly. La figure 31 illustre le README. Les CSV intermédiaires sont inclus pour les contrôles et la rédaction du rapport. Après autorisation de publier, utiliser l’adresse réelle fournie par GitHub.

```powershell
git commit -m "Segmentation client et validation"
$Depot = Read-Host "URL GitHub du dépôt autorisé"
git remote add origin $Depot
git push -u origin main
```

## 3. Configurer Community Cloud

Se connecter à [Community Cloud](https://share.streamlit.io/) avec le compte GitHub autorisé. Choisir Create app, sélectionner le dépôt, la branche main et app.py. Si le dossier parent est la racine Git, donner le chemin complet dans le dépôt et vérifier l’emplacement des dépendances. Dans les paramètres avancés, sélectionner Python 3.13 si disponible. Aucun secret n’est nécessaire pour ce projet.

## 4. Déployer

Suivre la [procédure officielle](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy). Contrôler les autorisations d’accès, lancer Deploy et surveiller les journaux. Le serveur charge les artefacts calculés localement. Il n’exécute pas la recherche de paramètres. En cas de version indisponible, choisir une combinaison Python et dépendances prise en charge, puis régénérer et tester tous les artefacts avec la même version de scikit-learn avant de republier.

## 5. Recette

- Contrôler les 2 238 clients, les trois groupes, les 13 vues et les graphiques.
- Ouvrir **Customer prediction**, charger chaque exemple puis cliquer sur **Predict customer segment**. Contrôler la plus petite distance, la recommandation et l’export.
- Vérifier les filtres, **Reset all filters** et le CSV sur téléphone et ordinateur. Tester l’accès en navigation privée avec les permissions de l’audience prévue.
- Vérifier les journaux et la sensibilité des informations avant de partager l’adresse.

## 6. QR Code

Copier l’URL HTTPS réellement attribuée après validation. Dans le navigateur, utiliser la fonction de partage de page par QR code, télécharger l’image puis scanner une impression test depuis un autre appareil. Conserver également l’adresse lisible sous le code. Pour un accès privé, les destinataires devront avoir les droits nécessaires. Aucun QR code ne doit pointer vers localhost.
