"""Figures scientifiques régénérées depuis les artefacts validés."""
from shutil import copyfile
from textwrap import fill
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image
from segmentation_utils import (ASSETS, SOURCE, OUTPUTS, FEATURES, COLORS, SEGMENTS,
                                load_cluster_labels, explain_point)

ASSETS.mkdir(exist_ok=True)
navy, blue, teal, grey = "#122D49", "#2456B8", "#007C78", "#62768A"
sns.set_theme(style="whitegrid", rc={"text.color":navy, "axes.labelcolor":navy,
    "axes.titlecolor":navy, "grid.alpha":.22, "axes.spines.top":False, "axes.spines.right":False})
short = ["Revenu", "Dépenses", "Achats", "Récence (j)", "Visites/mois", "Âge (ans)", "Enfants"]
labels = dict(zip(FEATURES, short))
files = []


def data(stem):
    return pd.read_csv(OUTPUTS / (stem+".csv"))


def save(name, title):
    fig = plt.gcf()
    fig.suptitle(title, fontsize=16, fontweight="bold")
    path = ASSETS / (name+".png")
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=.25)
    files.append(path)
    plt.close(fig)


def panel(rows=1, cols=1, size=(10,5)):
    return plt.subplots(rows, cols, figsize=size, layout="constrained")[1]


def diagram(items):
    ax = panel(size=(11, 6))
    ax.axis("off")
    for i, (heading, detail) in enumerate(items):
        y = .91-i*.195
        ax.text(.04, y, str(i+1), color="white", va="center", ha="center",
                bbox=dict(boxstyle="circle,pad=.6", facecolor=teal, edgecolor="none"))
        ax.text(.11, y, heading, weight="bold", va="center", size=13)
        ax.text(.39, y, detail, va="center", size=11)
        if i < len(items)-1:
            ax.annotate("", (.04,y-.142), (.04,y-.055), arrowprops=dict(arrowstyle="->", color=grey))


raw = pd.read_csv(SOURCE, sep="\t")
clients = data("customers_segmented")
profile = data("cluster_profiles").set_index("Segment").loc[SEGMENTS]
centers = data("centroids").set_index("Segment").loc[SEGMENTS, FEATURES]
palette = list(COLORS.values())
diagram([
    ("Préparer", "Contrôles des dates et des ID · 7 variables"),
    ("Séparer", "80 % développement · 20 % test réservé"),
    ("Optimiser", "Imputation et échelle apprises sur le train · quatre méthodes"),
    ("Évaluer", "Validation croisée · ARI · prédiction sur le test"),
    ("Réajuster", "K-Means sur tous les clients · profils et règles marketing")])
save("01_pipeline","De la donnée brute aux segments")
diagram([
    ("Source", "data/marketing_campaign.csv · format tabulé"),
    ("Calcul hors ligne", "run_pipeline.py · Python, pandas et scikit-learn"),
    ("Artefacts", "CSV · StandardScaler et K-Means sérialisés · PNG"),
    ("Application", "app.py et modules ui_* · Streamlit et Plotly"),
    ("Décision", "Explorer · prédire · expliquer · tester une campagne")])
save("02_architecture","Architecture logicielle")
diagram([
    ("Source", f"Customer Personality Analysis · {len(raw)} lignes et {raw.shape[1]} colonnes"),
    ("Revenus manquants", f"{raw.Income.isna().sum()} observations avant imputation"),
    ("Lignes exclues", f"{len(raw)-len(clients)} années de naissance hors de la plage 1900–2026"),
    ("Données conservées", f"{len(clients)} clients · {clients[FEATURES].isna().sum().sum()} valeurs manquantes sur les 7 variables"),
    ("Variables", "Revenu, dépenses, achats, récence, visites, âge et enfants")])
save("03_dataset","Avant et après nettoyage")
axes = panel(2,4,(14,7))
for field, ax in zip(FEATURES,axes.flat):
    ax.hist(clients[field], bins=25 if clients[field].nunique()>25 else clients[field].nunique(), color=teal)
    ax.set(title=labels[field], ylabel="Clients")
axes.flat[-1].axis("off")
save("04_distributions","Distribution des sept variables")
ax = panel(size=(10,7))
sns.heatmap(clients[FEATURES].rename(columns=labels).corr(), annot=True, fmt=".2f",
            cmap="RdBu_r", vmin=-1, vmax=1, ax=ax)
save("05_correlations","Corrélations de Pearson")
axes = panel(1,2,(12,5))
sns.boxplot(x=clients.Income, ax=axes[0], color=teal)
axes[0].set_xlabel("Revenu annuel · unités du fichier")
impact = data("outlier_sensitivity_results")
impact.pivot(index="K",columns="Scenario",values="Silhouette").plot.bar(ax=axes[1], rot=0, color=[blue,teal])
axes[1].set_ylabel("Silhouette")
save("06_atypiques","Revenus extrêmes · sensibilité au bornage interquartile")
elbow = data("kmeans_evaluation")
for i, key in enumerate(["Inertie","Silhouette"],7):
    ax = panel()
    ax.plot(elbow.K, elbow[key], marker="o", color=blue)
    ax.set(xlabel="Nombre de groupes K", ylabel=key, xticks=elbow.K)
    save(f"{i:02d}_{key}", "K-Means · " + ("méthode du coude" if i==7 else "silhouette sur tous les clients"))

comp = data("model_comparison")
subset = comp[(comp.Modele=="DBSCAN") | (comp.K==3)].set_index("Modele")
subset = subset.rename(index={"DBSCAN":"DBSCAN*","Agglomerative":"Ward"})
axes = panel(2,2,(12,8))
for ax, field in zip(axes.flat, ["Silhouette","Davies_Bouldin","Calinski_Harabasz","Temps_s"]):
    subset[field].plot.bar(ax=ax, rot=0, color=[teal,grey,teal,blue])
    ax.set(xlabel="", ylabel=field.replace("_"," "))
    ax.bar_label(ax.containers[0], fmt="%.3f", fontsize=9)
    ax.margins(y=.18)
save("09_modeles", f"K = 3 imposé · *DBSCAN hors bruit ({subset.loc['DBSCAN*','Couverture_pct']:.1f} % couverts)")
for src, dst in [("32_k_distance","10_k_distance"),("33_tuning","11_optimisation"),("34_validation","12_validation")]:
    path = ASSETS / (dst+".png")
    copyfile(OUTPUTS / "figures" / (src+".png"), path)
    files.append(path)

axes = panel(1,3,(13,4))
for ax, key in zip(axes, ["Silhouette","Davies_Bouldin","Calinski_Harabasz"]):
    frame = comp[comp.Modele.eq("K-Means")]
    frame[frame.K.isin([2,3])].plot.bar(x="K",y=key,ax=ax,color=[teal,blue],rot=0,legend=False)
    ax.set_title(key.replace("_"," "))
    ax.bar_label(ax.containers[0],fmt="%.3f")
    ax.margins(y=.2)
save("13_k2_k3","K-Means · séparation interne sur la population complète")
pca = data("comparison_cluster_labels")
ax = panel(size=(10,6))
for name, color in COLORS.items():
    sub = pca[clients.Segment==name]
    ax.scatter(sub.PCA1,sub.PCA2,label=name,color=color,s=10,alpha=.65)
ax.legend()
ax.set(xlabel="Composante 1",ylabel="Composante 2")
save("14_pca","Projection PCA · K-Means à trois groupes")
ax = panel()
bars = ax.barh(SEGMENTS,profile.Nombre_Clients,color=palette)
ax.bar_label(bars,labels=[f" {n} ({n/len(clients):.1%})" for n in profile.Nombre_Clients])
ax.set_xlabel("Clients")
ax.margins(x=.25)
save("15_repartition","Répartition des clients")
fig, ax = plt.subplots(figsize=(9,7),subplot_kw={"projection":"polar"})
angles = np.linspace(0,2*np.pi,len(FEATURES),endpoint=False)
for name, row in centers.iterrows():
    ax.plot(np.r_[angles,angles[0]], np.r_[row.values,row.iloc[0]], label=name, color=COLORS[name], lw=2.5)
ax.set_xticks(angles,short)
ax.tick_params(axis="x",pad=18)
ax.set_ylim(-1.2,1.2)
ax.legend(loc="upper center",bbox_to_anchor=(.5,-.12),ncol=3)
save("16_radar","Centroïdes · écarts-types autour de la moyenne")
ax = panel()
sns.heatmap(centers.rename(columns=labels), annot=True,fmt=".2f",center=0,cmap="RdBu_r",ax=ax)
save("17_centroides","Centroïdes standardisés du modèle sauvegardé")
stability = data("model_stability_results")
ax = panel()
sns.stripplot(data=stability, x="Variation", y="ARI", hue="K", dodge=True, jitter=False, ax=ax, palette=[blue,teal])
ax.set(ylim=(0,1.08),xlabel="",ylabel="Indice de Rand ajusté")
save("18_stabilite","Stabilité sur les observations communes · 10 essais par cas")
test = data("train_test_results")
ax = panel()
test[test.Modele.isin(test[test.Jeu=="Test"].Modele)].pivot(index="Modele",columns="Jeu",values="Silhouette").plot.bar(
    ax=ax,rot=0,color=[teal,blue])
ax.set(xlabel="",ylabel="Silhouette")
save("19_train_test","Séparation sur le développement et le test réservé")
model = joblib.load(OUTPUTS / "kmeans_model.pkl")
scale = joblib.load(OUTPUTS / "scaler.pkl")
example = data("prediction_examples").iloc[[0]]
point = scale.transform(example[FEATURES])[0]
distance, details, rival = explain_point(point,model,load_cluster_labels(),int(example.Cluster.iloc[0]))
ax = panel()
ax.barh(short, details[rival],color=np.where(details[rival]>=0,teal,grey))
ax.set_xlabel("Distance² au concurrent − distance² au centre retenu")
ax.axvline(0,color=navy,lw=1)
save("20_explication", f"Exemple · {example.Segment.iloc[0]} face à {rival}")
axes = panel(1,3,(12,4))
for ax, field in zip(axes,["Income","Total_Spending","Total_Purchases"]):
    bars = ax.bar(["VIP","Réguliers","Occasionnels"], profile[field], color=palette)
    ax.set_title(labels[field])
    ax.bar_label(bars,fmt="%.2f")
    ax.margins(y=.2)
save("21_profils","Moyennes par profil commercial")
plan = data("marketing_strategy_plan").set_index("Segment")
ax = panel(size=(12,6))
ax.axis("off")
for i,name in enumerate(SEGMENTS):
    row = plan.loc[name]
    y = .85 - i*.32
    ax.text(.01,y,name,weight="bold",color=COLORS[name],fontsize=14)
    ax.text(.01,y-.075,row.Priorite)
    ax.text(.3,y,fill(row.Action_Marketing,68),va="center")
    ax.text(.3,y-.105,f"{row.Canal} · KPI à suivre · {row.KPI}",color=teal)
save("22_marketing","Campagnes proposées · effets à mesurer")
for path in files:
    with Image.open(path) as image:
        assert min(image.info["dpi"]) > 299 and image.width > 1500
        image.verify()
print(len(files),"figures vérifiées à 300 DPI")
