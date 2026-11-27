import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine

os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)

# ---------- B1: load and hide the labels ----------
wine = load_wine(as_frame=True)
X = wine.data            # DataFrame, 178 rows x 13 measurements
cultivar = wine.target   # Series of 0/1/2 -- set aside until B6

print(wine.DESCR)

desc = X.describe().T[["mean", "std", "min", "max"]]
desc["range"] = desc["max"] - desc["min"]
print(desc.round(2).sort_values("std", ascending=False))

# ---------- B2: PCA on the raw data ----------
from sklearn.decomposition import PCA

pca_raw = PCA()                 # keep every component
pca_raw.fit(X)

evr_raw = pd.Series(pca_raw.explained_variance_ratio_,
                    index=[f"PC{i+1}" for i in range(13)])
print("explained variance ratio (raw PCA):")
print(evr_raw.round(4))

load_raw = pd.Series(pca_raw.components_[0], index=X.columns)
print("PC1 loadings, sorted by absolute value:")
print(load_raw.reindex(load_raw.abs().sort_values(ascending=False).index).round(4))

# ---------- B3: scale, then PCA again ----------
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
Z = scaler.fit_transform(X)          # keep scaler for B5
print("Z column means, largest |mean|:", np.abs(Z.mean(axis=0)).max().round(6))
print("Z column stds, min and max:", Z.std(axis=0).min().round(4),
      Z.std(axis=0).max().round(4))

pca = PCA()
scores = pca.fit_transform(Z)
names = [f"PC{i+1}" for i in range(13)]
evr = pd.Series(pca.explained_variance_ratio_, index=names)
cum = evr.cumsum()
print(pd.DataFrame({"ratio": evr, "cumulative": cum}).round(4))
n90 = int(np.argmax(cum.values >= 0.9)) + 1
print("components needed for 90%:", n90)
print("PC1-PC2 plane keeps:", round(cum["PC2"], 4))

# scree plot
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(range(1, 14), evr.values, label="per component")
ax.plot(range(1, 14), cum.values, "o-", color="C1", label="cumulative")
ax.axhline(0.9, color="red", linestyle="--", label="0.9")
ax.set_xticks(range(1, 14))
ax.set_xlabel("component")
ax.set_ylabel("explained variance ratio")
ax.legend()
ax.grid(True)
plt.tight_layout()
plt.savefig("figures/B3_scree.png", dpi=150)
plt.close()

# loadings of PC1 and PC2
load = pd.DataFrame(pca.components_[:2].T, index=X.columns, columns=["PC1", "PC2"])
print("loadings sorted by PC1:")
print(load.sort_values("PC1", ascending=False).round(3))
print("loadings sorted by PC2:")
print(load.sort_values("PC2", ascending=False).round(3))
load.to_csv("results/B3_loadings.csv")

# scatter on the PC1-PC2 plane, single colour
fig, ax = plt.subplots(figsize=(6, 5))
ax.scatter(scores[:, 0], scores[:, 1], s=20, color="gray")
ax.set_xlabel(f"PC1 ({evr['PC1']:.1%})")
ax.set_ylabel(f"PC2 ({evr['PC2']:.1%})")
ax.grid(True)
plt.tight_layout()
plt.savefig("figures/B3_pc1_pc2.png", dpi=150)
plt.close()

# ---------- B4: K-Means ----------
from sklearn.cluster import KMeans

# (a) k = 3, n_init = 1, eight different random starts
print("(a) k=3, n_init=1:")
inertia_a = []
for rs in range(8):
    km1 = KMeans(n_clusters=3, init="k-means++", n_init=1, max_iter=300, random_state=rs)
    km1.fit(Z)
    inertia_a.append(km1.inertia_)
    print("  random_state", rs, "inertia", round(km1.inertia_, 3))
print("  min", round(min(inertia_a), 3), " max", round(max(inertia_a), 3))

km10 = KMeans(n_clusters=3, init="k-means++", n_init=10, max_iter=300, random_state=0)
km10.fit(Z)
print("  n_init=10, random_state=0 inertia:", round(km10.inertia_, 3))

# (b) inertia for k = 1..10
ks = list(range(1, 11))
inert = []
for k in ks:
    kmk = KMeans(n_clusters=k, init="k-means++", n_init=10, max_iter=300, random_state=0)
    kmk.fit(Z)
    inert.append(kmk.inertia_)
inert_table = pd.DataFrame({"k": ks, "inertia": inert})
inert_table["drop"] = inert_table["inertia"].diff().round(1)
print(inert_table.round(1).to_string(index=False))

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(ks, inert, "o-")
ax.set_xticks(ks)
ax.set_xlabel("k (number of clusters)")
ax.set_ylabel("inertia")
ax.grid(True)
plt.tight_layout()
plt.savefig("figures/B4_elbow.png", dpi=150)
plt.close()

# ---------- B5: what are the clusters? ----------
km = km10                                  # k=3, n_init=10, random_state=0
labels = km.labels_
sizes = np.bincount(labels)
print("cluster sizes:", sizes)

# centres in real units
centres = pd.DataFrame(scaler.inverse_transform(km.cluster_centers_),
                       columns=X.columns)
centres.index.name = "cluster"
print("centres (real units):")
print(centres.round(2).T)
centres.round(3).to_csv("results/B5_centres.csv")

# centres in scaled units, ordered by how much they differ
centres_z = pd.DataFrame(km.cluster_centers_, columns=X.columns)
spread = centres_z.max() - centres_z.min()
tab_z = centres_z.T.assign(spread=spread).sort_values("spread", ascending=False)
print("centres (scaled units, std), sorted by spread:")
print(tab_z.round(2))

# PC1-PC2 scatter coloured by cluster
cent_pc = pca.transform(km.cluster_centers_)
fig, ax = plt.subplots(figsize=(6, 5))
for c in range(3):
    ax.scatter(scores[labels == c, 0], scores[labels == c, 1], s=20,
               label=f"cluster {c} (n={sizes[c]})")
ax.scatter(cent_pc[:, 0], cent_pc[:, 1], marker="X", s=150, color="black",
           label="centres")
ax.set_xlabel(f"PC1 ({evr['PC1']:.1%})")
ax.set_ylabel(f"PC2 ({evr['PC2']:.1%})")
ax.legend()
ax.grid(True)
plt.tight_layout()
plt.savefig("figures/B5_clusters.png", dpi=150)
plt.close()

# ---------- B6: the reveal ----------
def agreement(cultivar, labels):
    table = pd.crosstab(cultivar, labels)
    return table, table.max(axis=0).sum() / len(cultivar)

# (i) scaled data (already fitted as km), (ii) raw data, (iii) first two PCs of Z
km_raw = KMeans(n_clusters=3, init="k-means++", n_init=10, max_iter=300,
                random_state=0).fit(X)
km_pc2 = KMeans(n_clusters=3, init="k-means++", n_init=10, max_iter=300,
                random_state=0).fit(scores[:, :2])

versions = {
    "scaled data (13 features)": km.labels_,
    "raw data (13 features)": km_raw.labels_,
    "first 2 PCs of scaled data": km_pc2.labels_,
}
rows = []
for name, lab in versions.items():
    table, agr = agreement(cultivar, lab)
    print(name)
    print(table)
    print("agreement:", round(agr, 3))
    rows.append({"version": name, "agreement": agr})

agr_table = pd.DataFrame(rows)
print(agr_table.round(3).to_string(index=False))
agr_table.to_csv("results/B_agreement.csv", index=False)

# ---------- Bonus: what do labels buy you? ----------
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline

Xtr, Xte, ctr, cte = train_test_split(X, cultivar, test_size=0.25,
                                      random_state=42, stratify=cultivar)
pipe_full = make_pipeline(StandardScaler(), KNeighborsClassifier(5))
pipe_pca = make_pipeline(StandardScaler(), PCA(n_components=2),
                         KNeighborsClassifier(5))

bonus_rows = []
for name, pipe in [("scaler + KNN(5), 13 features", pipe_full),
                   ("scaler + PCA(2) + KNN(5)", pipe_pca)]:
    pipe.fit(Xtr, ctr)
    bonus_rows.append({"model": name, "test accuracy": pipe.score(Xte, cte)})
bonus_table = pd.DataFrame(bonus_rows)
print("Bonus: train rows", len(Xtr), " test rows", len(Xte))
print(bonus_table.round(3).to_string(index=False))