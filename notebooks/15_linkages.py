"""
15 — Linkages alternatifs pour clustering hiérarchique
Compare single, average, complete, Ward sur le pool 6 features de contexte pur
(nb 10 v2 sans pr_binary). Critères : dendrogrammes visuels + ARI inter-méthodes.

Usage : python src/15_linkages.py
"""
import os
import pathlib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dotenv import load_dotenv
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster, cophenet
from scipy.spatial.distance import pdist
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score, davies_bouldin_score
from sklearn.preprocessing import StandardScaler
from sqlalchemy import create_engine

load_dotenv()
engine = create_engine(os.environ["DATABASE_URL"].replace("postgres://", "postgresql://", 1))

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "docs" / "figures"
NOTES_DIR = ROOT / "docs" / "notes"
FIG_DIR.mkdir(parents=True, exist_ok=True)
NOTES_DIR.mkdir(parents=True, exist_ok=True)

# ── Chargement et préparation du pool ─────────────────────────────────────────
df = pd.read_sql("SELECT * FROM activities_enriched", engine)
print(f"Total activités : {len(df)}")

# Filtres identiques au nb 10 v2 : solo uniquement, distance plausible
mask = (
    (df["is_accompagne"] == 0)
    & (df["distance_km"].between(1, 30))
    & (df["pace_last_5_mean"].notna())
    & (df["days_since_last"].notna())
    & (df["weather_temperature"].notna())
    & (df["sun_load"].notna())
    & (df["elev_per_km"].notna())
)
dfs = df[mask].copy()
print(f"Solo exploitables : {len(dfs)}")

# Pool 6 features (contexte pur, sans pr_binary)
dfs["log_distance"] = np.log1p(dfs["distance_km"])
dfs["sqrt_elev"] = np.sqrt(dfs["elev_per_km"].clip(lower=0))
dfs["log_rest"] = np.log1p(dfs["days_since_last"])

POOL = ["log_distance", "sqrt_elev", "weather_temperature",
        "sun_load", "pace_last_5_mean", "log_rest"]

X = StandardScaler().fit_transform(dfs[POOL].values)
print(f"Pool : {POOL}")
print(f"Matrice X : {X.shape}")

# ── Linkages hiérarchiques ─────────────────────────────────────────────────────
LINKAGES = ["single", "average", "complete", "ward"]
dist_pdist = pdist(X, metric="euclidean")

results = {}
for method in LINKAGES:
    Z = linkage(X, method=method, metric="euclidean")
    coph_corr, _ = cophenet(Z, dist_pdist)
    results[method] = {"Z": Z, "coph": coph_corr}
    print(f"{method:10s} : corr. cophénétique = {coph_corr:.3f}")

# ── Partitions à k=3 et k=4 pour chaque linkage ───────────────────────────────
labels_hier = {}
for method in LINKAGES:
    for k in [3, 4]:
        lab = fcluster(results[method]["Z"], t=k, criterion="maxclust")
        labels_hier[(method, k)] = lab

# K-means de référence (pour comparer aux linkages)
labels_km = {}
for k in [3, 4]:
    km = KMeans(n_clusters=k, n_init=20, random_state=42).fit(X)
    labels_km[k] = km.labels_

# ── Métriques de qualité ──────────────────────────────────────────────────────
print("\n=== Métriques de qualité ===")
print(f"{'Méthode':<12} {'k':<3} {'silhouette':<12} {'DB':<8} {'tailles'}")
print("-" * 70)
for method in LINKAGES:
    for k in [3, 4]:
        lab = labels_hier[(method, k)]
        sil = silhouette_score(X, lab) if len(set(lab)) > 1 else np.nan
        db = davies_bouldin_score(X, lab) if len(set(lab)) > 1 else np.nan
        tailles = sorted(pd.Series(lab).value_counts().tolist(), reverse=True)
        print(f"{method:<12} {k:<3} {sil:<12.3f} {db:<8.3f} {tailles}")
for k in [3, 4]:
    lab = labels_km[k]
    sil = silhouette_score(X, lab)
    db = davies_bouldin_score(X, lab)
    tailles = sorted(pd.Series(lab).value_counts().tolist(), reverse=True)
    print(f"{'kmeans':<12} {k:<3} {sil:<12.3f} {db:<8.3f} {tailles}")

# ── Matrices ARI inter-méthodes ───────────────────────────────────────────────
methods_all = [("single", 3), ("average", 3), ("complete", 3), ("ward", 3), ("kmeans", 3),
               ("single", 4), ("average", 4), ("complete", 4), ("ward", 4), ("kmeans", 4)]

def get_lab(m, k):
    return labels_km[k] if m == "kmeans" else labels_hier[(m, k)]

for k in [3, 4]:
    print(f"\n=== Matrice ARI inter-méthodes (k={k}) ===")
    ms = ["single", "average", "complete", "ward", "kmeans"]
    mat = pd.DataFrame(index=ms, columns=ms, dtype=float)
    for m1 in ms:
        for m2 in ms:
            mat.loc[m1, m2] = adjusted_rand_score(get_lab(m1, k), get_lab(m2, k))
    print(mat.round(3).to_string())

# ── Dendrogrammes 4 panels ────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(16, 10))
for ax, method in zip(axes.flat, LINKAGES):
    dendrogram(results[method]["Z"], ax=ax, color_threshold=0,
               above_threshold_color="#4A4E69", no_labels=True)
    ax.set_title(f"{method.capitalize()}  —  corr. cophénétique = {results[method]['coph']:.3f}")
    ax.set_xlabel("Sorties")
    ax.set_ylabel("Distance")
plt.suptitle("Dendrogrammes par critère de linkage (pool 6 features, n=93 solo)",
             fontsize=14, y=1.00)
plt.tight_layout()
plt.savefig(FIG_DIR / "15_dendrogrammes_4linkages.png", dpi=150, bbox_inches="tight")
print(f"\nFigure sauvée : {FIG_DIR / '15_dendrogrammes_4linkages.png'}")
plt.show()

# ── Comparaison tailles k=3 vs k=4 par linkage ────────────────────────────────
print("\n=== Évolution des tailles k=3 → k=4 par linkage ===")
for method in LINKAGES:
    t3 = sorted(pd.Series(labels_hier[(method, 3)]).value_counts().tolist(), reverse=True)
    t4 = sorted(pd.Series(labels_hier[(method, 4)]).value_counts().tolist(), reverse=True)
    print(f"  {method:10s}  k=3 {str(t3):<30} → k=4 {t4}")

# ── Export des labels pour inspection éventuelle ──────────────────────────────
out = dfs[["id", "start_date_local"] + POOL].copy()
for method in LINKAGES:
    for k in [3, 4]:
        out[f"cluster_{method}_k{k}"] = labels_hier[(method, k)]
for k in [3, 4]:
    out[f"cluster_kmeans_k{k}"] = labels_km[k]
out.to_csv(NOTES_DIR / "2026-12-09-linkages-labels.csv", index=False)
print(f"Labels sauvés : {NOTES_DIR / '2026-12-09-linkages-labels.csv'}")