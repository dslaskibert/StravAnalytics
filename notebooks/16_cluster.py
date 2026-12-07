"""
16b — Bascule finale v3 : Ward k=4 sur pool 7 (avec reprise_density)
Fix du bug singularité + nommage + push dans activities_enriched.
"""
import os
import pathlib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from dotenv import load_dotenv
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.stats import chi2
from sklearn.preprocessing import StandardScaler
from sqlalchemy import create_engine

load_dotenv()
engine = create_engine(os.environ["DATABASE_URL"].replace("postgres://", "postgresql://", 1))

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

K = 4
POOL_7 = ["log_distance", "sqrt_elev", "weather_temperature",
          "sun_load", "pace_last_5_mean", "log_rest", "reprise_density"]

# ── Chargement + features ─────────────────────────────────────────────────────
df = pd.read_sql("SELECT * FROM activities_enriched", engine)
mask = (
    (df["is_accompagne"] == 0)
    & (df["distance_km"].between(1, 30))
    & (df["pace_last_5_mean"].notna())
    & (df["days_since_last"].notna())
    & (df["weather_temperature"].notna())
    & (df["sun_load"].notna())
    & (df["elev_per_km"].notna())
    & (df["ewma_dsl_a01"].notna())
)
dfs = df[mask].copy().reset_index(drop=True)
dfs["log_distance"] = np.log1p(dfs["distance_km"])
dfs["sqrt_elev"] = np.sqrt(dfs["elev_per_km"].clip(lower=0))
dfs["log_rest"] = np.log1p(dfs["days_since_last"])
dfs["reprise_density"] = dfs["ewma_dsl_a01"]

X = StandardScaler().fit_transform(dfs[POOL_7].values)

# ── Ward k=4 ──────────────────────────────────────────────────────────────────
Z = linkage(X, method="ward", metric="euclidean")
dfs["cluster_raw"] = fcluster(Z, t=K, criterion="maxclust")

# ── Profils pour nommage ──────────────────────────────────────────────────────
print("=== Profil absolu des 4 clusters solo (pool 7) ===")
profile = dfs.groupby("cluster_raw").agg(
    n=("id", "count"),
    dist_km=("distance_km", "mean"),
    pace=("pace_min_km", "mean"),
    T=("weather_temperature", "mean"),
    sun=("sun_load", "mean"),
    elev_per_km=("elev_per_km", "mean"),
    rest=("days_since_last", "mean"),
    reprise=("reprise_density", "mean"),
).round(2)
print(profile)

Xz = pd.DataFrame(X, columns=POOL_7)
Xz["cluster_raw"] = dfs["cluster_raw"].values
zprofile = Xz.groupby("cluster_raw").mean().round(2)
print("\n=== Z-scores pour nommage ===")
print(zprofile)

# ── Nommage auto (à ajuster si nécessaire) ────────────────────────────────────
def auto_name(z):
    if z["reprise_density"] > 0.7:
        return "Reprise après pause"
    if z["sqrt_elev"] > 0.6:
        return "Vallonnée"
    if z["sun_load"] < -0.5:
        return "Footing nocturne"
    if z["sun_load"] > 0.3:
        return "Sortie diurne"
    return f"Cluster {int(z.name)}"

name_map = {int(c): auto_name(zprofile.loc[c]) for c in zprofile.index}
print(f"\nNommage auto : {name_map}")
print("→ Si un nom ne colle pas, édite name_map à la main en haut du bloc push et relance juste le bas du script.")

dfs["cluster_solo"] = dfs["cluster_raw"].astype(int)
dfs["cluster_name_solo"] = dfs["cluster_solo"].map(name_map)

# ── Modèle mixte (toutes sorties) : cluster vs is_accompagne ─────────────────
print("\n=== Impact des clusters dans le modèle mixte (toutes sorties) ===")
df_km = pd.read_sql("SELECT * FROM activities_km", engine)
df_act_all = df.copy()
df_act_all = df_act_all.drop(columns=["cluster", "cluster_name"], errors="ignore")
df_act_all = df_act_all.merge(dfs[["id", "cluster_solo", "cluster_name_solo"]],
                              on="id", how="left")
# Convention : cluster 0 pour accompagnée, 1..4 pour solo
df_act_all["cluster_full"] = df_act_all["cluster_solo"].fillna(-1).astype(int)
df_act_all.loc[df_act_all["is_accompagne"] == 1, "cluster_full"] = 0
df_act_all["cluster_full"] = df_act_all["cluster_full"].where(
    df_act_all["cluster_full"] == 0, df_act_all["cluster_full"] + 1)
df_act_all["cluster_full"] = df_act_all["cluster_full"].astype("category")

dfm_full = df_km.merge(
    df_act_all[["id", "weather_temperature", "pace_last_5_mean",
                "sun_load", "T_x_sun", "cluster_full", "distance_km"]],
    left_on="activity_id", right_on="id")
dfm_full = dfm_full.rename(columns={"pace_min_per_km": "pace_km",
                                    "distance_km": "dist_totale_km"})
m2 = ((~dfm_full["is_partial"])
      & dfm_full["pace_km"].between(3, 10)
      & dfm_full["dist_totale_km"].between(1, 30)
      & dfm_full["pace_last_5_mean"].notna()
      & dfm_full["cluster_full"].notna())
dfm_full = dfm_full[m2]
counts = dfm_full.groupby("activity_id")["km_index"].transform("count")
dfm_full = dfm_full[counts >= 3]

f_base = ("pace_km ~ weather_temperature + I(weather_temperature**2) "
          "+ dist_totale_km + pace_last_5_mean "
          "+ fraction_completed + avg_grade_pct "
          "+ T_x_sun + I(T_x_sun**2)")  # pas de is_accompagne ni cluster
f_full = f_base + " + C(cluster_full)"  # cluster absorbe is_accompagne

m_base = smf.mixedlm(f_base, data=dfm_full, groups=dfm_full["activity_id"]).fit(
    method=["bfgs", "powell", "cg"], reml=False)
m_full = smf.mixedlm(f_full, data=dfm_full, groups=dfm_full["activity_id"]).fit(
    method=["bfgs", "powell", "cg"], reml=False)
lrt = 2 * (m_full.llf - m_base.llf)
k_diff = len(m_full.fe_params) - len(m_base.fe_params)
p = 1 - chi2.cdf(lrt, df=k_diff)
print(f"ΔAIC = {m_full.aic - m_base.aic:.2f}  |  LRT = {lrt:.2f}  |  p = {p:.4f}")
print(f"σ_between base : {np.sqrt(float(m_base.cov_re.iloc[0,0]))*60:.1f} s/km")
print(f"σ_between full : {np.sqrt(float(m_full.cov_re.iloc[0,0]))*60:.1f} s/km")

# ── Push dans activities_enriched ─────────────────────────────────────────────
print("\n=== Push activities_enriched (cluster + cluster_name) ===")
df_push = df.copy().drop(columns=["cluster", "cluster_name"], errors="ignore")
df_push = df_push.merge(dfs[["id", "cluster_solo", "cluster_name_solo"]],
                        on="id", how="left")
df_push["cluster"] = df_push["cluster_solo"].fillna(-1).astype(int)
df_push.loc[df_push["is_accompagne"] == 1, "cluster"] = 0
df_push["cluster"] = df_push["cluster"].where(df_push["cluster"] == 0,
                                              df_push["cluster"] + 1)
df_push["cluster"] = df_push["cluster"].replace(-1, np.nan)
df_push["cluster_name"] = df_push["cluster_name_solo"]
df_push.loc[df_push["is_accompagne"] == 1, "cluster_name"] = "Sortie accompagnée"
df_push = df_push.drop(columns=["cluster_solo", "cluster_name_solo"])

df_push.to_sql("activities_enriched", engine, if_exists="replace", index=False)
print(df_push.groupby(["cluster", "cluster_name"]).size())