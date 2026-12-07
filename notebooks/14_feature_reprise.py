"""
14 — Sélection de la variante de la feature « densité de reprise »
Compare mean_5 + EWMA(α=0.1..0.5) sur le modèle mixte final du nb 08.

Critères (dans l'ordre) :
  1. Significativité du coef (p-value)
  2. ΔAIC vs modèle sans la feature
  3. Corrélation avec days_since_last brut (si > 0.9, variante redondante)
  4. Demi-vie (interprétabilité)

Usage : python notebooks/14_feature_reprise.py
"""
import os
import re
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from dotenv import load_dotenv
from sqlalchemy import create_engine

load_dotenv()
engine = create_engine(os.environ["DATABASE_URL"].replace("postgres://", "postgresql://", 1))

import pathlib
ROOT = pathlib.Path(__file__).resolve().parent.parent  # racine du projet
FIG_DIR = ROOT / "docs" / "figures"
NOTES_DIR = ROOT / "docs" / "notes"
FIG_DIR.mkdir(parents=True, exist_ok=True)
NOTES_DIR.mkdir(parents=True, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

# ── Chargement et merge, identique au nb 08 ────────────────────────────────────
df_km  = pd.read_sql("SELECT * FROM activities_km", engine)
df_act = pd.read_sql("SELECT * FROM activities_enriched", engine)

REPRISE_COLS = ([c for c in df_act.columns if c.startswith("ewma_dsl_")]
                + ["mean_days_since_last_5"])

act_cols = ["id", "distance_km", "weather_temperature",
            "pace_last_5_mean", "pace_min_km", "start_date_local",
            "sun_load", "T_x_sun", "is_accompagne",
            "days_since_last"] + REPRISE_COLS

df = df_km.merge(df_act[act_cols], left_on="activity_id", right_on="id")
df = df.rename(columns={
    "pace_min_per_km": "pace_km",
    "pace_min_km": "pace_sortie",
    "distance_km": "dist_totale_km",
})

# Filtres identiques nb 08
mask = (
    (~df["is_partial"])
    & (df["pace_km"].between(3, 10))
    & (df["dist_totale_km"] >= 1)
    & (df["dist_totale_km"] < 30)
    & (df["pace_last_5_mean"].notna())
    & (df["days_since_last"].notna())
    & (df[REPRISE_COLS].notna().all(axis=1))
)
dfm = df[mask].copy()
counts = dfm.groupby("activity_id")["km_index"].transform("count")
dfm = dfm[counts >= 3]

print(f"n km : {len(dfm)}  |  n sorties : {dfm['activity_id'].nunique()}")

# ── Modèle de référence (nb 08 final) ─────────────────────────────────────────
FORMULA_REF = (
    "pace_km ~ weather_temperature + I(weather_temperature**2) "
    "+ dist_totale_km + pace_last_5_mean "
    "+ fraction_completed + avg_grade_pct "
    "+ T_x_sun + I(T_x_sun**2) + is_accompagne"
)
m_ref = smf.mixedlm(FORMULA_REF, data=dfm, groups=dfm["activity_id"]).fit(
    method=["bfgs", "powell", "cg"], reml=False)
aic_ref = m_ref.aic
var_b_ref = float(m_ref.cov_re.iloc[0, 0])
var_w_ref = float(m_ref.scale)

print(f"\nRéférence (nb 08 final) : AIC = {aic_ref:.2f}  "
      f"σ_between = {np.sqrt(var_b_ref)*60:.1f} s/km  "
      f"σ_within = {np.sqrt(var_w_ref)*60:.1f} s/km")

# ── Grille de variantes ───────────────────────────────────────────────────────
results = []
act_lvl = dfm.drop_duplicates("activity_id")  # une ligne par sortie pour corr

for col in REPRISE_COLS:
    # Demi-vie théorique pour les EWMA
    if col.startswith("ewma_dsl_a"):
        alpha = int(col.split("a")[-1]) / 10
        halflife = np.log(2) / -np.log(1 - alpha) if alpha < 1 else 0
        label = f"EWMA α={alpha:.1f} (demi-vie {halflife:.1f} sorties)"
    else:
        label = "Moyenne simple n=5"

    # Fit
    f = FORMULA_REF + f" + {col}"
    try:
        m = smf.mixedlm(f, data=dfm, groups=dfm["activity_id"]).fit(
            method=["bfgs", "powell", "cg"], reml=False)
    except Exception as e:
        results.append({"variante": label, "col": col, "erreur": str(e)})
        continue

    coef = m.fe_params[col]
    pval = m.pvalues[col]
    daic = m.aic - aic_ref
    var_b = float(m.cov_re.iloc[0, 0])
    dvar_b_pct = (var_b_ref - var_b) / var_b_ref * 100

    # Corrélation avec days_since_last brut (au niveau sortie)
    corr = act_lvl[[col, "days_since_last"]].corr().iloc[0, 1]

    results.append({
        "variante": label,
        "col": col,
        "coef": round(coef, 4),
        "p": round(pval, 4),
        "ΔAIC": round(daic, 2),
        "Δσ_between (%)": round(dvar_b_pct, 2),
        "corr(dsl brut)": round(corr, 3),
    })

res = pd.DataFrame(results)
print("\n=== Comparatif des variantes ===")
print(res.to_string(index=False))

# ── Recommandation automatique ────────────────────────────────────────────────
valid = res[(res["p"] < 0.05) & (res["corr(dsl brut)"].abs() < 0.9)].copy()
if valid.empty:
    print("\n⚠ Aucune variante significative avec corr < 0.9 : feature probablement non porteuse.")
else:
    best = valid.sort_values("ΔAIC").iloc[0]
    print(f"\n✓ Variante recommandée : {best['variante']}")
    print(f"  coef = {best['coef']}  p = {best['p']}  ΔAIC = {best['ΔAIC']}  "
          f"Δσ_between = {best['Δσ_between (%)']} %")

# ── Sauvegarde + figure comparative ───────────────────────────────────────────
res.to_csv(NOTES_DIR / "2026-12-09-reprise-grid.csv", index=False)
plt.savefig(FIG_DIR / "14_reprise_grid.png", dpi=150)

if "ΔAIC" in res.columns:
    fig, ax = plt.subplots(figsize=(10, 4))
    res_plot = res.dropna(subset=["ΔAIC"]).sort_values("ΔAIC")
    colors = ["#FC4C02" if p < 0.05 else "#C9CBD1" for p in res_plot["p"]]
    ax.barh(res_plot["variante"], res_plot["ΔAIC"], color=colors)
    ax.axvline(0, color="black", lw=1)
    ax.set_xlabel("ΔAIC vs modèle de référence (négatif = meilleur)")
    ax.set_title("Comparaison des variantes de la feature « densité de reprise »")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/14_reprise_grid.png", dpi=150)
    print(f"\nFigure sauvée : {FIG_DIR}/14_reprise_grid.png")