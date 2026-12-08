"""
Page Analyse — résultats scientifiques du TZ (v4 — nb 17 random slopes + nb 18 bimodalité).

Trois modèles ajustés en live :
  - Modèle mixte par-km H3 (nb 08) : décomposition de variance (4 blocs)
    + coefs. Inclut `reprise_density` (significatif à la granularité km, p≈0.04).
  - Modèle mixte H3 + random slope sur fraction_completed (nb 17) :
    extraction des BLUPs pour montrer que le negative split est contextuel.
  - Modèle OLS par-sortie (nb 07) : effet marginal T × sun + simulateur.

Et deux tests statistiques :
  - Hartigan's dip (nb 18) : rejette la bimodalité
  - GMM BIC K=1 vs K=2 (nb 18) : rejette aussi

Les features dérivées sont déjà en base via `src/enrich_features.py`.
Les modèles sont fittés au chargement et cachés 1 h.
"""
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import statsmodels.formula.api as smf
from scipy import stats as sst
from scipy.stats import chi2, mannwhitneyu
from sklearn.mixture import GaussianMixture
from dotenv import load_dotenv
from sqlalchemy import create_engine

from utils import PAPER_BG, PLOT_BG, STRAVA_BLUE, STRAVA_ORANGE

load_dotenv()

st.set_page_config(page_title="Analyse - StravAnalytics", layout="wide")


# ──────────────────────────────────────────────────────────────────────────────
# Chargement et fit
# ──────────────────────────────────────────────────────────────────────────────

@st.cache_data(ttl=3600)
def load_enriched():
    url = os.environ["DATABASE_URL"].replace("postgres://", "postgresql://", 1)
    engine = create_engine(url, pool_pre_ping=True)
    df_act = pd.read_sql("SELECT * FROM activities_enriched", engine)
    df_km = pd.read_sql("SELECT * FROM activities_km", engine)
    if "reprise_density" not in df_act.columns and "ewma_dsl_a01" in df_act.columns:
        df_act["reprise_density"] = df_act["ewma_dsl_a01"]
    return df_act, df_km


@st.cache_data(ttl=3600)
def fit_models(df_km_raw, df_act_raw):
    """H3 mixte + H3 random slope + OLS par-sortie + tests bimodalité."""
    if "reprise_density" not in df_act_raw.columns and "ewma_dsl_a01" in df_act_raw.columns:
        df_act_raw = df_act_raw.copy()
        df_act_raw["reprise_density"] = df_act_raw["ewma_dsl_a01"]

    # ── Merge km × sortie
    act_cols = ["id", "distance_km", "weather_temperature", "weather_humidity",
                "elev_per_km", "pace_last_5_mean", "pace_min_km", "start_date_local",
                "sun_load", "T_x_sun", "is_accompagne", "reprise_density",
                "cluster", "cluster_name"]
    df = df_km_raw.merge(df_act_raw[act_cols], left_on="activity_id", right_on="id")
    df = df.rename(columns={
        "pace_min_per_km": "pace_km",
        "pace_min_km": "pace_sortie",
        "km_distance_m": "km_dist_m",
        "distance_km": "dist_totale_km",
    })

    mask = (
        (~df["is_partial"])
        & (df["pace_km"].between(3, 10))
        & (df["dist_totale_km"] >= 1)
        & (df["dist_totale_km"] < 30)
        & (df["pace_last_5_mean"].notna())
        & (df["reprise_density"].notna())
    )
    dfm = df[mask].copy()
    counts = dfm.groupby("activity_id")["km_index"].transform("count")
    dfm = dfm[counts >= 3]

    # ── Modèle null mixte
    null_model = smf.mixedlm("pace_km ~ 1", data=dfm,
                              groups=dfm["activity_id"]).fit(method="lbfgs")
    var_between_null = float(null_model.cov_re.iloc[0, 0])
    var_within_null = float(null_model.scale)

    # ── H3 final (random intercept seul)
    formula_h3 = ("pace_km ~ weather_temperature + I(weather_temperature**2) "
                  "+ dist_totale_km + pace_last_5_mean "
                  "+ fraction_completed + avg_grade_pct "
                  "+ T_x_sun + I(T_x_sun**2) + is_accompagne "
                  "+ reprise_density")
    full = smf.mixedlm(formula_h3, data=dfm, groups=dfm["activity_id"])\
        .fit(method=["bfgs", "powell", "cg"])
    var_between_full = float(full.cov_re.iloc[0, 0])
    var_within_full = float(full.scale)

    # ── H3 + random slope (nb 17)
    m_h3_ml = smf.mixedlm(formula_h3, data=dfm, groups=dfm["activity_id"])\
        .fit(method=["bfgs", "powell", "cg"], reml=False)
    m_rs = smf.mixedlm(formula_h3, data=dfm, groups=dfm["activity_id"],
                       re_formula="~fraction_completed")\
        .fit(method=["bfgs", "powell", "cg"], reml=False)
    lrt = 2 * (m_rs.llf - m_h3_ml.llf)
    p_lrt_rs = 1 - chi2.cdf(lrt, df=2)
    delta_aic_rs = m_rs.aic - m_h3_ml.aic

    # BLUPs
    beta_mean_frac = float(m_rs.fe_params["fraction_completed"])
    blups = pd.DataFrame([
        {"activity_id": aid,
         "u_intercept": float(re["Group"]),
         "u_slope": float(re["fraction_completed"])}
        for aid, re in m_rs.random_effects.items()
    ])
    blups["slope_total"] = beta_mean_frac + blups["u_slope"]
    blups["accel_s_per_km"] = -blups["slope_total"] * 60

    # Merge avec les clusters
    sortie_feats = dfm.drop_duplicates("activity_id")[
        ["activity_id", "cluster", "cluster_name"]
    ]
    blups = blups.merge(sortie_feats, on="activity_id")

    # ── OLS par-sortie H2 (pour simulateur T × sun)
    df_act_filt = df_act_raw[(df_act_raw["distance_km"] >= 1)
                              & (df_act_raw["distance_km"] < 30)].copy()
    df_act_filt = df_act_filt.dropna(subset=["pace_last_5_mean"])
    formula_sortie = ("pace_min_km ~ weather_temperature + I(weather_temperature**2) "
                      "+ distance_km + elev_per_km + pace_last_5_mean "
                      "+ T_x_sun + I(T_x_sun**2) + is_accompagne")
    model_sortie = smf.ols(formula_sortie, data=df_act_filt).fit()

    # ── Test bimodalité (nb 18) sur les sorties solo
    dfs_solo = df_act_raw[(df_act_raw["is_accompagne"] == 0)
                           & (df_act_raw["distance_km"].between(1, 30))].copy()
    pace_solo = dfs_solo["pace_min_km"].dropna().values

    # Hartigan's dip
    try:
        from diptest import diptest
        dip, pval_dip = diptest(pace_solo)
    except ImportError:
        dip, pval_dip = None, None

    # GMM BIC
    X_pace = pace_solo.reshape(-1, 1)
    bics = {}
    gmms = {}
    for k in [1, 2, 3]:
        gm = GaussianMixture(n_components=k, random_state=42, n_init=10).fit(X_pace)
        bics[k] = gm.bic(X_pace)
        gmms[k] = gm

    return {
        "dfm": dfm,
        "df_act_filt": df_act_filt,
        "null_model": null_model,
        "full_model": full,
        "model_sortie": model_sortie,
        "var_between_null": var_between_null,
        "var_within_null": var_within_null,
        "var_between_full": var_between_full,
        "var_within_full": var_within_full,
        # Nouveaux (v4) :
        "blups": blups,
        "lrt_rs": lrt,
        "p_lrt_rs": p_lrt_rs,
        "delta_aic_rs": delta_aic_rs,
        "beta_mean_frac": beta_mean_frac,
        "pace_solo": pace_solo,
        "dip": dip,
        "pval_dip": pval_dip,
        "bics": bics,
        "gmms": gmms,
    }


# ──────────────────────────────────────────────────────────────────────────────
# UI
# ──────────────────────────────────────────────────────────────────────────────

st.title("📊 Analyse — Qu'est-ce qui explique ma pace ?")
st.caption("Résultats des modèles statistiques sur mes sorties running (projet TZ, v4)")

if st.button("🔄 Clear cache", help="Si des colonnes manquent après un refresh pipeline"):
    st.cache_data.clear()
    st.rerun()

df_act, df_km = load_enriched()

if "reprise_density" not in df_act.columns:
    if "ewma_dsl_a01" in df_act.columns:
        df_act = df_act.copy()
        df_act["reprise_density"] = df_act["ewma_dsl_a01"]
    else:
        st.error("❌ Colonne `ewma_dsl_a01` absente. Lance `python src/enrich_features.py` puis Clear cache.")
        st.stop()

with st.spinner("Ajustement des modèles (mixte + random slopes + bimodalité)…"):
    res = fit_models(df_km, df_act)

dfm = res["dfm"]
df_act_filt = res["df_act_filt"]
full = res["full_model"]
m_sortie = res["model_sortie"]
pf = full.fe_params
ps = m_sortie.params
blups = res["blups"]

total_var = res["var_between_null"] + res["var_within_null"]
feat_between = res["var_between_null"] - res["var_between_full"]
feat_within = res["var_within_null"] - res["var_within_full"]

pct_feat = (feat_between + feat_within) / total_var * 100
pct_feat_sortie = feat_between / total_var * 100
pct_feat_km = feat_within / total_var * 100
pct_jour = res["var_between_full"] / total_var * 100
pct_bruit = res["var_within_full"] / total_var * 100

sigma_total_s = np.sqrt(total_var) * 60
coef_acc_mixte = pf.get("is_accompagne", 0)
acc_sec_mixte = coef_acc_mixte * 60
coef_reprise = pf.get("reprise_density", 0)
p_reprise = full.pvalues.get("reprise_density", 1)


# ── Hero : 4 KPI ─────────────────────────────────────────────────────────────

st.subheader("Décomposition de la variance de ma pace instantanée (modèle mixte H3 final)")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Expliqué par les features", f"{pct_feat:.0f} %",
            help="T°, forme, distance, D+/km, position dans la sortie, pente, ensoleillement, flag accompagnée, densité de reprise")
col2.metric("Forme du jour (résiduelle)", f"{pct_jour:.0f} %",
            help="Variabilité jour à jour non expliquée (sommeil, nutrition, humeur, fatigue cumulée)")
col3.metric("Bruit intra-sortie", f"{pct_bruit:.0f} %",
            help="Variation km à km — plancher irréductible sans data physio continue")
col4.metric("Impact course accompagnée", f"+{acc_sec_mixte:.0f} s/km",
            help="Coef du flag is_accompagne dans le modèle mixte")

st.caption(f"σ total de la pace instantanée : **{sigma_total_s:.1f} s/km** · "
           f"basée sur {len(dfm)} km dans {dfm['activity_id'].nunique()} sorties")


# ── Section 1 : barres empilées ──────────────────────────────────────────────

st.divider()
st.subheader("Les quatre composantes de ma variance")

parts = [
    ("Features — contexte sortie", pct_feat_sortie, STRAVA_ORANGE),
    ("Features — avancement intra-sortie", pct_feat_km, STRAVA_BLUE),
    ("Forme du jour résiduelle", pct_jour, "#4A4E69"),
    ("Bruit intra-sortie", pct_bruit, "#9A9DA6"),
]

fig_decomp = go.Figure()
for label, pct, color in parts:
    fig_decomp.add_trace(go.Bar(
        y=["Variance totale"], x=[pct], orientation="h",
        marker=dict(color=color),
        name=f"{label} ({pct:.1f} %)",
        text=f"{pct:.1f}%" if pct > 4 else "",
        textposition="inside",
        textfont=dict(color="white", size=14),
        hovertemplate=f"{label}: %{{x:.1f}} %<extra></extra>",
    ))

fig_decomp.update_layout(
    barmode="stack", plot_bgcolor=PLOT_BG, paper_bgcolor=PAPER_BG,
    font=dict(color="white"),
    xaxis=dict(gridcolor="#3D3D42", title="Part de la variance totale (%)", range=[0, 100]),
    yaxis=dict(showticklabels=False),
    height=180, margin=dict(l=20, r=20, t=20, b=20),
    legend=dict(orientation="h", yanchor="top", y=-0.3, xanchor="center", x=0.5),
)
st.plotly_chart(fig_decomp, use_container_width=True)

with st.expander("Comment lire ce graphique"):
    st.markdown(f"""
    - **Features contexte sortie** ({pct_feat_sortie:.1f} %) : T°, ensoleillement, flag accompagnée, distance, forme physique récente, densité de reprise.
    - **Features avancement** ({pct_feat_km:.1f} %) : fraction complétée (negative split) et pente locale.
    - **Forme du jour résiduelle** ({pct_jour:.1f} %) : variabilité entre sorties non expliquée.
      Facteurs probables non capturés : sommeil, nutrition, humeur, fatigue cumulée.
    - **Bruit intra-sortie** ({pct_bruit:.1f} %) : micro-variations km à km — **plancher irréductible** sans data physio continue.

    L'**ICC** du modèle null est de **{res['var_between_null']/(res['var_between_null']+res['var_within_null']):.2f}** :
    ma pace est bien plus déterminée par *quel jour je cours* que par *où je suis dans la sortie*.
    """)


# ── Section 2 : météo + ensoleillement ──────────────────────────────────────

st.divider()
st.subheader("🌡️ Météo + ensoleillement : la vraie chaleur ressentie")

st.markdown(f"""
L'intuition "la température ralentit" cache un effet plus subtil :
**ce qui ralentit vraiment, c'est l'interaction entre la T° et l'ensoleillement**.
25 °C à 22 h en été (soleil couché) n'est pas la même expérience que 25 °C à 14 h en mai.

*Figure et simulateur basés sur le **modèle OLS par-sortie** (R²_adj = {m_sortie.rsquared_adj:.2f}),
où T × sun est significatif (p (T × sun)² = {m_sortie.pvalues['I(T_x_sun ** 2)']:.3f}).
Le mixte par-km dilue T × sun à cause d'une confusion saisonnière avec `is_accompagne`.*
""")

med_dist_s = df_act_filt["distance_km"].median()
med_elev_s = df_act_filt["elev_per_km"].median()
med_pace5_s = df_act_filt["pace_last_5_mean"].median()


def predict_pace_sortie(T, sun, is_acc=0, dist=med_dist_s, elev=med_elev_s, pace5=med_pace5_s):
    T_x_sun = T * sun / 100
    return (ps["Intercept"]
            + ps["weather_temperature"] * T
            + ps["I(weather_temperature ** 2)"] * T**2
            + ps["T_x_sun"] * T_x_sun
            + ps["I(T_x_sun ** 2)"] * T_x_sun**2
            + ps["distance_km"] * dist
            + ps["elev_per_km"] * elev
            + ps["pace_last_5_mean"] * pace5
            + ps["is_accompagne"] * is_acc)


T_grid = np.linspace(-2, 32, 100)
pace_ombre = [predict_pace_sortie(T, sun=0) for T in T_grid]
pace_soleil = [predict_pace_sortie(T, sun=50) for T in T_grid]

fig_meteo = go.Figure()
fig_meteo.add_trace(go.Scatter(
    x=df_act["weather_temperature"], y=df_act["pace_min_km"], mode="markers",
    marker=dict(size=8, color=df_act["sun_load"], colorscale="YlOrRd", showscale=True,
                colorbar=dict(title="Élévation<br>solaire (°)"),
                line=dict(width=0.5, color="rgba(255,255,255,0.3)")),
    name="Mes sorties",
    hovertemplate="T°: %{x:.1f}°C<br>Pace: %{y:.2f} min/km<extra></extra>"))
fig_meteo.add_trace(go.Scatter(x=T_grid, y=pace_ombre, mode="lines",
    line=dict(color="#4A4E69", width=3, dash="dash"), name="À l'ombre (sun = 0°)"))
fig_meteo.add_trace(go.Scatter(x=T_grid, y=pace_soleil, mode="lines",
    line=dict(color=STRAVA_ORANGE, width=3), name="Plein soleil (sun = 50°)"))
fig_meteo.update_layout(
    plot_bgcolor=PLOT_BG, paper_bgcolor=PAPER_BG, font=dict(color="white"),
    xaxis=dict(gridcolor="#3D3D42", title="Température (°C)"),
    yaxis=dict(gridcolor="#3D3D42", title="Pace (min/km)", autorange="reversed"),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    height=500)
st.plotly_chart(fig_meteo, use_container_width=True)

st.markdown("### 🎛️ Simulateur")
st.caption("Fais varier T° et ensoleillement — pace à conditions médianes, hors sortie accompagnée.")

sim_cols = st.columns([2, 2, 3])
with sim_cols[0]:
    sim_T = st.slider("Température (°C)", -2, 32, 15, 1)
with sim_cols[1]:
    sim_sun = st.slider("Élévation solaire (°)", 0, 60, 30, 5)
with sim_cols[2]:
    pace_sim = predict_pace_sortie(sim_T, sim_sun)
    pace_min = int(pace_sim)
    pace_sec = int(round((pace_sim - pace_min) * 60))
    if pace_sec == 60:
        pace_min += 1
        pace_sec = 0
    delta_s = (pace_sim - predict_pace_sortie(15, 0)) * 60
    st.metric("Pace prédite", f"{pace_min}:{pace_sec:02d} min/km",
              delta=f"{delta_s:+.0f} s/km vs 15°C ombre", delta_color="inverse")


# ── Section 3 : Course accompagnée ───────────────────────────────────────────

st.divider()
st.subheader("👥 Course accompagnée : la variable manquante")

n_accompagne = int(df_act["is_accompagne"].sum())
pace_solo_all = df_act.loc[df_act["is_accompagne"] == 0, "pace_min_km"]
pace_acc = df_act.loc[df_act["is_accompagne"] == 1, "pace_min_km"]
delta_mean = (pace_acc.mean() - pace_solo_all.mean()) * 60

acc_cols = st.columns(3)
acc_cols[0].metric("Sorties flaggées accompagnées", f"{n_accompagne}/{len(df_act)}")
acc_cols[1].metric("Pace moyenne : solo vs accompagnée",
                   f"{pace_solo_all.mean():.2f} → {pace_acc.mean():.2f} min/km")
acc_cols[2].metric("Ralentissement moyen", f"+{delta_mean:.0f} s/km",
                   help=f"Coef dans le modèle mixte : +{acc_sec_mixte:.0f} s/km")

fig_acc = go.Figure()
fig_acc.add_trace(go.Box(y=pace_solo_all, name=f"Solo (n={len(pace_solo_all)})",
                         marker_color=STRAVA_BLUE, boxmean=True))
fig_acc.add_trace(go.Box(y=pace_acc, name=f"Accompagnée (n={len(pace_acc)})",
                         marker_color=STRAVA_ORANGE, boxmean=True))
fig_acc.update_layout(
    plot_bgcolor=PLOT_BG, paper_bgcolor=PAPER_BG, font=dict(color="white"),
    yaxis=dict(gridcolor="#3D3D42", title="Pace (min/km)", autorange="reversed"),
    height=400, showlegend=False,
    title=dict(text="Distribution des pace par groupe", font=dict(size=14)))
st.plotly_chart(fig_acc, use_container_width=True)


# ── Section 4 : Densité de reprise ──────────────────────────────────────────

st.divider()
st.subheader("🔄 Densité de reprise : la régularité qui compte au niveau km")

st.markdown(f"""
Nouvelle feature **`reprise_density`** : EWMA α=0.1 des `days_since_last` (demi-vie ≈ 6.6 sorties).
Capture la régularité de la pratique sur plusieurs sorties successives.

**Asymétrie de granularité** :
- **Significative dans le mixte par-km** : coef = +{coef_reprise*60:.1f} s/km par jour, p = {p_reprise:.3f}
- **Non-significative en OLS par-sortie** (p ≈ 0.35) : la régularité joue sur la *variance intra-sortie*
  plus que sur la pace moyenne par sortie.
""")

fig_rep = go.Figure()
fig_rep.add_trace(go.Histogram(x=df_act["reprise_density"].dropna(), nbinsx=30,
    marker=dict(color=STRAVA_ORANGE, line=dict(color="white", width=0.5))))
fig_rep.update_layout(
    plot_bgcolor=PLOT_BG, paper_bgcolor=PAPER_BG, font=dict(color="white"),
    xaxis=dict(gridcolor="#3D3D42", title="Densité de reprise (j, EWMA α=0.1)"),
    yaxis=dict(gridcolor="#3D3D42", title="Nombre de sorties"),
    height=320, showlegend=False,
    title=dict(text="Distribution de ma densité de reprise", font=dict(size=14)))
st.plotly_chart(fig_rep, use_container_width=True)


# ── Section 5 : Negative split — contextuel, pas universel (nb 17) ─────────

st.divider()
st.subheader("🏃‍♂️ Negative split : contextuel, pas universel")

accel_moy = -res["beta_mean_frac"] * 60
coef_frac = full.fe_params["fraction_completed"]
p_frac = full.pvalues["fraction_completed"]

rs_cols = st.columns(4)
rs_cols[0].metric("Negative split moyen", f"{accel_moy:.1f} s/km",
                  help="Effet fixe de fraction_completed dans le modèle mixte H3+RS")
rs_cols[1].metric("Dispersion inter-sorties (σ)", f"{blups['accel_s_per_km'].std():.1f} s/km",
                  help="Écart-type des accélérations individuelles sur les 97 sorties")
rs_cols[2].metric("LRT random slope", f"p = {res['p_lrt_rs']:.3f}",
                  delta=f"ΔAIC = {res['delta_aic_rs']:+.1f}",
                  delta_color="inverse",
                  help="H₀ : variance du slope = 0. p < 0.05 → random slope significatif")
rs_cols[3].metric("Plage [25% - 75%]",
                  f"[{blups['accel_s_per_km'].quantile(0.25):.0f}, {blups['accel_s_per_km'].quantile(0.75):.0f}] s/km")

st.markdown(f"""
L'effet moyen de **{accel_moy:.1f} s/km** du modèle H3 était un **effet marginal imposé**.
En enrichissant le modèle d'un random slope sur `fraction_completed` (notebook 17),
on révèle que **l'amplitude du negative split varie significativement entre sorties**
(LRT p = {res['p_lrt_rs']:.3f}, ΔAIC = {res['delta_aic_rs']:+.1f}).
""")

# Histogramme des accélérations individuelles
fig_blup_hist = go.Figure()
fig_blup_hist.add_trace(go.Histogram(
    x=blups["accel_s_per_km"], nbinsx=25,
    marker=dict(color=STRAVA_ORANGE, line=dict(color="white", width=0.5)),
    name="Accélérations individuelles"))
fig_blup_hist.add_vline(x=accel_moy, line_dash="dash", line_color="white",
                        annotation_text=f"Moyenne : {accel_moy:.1f} s/km",
                        annotation_position="top right")
fig_blup_hist.add_vline(x=0, line_color="white", opacity=0.3)
fig_blup_hist.update_layout(
    plot_bgcolor=PLOT_BG, paper_bgcolor=PAPER_BG, font=dict(color="white"),
    xaxis=dict(gridcolor="#3D3D42", title="Accélération individuelle début → fin (s/km)"),
    yaxis=dict(gridcolor="#3D3D42", title="Nombre de sorties"),
    height=330, showlegend=False,
    title=dict(text="Chaque sortie a sa propre amplitude de negative split", font=dict(size=14)))
st.plotly_chart(fig_blup_hist, use_container_width=True)

# Boxplot par cluster
if blups["cluster_name"].notna().any():
    order = blups.groupby("cluster_name")["accel_s_per_km"].median().sort_values().index.tolist()
    fig_blup_cl = go.Figure()
    palette_box = {"Sortie accompagnée": "#E63946", "Longue diurne en forme": "#2A9D8F",
                   "Vallonnée fraîche": "#4A4E69", "Footing estival modéré": "#E9C46A",
                   "Reprise après pause": "#F4A261"}
    for name in order:
        sub = blups.loc[blups["cluster_name"] == name, "accel_s_per_km"]
        fig_blup_cl.add_trace(go.Box(y=sub, name=name,
            marker_color=palette_box.get(name, "#888"), boxmean=True))
    fig_blup_cl.add_hline(y=accel_moy, line_dash="dash", line_color="white", opacity=0.6,
                          annotation_text=f"Moyenne : {accel_moy:.0f} s/km",
                          annotation_position="top right")
    fig_blup_cl.update_layout(
        plot_bgcolor=PLOT_BG, paper_bgcolor=PAPER_BG, font=dict(color="white"),
        yaxis=dict(gridcolor="#3D3D42", title="Accélération individuelle (s/km)"),
        height=400, showlegend=False,
        title=dict(text="Amplitude du negative split par type de sortie", font=dict(size=14)))
    st.plotly_chart(fig_blup_cl, use_container_width=True)

with st.expander("Interprétation"):
    st.markdown(f"""
    - **Le negative split n'est pas un pattern universel** : il varie selon le type de sortie.
    - **Plus marqué après une pause** (*Reprise après pause*, ~30 s/km) : démarrage prudent, accélération quand le corps répond.
    - **Moins marqué en course accompagnée** (~20 s/km) : rythme dicté par le partenaire.
    - **Quasi nul sur les courses longues bien gérées** : le semi-marathon du 08/06/2024 a une accélération individuelle de -0.2 s/km — effort constant volontaire, pas de negative split. **Confirmation forte que c'est un choix de pacing**, pas un artefact mécanique.
    """)


# ── Section 6 : Test de bimodalité (nb 18) ──────────────────────────────────

st.divider()
st.subheader("🔬 Distribution de la pace : test de bimodalité")

st.markdown("""
Le notebook 11 montrait un creux visuel à ~5 min/km dans la KDE de ma pace, suggérant un éventuel
**seuil mental** (« soit je suis au-dessus, soit je pousse pour passer en dessous »). Test formel ici.
""")

pace_solo = res["pace_solo"]
dip = res["dip"]
pval_dip = res["pval_dip"]
bics = res["bics"]
gmms = res["gmms"]
delta_bic_21 = bics[2] - bics[1]

bm_cols = st.columns(3)
if dip is not None:
    bm_cols[0].metric("Hartigan's dip (p-value)", f"{pval_dip:.3f}",
                      delta="H₀ unimodalité non rejetée" if pval_dip >= 0.05 else "H₀ rejetée",
                      delta_color="off" if pval_dip >= 0.05 else "normal",
                      help="H₀ : distribution unimodale. p ≥ 0.05 → pas de preuve de multimodalité.")
else:
    bm_cols[0].metric("Hartigan's dip", "N/A", help="pip install diptest")
bm_cols[1].metric("ΔBIC (K=2 vs K=1)", f"{delta_bic_21:+.1f}",
                  delta="K=1 meilleur" if delta_bic_21 > 0 else "K=2 meilleur",
                  delta_color="off" if delta_bic_21 > 0 else "normal",
                  help="ΔBIC < -10 = preuve forte pour bimodalité. Ici > 0 = unimodalité")
bm_cols[2].metric("Sorties solo analysées", f"{len(pace_solo)}",
                  help="Sorties avec is_accompagne=0 et distance ∈ [1, 30[ km")

# Figure : KDE + GMM
kde = sst.gaussian_kde(pace_solo, bw_method="scott")
x_grid = np.linspace(pace_solo.min() - 0.1, pace_solo.max() + 0.1, 500)
dens_emp = kde(x_grid)
pdf_k1 = np.exp(gmms[1].score_samples(x_grid.reshape(-1, 1)))
pdf_k2 = np.exp(gmms[2].score_samples(x_grid.reshape(-1, 1)))

fig_bim = go.Figure()
fig_bim.add_trace(go.Scatter(x=x_grid, y=dens_emp, mode="lines",
    line=dict(color=STRAVA_BLUE, width=3), name="KDE empirique", fill="tozeroy",
    fillcolor="rgba(0, 149, 182, 0.15)"))
fig_bim.add_trace(go.Scatter(x=x_grid, y=pdf_k1, mode="lines",
    line=dict(color="#E63946", width=2, dash="dot"),
    name=f"GMM K=1 (BIC={bics[1]:.1f})"))
fig_bim.add_trace(go.Scatter(x=x_grid, y=pdf_k2, mode="lines",
    line=dict(color="#2A9D8F", width=2),
    name=f"GMM K=2 (BIC={bics[2]:.1f})"))
fig_bim.add_vline(x=5.0, line_dash="dash", line_color="white", opacity=0.4,
                  annotation_text="5 min/km (seuil hypothétique)",
                  annotation_position="top right")
fig_bim.update_layout(
    plot_bgcolor=PLOT_BG, paper_bgcolor=PAPER_BG, font=dict(color="white"),
    xaxis=dict(gridcolor="#3D3D42", title="pace_min_km (min/km)"),
    yaxis=dict(gridcolor="#3D3D42", title="Densité"),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    height=400)
st.plotly_chart(fig_bim, use_container_width=True)

with st.expander("Hypothèse réfutée — interprétation"):
    st.markdown(f"""
    **Les deux tests convergent** :
    - **Hartigan's dip** : p = {pval_dip:.3f} (loin du seuil 0.05) → unimodalité non rejetée.
    - **BIC GMM** : K=1 bat K=2 de +{delta_bic_21:.1f} points → le mélange à 2 gaussiennes n'apporte rien.

    **L'hypothèse "seuil mental à 5 min/km" soulevée au 25/11 n'est pas statistiquement soutenue.**
    Le creux visuel du nb 11 était un **artefact d'inclusion** des sorties accompagnées (toutes > 6 min/km)
    qui créaient une bosse secondaire. Une fois ces sorties écartées (`is_accompagne = 0`), la distribution
    de la pace solo est **compatible avec une distribution unimodale**.

    **Ce qui subsiste** : les sorties lentes diffèrent des rapides par leur **distance** (+3 km, p = 10⁻⁴)
    et leur **densité de reprise** (+2 j, p = 0.008). La pace est un **continuum lié au contexte**,
    pas un choix binaire autour d'un seuil.

    **Résultat négatif honnête** qui corrige un biais graphique et illustre la rigueur méthodo :
    *une illustration graphique n'est pas une preuve statistique*.
    """)


# ── Section 7 : Coefficients du modèle mixte ────────────────────────────────

st.divider()
st.subheader("📐 Coefficients du modèle mixte final (H3)")

coef_df = pd.DataFrame({
    "Coefficient": full.fe_params.round(4),
    "Erreur std": full.bse_fe.round(4),
    "z": (full.fe_params / full.bse_fe).round(2),
    "p-value": full.pvalues.loc[full.fe_params.index].round(4),
})
coef_df.index.name = "Variable"
st.dataframe(coef_df, use_container_width=True)

st.caption(f"Modèle mixte H3 : `pace_km ~ T + T² + dist_totale + pace_last_5 + fraction_completed "
           f"+ avg_grade + T × sun + (T × sun)² + is_accompagne + reprise_density + (1 | activity_id)` · "
           f"n = {int(full.nobs)} km, {dfm['activity_id'].nunique()} sorties")


# ── Caveat ───────────────────────────────────────────────────────────────────

st.divider()
with st.container(border=True):
    n_sans_desc = (df_act["description"].isna()
                    | (df_act["description"].astype(str).str.strip() == "")).sum()
    st.markdown(f"""
    **Limites et asymétries méthodologiques**
    - **{pct_jour:.0f} % de forme du jour résiduelle** inexpliquée. Facteurs probables non mesurés :
      sommeil, nutrition, humeur, fatigue cumulée, HRV.
    - **{pct_bruit:.0f} % de bruit intra-sortie** = **plancher irréductible** sans data physio continue.
      Avec les ~{pct_jour:.0f} % de "forme du jour", environ **{pct_jour+pct_bruit:.0f} % de la variance
      ne sera jamais explicable** avec les features de contexte accessibles.
    - **Asymétrie de granularité pour `reprise_density`** : significative dans le mixte par-km (p ≈ 0.04),
      non-significative dans l'OLS par-sortie du nb 07 (p ≈ 0.35).
    - **Random slopes (nb 17)** : LRT p = {res['p_lrt_rs']:.3f}, le negative split moyen -{accel_moy:.0f} s/km
      est une **marginale** qui cache une forte dispersion inter-sorties (σ ≈ {blups['accel_s_per_km'].std():.0f} s/km).
    - **Bimodalité pace (nb 18) réfutée** : Hartigan p = {pval_dip:.3f}, ΔBIC = +{delta_bic_21:.1f}.
      Le creux apparent du nb 11 à ~5 min/km était un artefact d'inclusion des sorties accompagnées.
    - **{n_accompagne} sorties flaggées accompagnées** sur {len(df_act)} : coefficient basé sur peu d'observations.
    - **{n_sans_desc} sorties sans description Strava** : non flaggables, biais de non-flaggage possible.
    - **Typologie cluster v3** (page `8_Clusters`) : descriptivement riche mais ne gagne rien dans le mixte
      au-delà d'`is_accompagne` → résultat négatif honnête.
    - **FC exclue** du modèle principal (seulement sorties post-Garmin la fournissent).
    """)
