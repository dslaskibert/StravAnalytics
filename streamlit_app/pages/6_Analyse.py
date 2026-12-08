"""
Page Analyse — résultats scientifiques du TZ (v3 avec reprise_density).

Deux modèles ajustés en live :
  - Modèle mixte par-km (H3 final du nb 08) : décomposition de variance (4 blocs)
    + negative split + coefs. Inclut `reprise_density` (significatif à cette
    granularité, p≈0.04).
  - Modèle OLS par-sortie (H2 final du nb 07) : effet marginal T × sun
    + simulateur interactif. `reprise_density` testée mais écartée ici (p=0.35,
    asymétrie de granularité à documenter).

Les features dérivées (sun_load, T_x_sun, is_accompagne, ewma_dsl_a01 alias
reprise_density) sont déjà en base depuis `src/enrich_features.py`.

Les deux modèles sont fittés au chargement et cachés 1 h.
"""
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import statsmodels.formula.api as smf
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
    # Alias reprise_density
    if "reprise_density" not in df_act.columns and "ewma_dsl_a01" in df_act.columns:
        df_act["reprise_density"] = df_act["ewma_dsl_a01"]
    return df_act, df_km


@st.cache_data(ttl=3600)
def fit_models(df_km_raw, df_act_raw):
    """Modèle mixte par-km H3 final (avec reprise_density) + modèle OLS
    par-sortie H2 final (sans reprise_density, écartée à ce niveau p=0.35)."""

    # Defensive : alias reprise_density (le cache peut livrer un df sans)
    if "reprise_density" not in df_act_raw.columns and "ewma_dsl_a01" in df_act_raw.columns:
        df_act_raw = df_act_raw.copy()
        df_act_raw["reprise_density"] = df_act_raw["ewma_dsl_a01"]

    # ── Merge km × sortie pour le mixte
    act_cols = ["id", "distance_km", "weather_temperature", "weather_humidity",
                "elev_per_km", "pace_last_5_mean", "pace_min_km", "start_date_local",
                "sun_load", "T_x_sun", "is_accompagne", "reprise_density"]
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

    # ── Modèle null mixte pour décomposition initiale
    null_model = smf.mixedlm("pace_km ~ 1", data=dfm,
                              groups=dfm["activity_id"]).fit(method="lbfgs")
    var_between_null = float(null_model.cov_re.iloc[0, 0])
    var_within_null = float(null_model.scale)

    # ── Modèle mixte H3 final (avec reprise_density)
    formula_mixte = ("pace_km ~ weather_temperature + I(weather_temperature**2) "
                     "+ dist_totale_km + pace_last_5_mean "
                     "+ fraction_completed + avg_grade_pct "
                     "+ T_x_sun + I(T_x_sun**2) + is_accompagne "
                     "+ reprise_density")
    full = smf.mixedlm(formula_mixte, data=dfm, groups=dfm["activity_id"])\
        .fit(method=["bfgs", "powell", "cg"])
    var_between_full = float(full.cov_re.iloc[0, 0])
    var_within_full = float(full.scale)

    # ── Modèle OLS par-sortie H2 final (sans reprise_density, p=0.35 à ce niveau)
    df_act_filt = df_act_raw[(df_act_raw["distance_km"] >= 1)
                              & (df_act_raw["distance_km"] < 30)].copy()
    df_act_filt = df_act_filt.dropna(subset=["pace_last_5_mean"])
    formula_sortie = ("pace_min_km ~ weather_temperature + I(weather_temperature**2) "
                      "+ distance_km + elev_per_km + pace_last_5_mean "
                      "+ T_x_sun + I(T_x_sun**2) + is_accompagne")
    model_sortie = smf.ols(formula_sortie, data=df_act_filt).fit()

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
    }


# ──────────────────────────────────────────────────────────────────────────────
# UI
# ──────────────────────────────────────────────────────────────────────────────

st.title("📊 Analyse — Qu'est-ce qui explique ma pace ?")
st.caption("Résultats des modèles statistiques sur mes sorties running (projet TZ, v3)")

# Bouton d'urgence pour vider le cache streamlit
if st.button("🔄 Clear cache", help="Si des colonnes manquent après un refresh pipeline"):
    st.cache_data.clear()
    st.rerun()

df_act, df_km = load_enriched()

# ── Vérification robuste : alias reprise_density ou message d'erreur clair ───
if "reprise_density" not in df_act.columns:
    if "ewma_dsl_a01" in df_act.columns:
        df_act = df_act.copy()
        df_act["reprise_density"] = df_act["ewma_dsl_a01"]
    else:
        st.error(
            "❌ La colonne `ewma_dsl_a01` est absente de `activities_enriched`.\n\n"
            "**Fix** : depuis la racine du projet, lance :\n"
            "```\npython src/enrich_features.py\n```\n"
            "Puis clique sur **🔄 Clear cache** ci-dessus (ou menu ⋮ → Clear cache → Rerun)."
        )
        with st.expander("Diagnostic : colonnes disponibles dans activities_enriched"):
            st.write(sorted(df_act.columns.tolist()))
        st.stop()

with st.spinner("Ajustement des modèles…"):
    res = fit_models(df_km, df_act)

dfm = res["dfm"]
df_act_filt = res["df_act_filt"]
full = res["full_model"]            # mixte H3
m_sortie = res["model_sortie"]      # OLS H2
pf = full.fe_params
ps = m_sortie.params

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
            help="Variation km à km au sein d'une même sortie — plancher irréductible sans data physio continue")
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
    - **Features contexte sortie** ({pct_feat_sortie:.1f} %) : T°, ensoleillement, flag course accompagnée, distance, forme physique récente, densité de reprise.
    - **Features avancement** ({pct_feat_km:.1f} %) : fraction complétée (negative split) et pente locale.
    - **Forme du jour résiduelle** ({pct_jour:.1f} %) : variabilité entre sorties encore non expliquée.
      Facteurs probables non capturés : sommeil, nutrition, humeur, fatigue cumulée.
    - **Bruit intra-sortie** ({pct_bruit:.1f} %) : micro-variations km à km (feux, pauses, fractionnés informels) — **plancher irréductible** sans data physiologique continue (FC haute-fréquence, HRV, sommeil).

    L'**ICC** du modèle null est de **{res['var_between_null']/(res['var_between_null']+res['var_within_null']):.2f}** :
    ma pace est bien plus déterminée par *quel jour je cours* que par *où je suis dans la sortie*.
    """)


# ── Section 2 : météo + ensoleillement (modèle par-sortie) ───────────────────

st.divider()
st.subheader("🌡️ Météo + ensoleillement : la vraie chaleur ressentie")

st.markdown(f"""
L'intuition "la température ralentit" cache en réalité un effet plus subtil :
**ce qui ralentit vraiment, c'est l'interaction entre la T° et l'ensoleillement**.
25 °C à 22 h en été (soleil couché) n'est pas la même expérience que 25 °C à 14 h en mai (soleil au zénith).

*Cette figure et le simulateur sont basés sur le **modèle OLS par-sortie** (R²_adj = {m_sortie.rsquared_adj:.2f}),
où l'interaction T × sun est significative (p (T × sun)² = {m_sortie.pvalues['I(T_x_sun ** 2)']:.3f}).
Le modèle mixte par-km dilue T × sun à cause d'une confusion saisonnière avec `is_accompagne` —
voir la section Limites plus bas.*
""")

med_dist_s = df_act_filt["distance_km"].median()
med_elev_s = df_act_filt["elev_per_km"].median()
med_pace5_s = df_act_filt["pace_last_5_mean"].median()


def predict_pace_sortie(T, sun, is_acc=0, dist=med_dist_s,
                        elev=med_elev_s, pace5=med_pace5_s):
    """Pace prédite au niveau sortie (OLS H2 final)."""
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


T_min, T_max = -2, 32
T_grid = np.linspace(T_min, T_max, 100)
pace_ombre = [predict_pace_sortie(T, sun=0) for T in T_grid]
pace_soleil = [predict_pace_sortie(T, sun=50) for T in T_grid]

fig_meteo = go.Figure()
fig_meteo.add_trace(go.Scatter(
    x=df_act["weather_temperature"], y=df_act["pace_min_km"],
    mode="markers",
    marker=dict(size=8, color=df_act["sun_load"], colorscale="YlOrRd",
                showscale=True,
                colorbar=dict(title="Élévation<br>solaire (°)"),
                line=dict(width=0.5, color="rgba(255,255,255,0.3)")),
    name="Mes sorties",
    hovertemplate="T°: %{x:.1f}°C<br>Pace: %{y:.2f} min/km<extra></extra>",
))
fig_meteo.add_trace(go.Scatter(
    x=T_grid, y=pace_ombre, mode="lines",
    line=dict(color="#4A4E69", width=3, dash="dash"),
    name="À l'ombre (sun = 0°, nuit)",
    hovertemplate="T°: %{x:.1f}°C<br>Pace prédite: %{y:.2f} min/km<extra></extra>",
))
fig_meteo.add_trace(go.Scatter(
    x=T_grid, y=pace_soleil, mode="lines",
    line=dict(color=STRAVA_ORANGE, width=3),
    name="Plein soleil (sun = 50°, midi d'été)",
    hovertemplate="T°: %{x:.1f}°C<br>Pace prédite: %{y:.2f} min/km<extra></extra>",
))
fig_meteo.update_layout(
    plot_bgcolor=PLOT_BG, paper_bgcolor=PAPER_BG,
    font=dict(color="white"),
    xaxis=dict(gridcolor="#3D3D42", title="Température (°C)"),
    yaxis=dict(gridcolor="#3D3D42", title="Pace (min/km)", autorange="reversed"),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    height=500,
)
st.plotly_chart(fig_meteo, use_container_width=True)

# ── Simulateur ────────────────────────────────────────────────────────────────

st.markdown("### 🎛️ Simulateur : combien va me ralentir le soleil ?")
st.caption("Fais varier T° et ensoleillement pour voir la pace prédite à conditions médianes "
           "(distance, pente et forme physique = médianes, hors sortie accompagnée).")

sim_cols = st.columns([2, 2, 3])
with sim_cols[0]:
    sim_T = st.slider("Température (°C)", -2, 32, 15, 1)
with sim_cols[1]:
    sim_sun = st.slider("Élévation solaire (°)", 0, 60, 30, 5,
                        help="0° = soleil couché/nuit · 25° = soleil moyen · 55-60° = midi d'été")
with sim_cols[2]:
    pace_sim = predict_pace_sortie(sim_T, sim_sun)
    pace_min = int(pace_sim)
    pace_sec = int(round((pace_sim - pace_min) * 60))
    if pace_sec == 60:
        pace_min += 1
        pace_sec = 0
    pace_ref = predict_pace_sortie(15, 0)
    delta_s = (pace_sim - pace_ref) * 60
    st.metric("Pace prédite",
              f"{pace_min}:{pace_sec:02d} min/km",
              delta=f"{delta_s:+.0f} s/km vs 15°C ombre",
              delta_color="inverse")


# ── Section 3 : Course accompagnée ───────────────────────────────────────────

st.divider()
st.subheader("👥 Course accompagnée : la variable manquante")

n_accompagne = int(df_act["is_accompagne"].sum())
pace_solo = df_act.loc[df_act["is_accompagne"] == 0, "pace_min_km"]
pace_acc = df_act.loc[df_act["is_accompagne"] == 1, "pace_min_km"]
delta_mean = (pace_acc.mean() - pace_solo.mean()) * 60

acc_cols = st.columns(3)
acc_cols[0].metric("Sorties flaggées accompagnées", f"{n_accompagne}/{len(df_act)}")
acc_cols[1].metric("Pace moyenne : solo vs accompagnée",
                   f"{pace_solo.mean():.2f} → {pace_acc.mean():.2f} min/km")
acc_cols[2].metric("Ralentissement moyen", f"+{delta_mean:.0f} s/km",
                   help=f"Coef dans le modèle mixte : +{acc_sec_mixte:.0f} s/km (effet marginal, autres variables contrôlées)")

fig_acc = go.Figure()
fig_acc.add_trace(go.Box(y=pace_solo, name=f"Solo (n={len(pace_solo)})",
                         marker_color=STRAVA_BLUE, boxmean=True))
fig_acc.add_trace(go.Box(y=pace_acc, name=f"Accompagnée (n={len(pace_acc)})",
                         marker_color=STRAVA_ORANGE, boxmean=True))
fig_acc.update_layout(
    plot_bgcolor=PLOT_BG, paper_bgcolor=PAPER_BG, font=dict(color="white"),
    yaxis=dict(gridcolor="#3D3D42", title="Pace (min/km)", autorange="reversed"),
    height=400, showlegend=False,
    title=dict(text="Distribution des pace par groupe", font=dict(size=14)),
)
st.plotly_chart(fig_acc, use_container_width=True)


# ── Section 4 : Densité de reprise (nouveauté v3) ───────────────────────────

st.divider()
st.subheader("🔄 Densité de reprise : la régularité qui compte au niveau km")

st.markdown(f"""
Nouvelle feature ajoutée à la v3 : **`reprise_density`**, une moyenne exponentielle
(EWMA α=0.1, demi-vie ≈ 6.6 sorties) des `days_since_last`. Elle capture la régularité
de la pratique sur plusieurs sorties successives, là où `days_since_last` ne voit que
le gap isolé depuis la dernière sortie.

**Asymétrie de granularité à défendre honnêtement** :
- **Significative dans le modèle mixte par-km** : coef = +{coef_reprise*60:.1f} s/km par jour, p = {p_reprise:.3f}.
  Passer d'une pratique quotidienne (reprise ≈ 1 j) à épisodique (≈ 15 j) coûte ≈ {coef_reprise*60*14:.0f} s/km.
- **Non-significative en OLS par-sortie** (p ≈ 0.35) : la régularité joue sur la *variance intra-sortie*
  (que le mixte capture) plus que sur la pace moyenne par sortie (que l'OLS mesure).
""")

# Figure : distribution de reprise_density colorée par cluster (si dispo)
fig_rep = go.Figure()
fig_rep.add_trace(go.Histogram(
    x=df_act["reprise_density"].dropna(),
    nbinsx=30,
    marker=dict(color=STRAVA_ORANGE, line=dict(color="white", width=0.5)),
    name="Toutes sorties",
))
fig_rep.update_layout(
    plot_bgcolor=PLOT_BG, paper_bgcolor=PAPER_BG, font=dict(color="white"),
    xaxis=dict(gridcolor="#3D3D42", title="Densité de reprise (j, EWMA α=0.1 des days_since_last)"),
    yaxis=dict(gridcolor="#3D3D42", title="Nombre de sorties"),
    height=320, showlegend=False,
    title=dict(text="Distribution de ma densité de reprise", font=dict(size=14)),
)
st.plotly_chart(fig_rep, use_container_width=True)


# ── Section 5 : Negative split (modèle mixte) ────────────────────────────────

st.divider()
st.subheader("🏃‍♂️ Pattern de pacing : negative split")

coef_frac = full.fe_params["fraction_completed"]
p_frac = full.pvalues["fraction_completed"]
accel_sec = -coef_frac * 60

col_x, col_y = st.columns(2)
col_x.metric("Accélération du 1er au dernier km", f"{accel_sec:.1f} s/km",
             help="Effet marginal de fraction_completed (modèle mixte H3), conditions médianes")
col_y.metric("Significativité", f"p = {p_frac:.1e}")

med_T_km = dfm["weather_temperature"].median()
med_dist_km = dfm["dist_totale_km"].median()
med_pace5_km = dfm["pace_last_5_mean"].median()
med_grade_km = dfm["avg_grade_pct"].median()
med_T_x_sun_km = dfm["T_x_sun"].median()
med_reprise_km = dfm["reprise_density"].median()

frac_grid = np.linspace(0, 1, 50)
pred_frac = (pf["Intercept"]
             + pf["weather_temperature"] * med_T_km
             + pf["I(weather_temperature ** 2)"] * med_T_km**2
             + pf["dist_totale_km"] * med_dist_km
             + pf["pace_last_5_mean"] * med_pace5_km
             + pf["fraction_completed"] * frac_grid
             + pf["avg_grade_pct"] * med_grade_km
             + pf["T_x_sun"] * med_T_x_sun_km
             + pf["I(T_x_sun ** 2)"] * med_T_x_sun_km**2
             + pf["is_accompagne"] * 0
             + pf["reprise_density"] * med_reprise_km)

dfm_centered = dfm.copy()
dfm_centered["pace_centered"] = dfm_centered.groupby("activity_id")["pace_km"].transform(
    lambda x: x - x.mean())
offset = np.mean(pred_frac)

fig_split = go.Figure()
fig_split.add_trace(go.Scatter(
    x=dfm_centered["fraction_completed"],
    y=dfm_centered["pace_centered"] + offset,
    mode="markers",
    marker=dict(size=5, color="rgba(255,255,255,0.25)"),
    name="Observations (centrées par sortie)",
    hoverinfo="skip",
))
fig_split.add_trace(go.Scatter(
    x=frac_grid, y=pred_frac, mode="lines",
    line=dict(color=STRAVA_ORANGE, width=4),
    name=f"Effet marginal : -{accel_sec:.1f} s/km",
))
fig_split.update_layout(
    plot_bgcolor=PLOT_BG, paper_bgcolor=PAPER_BG, font=dict(color="white"),
    xaxis=dict(gridcolor="#3D3D42", title="Fraction de la sortie complétée", tickformat=",.0%"),
    yaxis=dict(gridcolor="#3D3D42", title="Pace (min/km)", autorange="reversed"),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    height=450,
)
st.plotly_chart(fig_split, use_container_width=True)

with st.expander("Interprétation"):
    st.markdown(f"""
    - J'accélère **systématiquement en fin de sortie** : -{accel_sec:.1f} s/km entre le premier km
      et le dernier (p = {p_frac:.1e}).
    - Pattern **negative split**, l'une des 5 stratégies génériques identifiées par Pryor et al. (2020).
    - Amplitude robuste au contrôle de T°, ensoleillement, distance, pente locale,
      forme physique récente, contexte social et régularité de pratique : **choix de pacing**, pas artefact.
    """)


# ── Section 6 : coefs ────────────────────────────────────────────────────────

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
    - **{pct_jour:.0f} % de forme du jour résiduelle** encore inexpliquée. Facteurs probables non mesurés :
      sommeil, nutrition, humeur, fatigue cumulée, HRV.
    - **{pct_bruit:.0f} % de bruit intra-sortie** = **plancher irréductible** sans data physiologique continue.
      Ajouté aux ~{pct_jour:.0f} % de "forme du jour", environ **{pct_jour+pct_bruit:.0f} % de la variance
      ne sera jamais explicable** avec les features de contexte accessibles.
    - **Asymétrie de granularité pour `reprise_density`** : significative ici dans le mixte (p ≈ 0.04),
      non-significative dans l'OLS par-sortie du nb 07 (p ≈ 0.35). Lecture : la régularité joue
      sur la variance intra-sortie, pas sur la pace moyenne par sortie.
    - **{n_accompagne} sorties flaggées accompagnées** sur {len(df_act)} : coefficient basé sur peu d'observations.
    - **{n_sans_desc} sorties sans description Strava** : non flaggables, biais de non-flaggage possible.
    - **Effet thermique brut non-significatif dans le mixte final** une fois `is_accompagne` ajouté :
      confusion saisonnière (sorties accompagnées concentrées en été chaud). La figure météo repose
      sur le modèle OLS par-sortie qui isole mieux l'effet.
    - **Typologie cluster v3** (page `8_Clusters`) : descriptivement riche mais ne gagne rien
      dans le mixte au-delà d'`is_accompagne` → résultat négatif honnête.
    - **FC exclue** du modèle principal (seulement sorties post-Garmin la fournissent).
    """)
