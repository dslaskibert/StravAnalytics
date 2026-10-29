"""
Page Analyse - résultats scientifiques du TZ.

Deux modèles ajustés en live :
  - Modèle mixte par-km : décomposition de variance (4 blocs) + negative split
  - Modèle OLS par-sortie : effet marginal T × sun + simulateur interactif
    (le mixte dilue l'effet T × sun à cause de la confusion saisonnière avec
     is_accompagne ; le par-sortie le montre plus clairement)

Les features dérivées (sun_load, T_x_sun, is_accompagne) sont déjà en base
depuis `src/enrich_features.py` → lecture directe, pas de recalcul ici.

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
    return df_act, df_km


@st.cache_data(ttl=3600)
def fit_models(df_km_raw, df_act_raw):
    """Modèle mixte par-km (pour décomposition et negative split)
       + modèle OLS par-sortie (pour figure météo + simulateur).
    Les features sun_load, T_x_sun, is_accompagne sont déjà en base."""

    # ── Merge km × sortie pour le mixte
    act_cols = ["id", "distance_km", "weather_temperature", "weather_humidity",
                "elev_per_km", "pace_last_5_mean", "pace_min_km", "start_date_local",
                "sun_load", "T_x_sun", "is_accompagne"]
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
    )
    dfm = df[mask].copy()
    counts = dfm.groupby("activity_id")["km_index"].transform("count")
    dfm = dfm[counts >= 3]

    # ── Modèle null mixte pour décomposition initiale
    null_model = smf.mixedlm("pace_km ~ 1", data=dfm,
                              groups=dfm["activity_id"]).fit(method="lbfgs")
    var_between_null = float(null_model.cov_re.iloc[0, 0])
    var_within_null = float(null_model.scale)

    # ── Modèle mixte complet
    formula_mixte = ("pace_km ~ weather_temperature + I(weather_temperature**2) "
                     "+ dist_totale_km + pace_last_5_mean "
                     "+ fraction_completed + avg_grade_pct "
                     "+ T_x_sun + I(T_x_sun**2) + is_accompagne")
    full = smf.mixedlm(formula_mixte, data=dfm, groups=dfm["activity_id"])\
        .fit(method=["bfgs", "powell", "cg"])
    var_between_full = float(full.cov_re.iloc[0, 0])
    var_within_full = float(full.scale)

    # ── Modèle OLS par-sortie (pour figure météo + simulateur)
    df_act_filt = df_act_raw[(df_act_raw["distance_km"] >= 1) & (df_act_raw["distance_km"] < 30)].copy()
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

st.title("📊 Analyse - Qu'est-ce qui explique ma pace ?")
st.caption("Résultats des modèles statistiques sur mes sorties running (projet TZ)")

df_act, df_km = load_enriched()

with st.spinner("Ajustement des modèles…"):
    res = fit_models(df_km, df_act)

dfm = res["dfm"]
df_act_filt = res["df_act_filt"]
full = res["full_model"]            # mixte
m_sortie = res["model_sortie"]      # par-sortie
pf = full.fe_params                 # coefs mixte
ps = m_sortie.params                # coefs par-sortie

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

# ── Hero : 4 KPI ─────────────────────────────────────────────────────────────
st.subheader("Décomposition de la variance de ma pace instantanée (modèle mixte par-km)")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Expliqué par les features", f"{pct_feat:.0f} %",
            help="T°, forme, distance, D+/km, position dans la sortie, pente, ensoleillement, flag accompagnée")
col2.metric("Forme du jour (résiduelle)", f"{pct_jour:.0f} %",
            help="Variabilité jour à jour non expliquée par les variables mesurées")
col3.metric("Bruit intra-sortie", f"{pct_bruit:.0f} %",
            help="Variation km à km au sein d'une même sortie")
col4.metric("Impact course accompagnée", f"+{acc_sec_mixte:.0f} s/km",
            help="Coef du flag is_accompagne dans le modèle mixte")

st.caption(f"σ total de la pace instantanée : **{sigma_total_s:.1f} s/km** · "
           f"basée sur {len(dfm)} km dans {dfm['activity_id'].nunique()} sorties")

# ── Section 1 : barres empilées ──────────────────────────────────────────────
st.divider()
st.subheader("Les quatre composantes de ma variance")

parts = [
    ("Features - contexte sortie", pct_feat_sortie, STRAVA_ORANGE),
    ("Features - avancement intra-sortie", pct_feat_km, STRAVA_BLUE),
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
    - **Features contexte sortie** ({pct_feat_sortie:.1f} %) : T°, ensoleillement, flag course accompagnée, distance, forme physique récente.
    - **Features avancement** ({pct_feat_km:.1f} %) : fraction complétée (negative split) et pente locale.
    - **Forme du jour résiduelle** ({pct_jour:.1f} %) : variabilité entre sorties encore non expliquée.
      Facteurs non capturés : sommeil, nutrition, humeur, fatigue cumulée.
    - **Bruit intra-sortie** ({pct_bruit:.1f} %) : micro-variations km à km (feux, pauses, fractionnés informels).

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

*Cette figure et le simulateur sont basés sur le modèle par-sortie (R²_adj = {m_sortie.rsquared_adj:.2f}),
où l'interaction T × sun est significative (p (T × sun)² = {m_sortie.pvalues['I(T_x_sun ** 2)']:.3f}).
Le modèle mixte par-km la dilue à cause d'une confusion saisonnière avec le flag accompagnée —
voir plus bas dans la section Limites.*
""")

med_dist_s = df_act_filt["distance_km"].median()
med_elev_s = df_act_filt["elev_per_km"].median()
med_pace5_s = df_act_filt["pace_last_5_mean"].median()


def predict_pace_sortie(T, sun, is_acc=0, dist=med_dist_s,
                        elev=med_elev_s, pace5=med_pace5_s):
    """Pace prédite au niveau sortie (modèle OLS par-sortie)."""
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
    x=df_act["weather_temperature"],
    y=df_act["pace_min_km"],
    mode="markers",
    marker=dict(
        size=8,
        color=df_act["sun_load"],
        colorscale="YlOrRd",
        showscale=True,
        colorbar=dict(title="Élévation<br>solaire (°)"),
        line=dict(width=0.5, color="rgba(255,255,255,0.3)"),
    ),
    name="Mes sorties",
    hovertemplate="T°: %{x:.1f}°C<br>Pace: %{y:.2f} min/km<extra></extra>",
))

fig_meteo.add_trace(go.Scatter(
    x=T_grid, y=pace_ombre,
    mode="lines",
    line=dict(color="#4A4E69", width=3, dash="dash"),
    name="À l'ombre (sun = 0°, nuit)",
    hovertemplate="T°: %{x:.1f}°C<br>Pace prédite: %{y:.2f} min/km<extra></extra>",
))

fig_meteo.add_trace(go.Scatter(
    x=T_grid, y=pace_soleil,
    mode="lines",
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

# ── Simulateur interactif ────────────────────────────────────────────────────
st.markdown("### 🎛️ Simulateur : combien va me ralentir le soleil ?")
st.caption("Fais varier température et ensoleillement pour voir la pace prédite à conditions médianes "
           "(distance, pente et forme physique = médianes de mes sorties, hors sortie accompagnée).")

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

    st.metric(
        "Pace prédite",
        f"{pace_min}:{pace_sec:02d} min/km",
        delta=f"{delta_s:+.0f} s/km vs 15°C ombre",
        delta_color="inverse",
    )

with st.expander("Interprétation"):
    st.markdown(f"""
    - À **T° égale**, l'écart entre les deux courbes (ombre vs plein soleil)
      donne l'effet d'exposition. L'écart grandit avec la T°.
    - La figure et le simulateur reposent sur le **modèle par-sortie** (R²_adj = {m_sortie.rsquared_adj:.2f}),
      qui isole l'effet T × sun sans la structure hiérarchique.
    - Dans le **modèle mixte par-km** (section Coefficients plus bas),
      les coefs T × sun deviennent non-significatifs car les sorties accompagnées
      étaient concentrées en été chaud → **confusion saisonnière entre contexte social et météo**.
      Résultat honnête à documenter, pas à cacher.
    """)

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
fig_acc.add_trace(go.Box(
    y=pace_solo, name=f"Solo (n={len(pace_solo)})",
    marker_color=STRAVA_BLUE, boxmean=True,
))
fig_acc.add_trace(go.Box(
    y=pace_acc, name=f"Accompagnée (n={len(pace_acc)})",
    marker_color=STRAVA_ORANGE, boxmean=True,
))
fig_acc.update_layout(
    plot_bgcolor=PLOT_BG, paper_bgcolor=PAPER_BG,
    font=dict(color="white"),
    yaxis=dict(gridcolor="#3D3D42", title="Pace (min/km)", autorange="reversed"),
    height=400, showlegend=False,
    title=dict(text="Distribution des pace par groupe", font=dict(size=14)),
)
st.plotly_chart(fig_acc, use_container_width=True)

st.markdown("**Les sorties flaggées comme accompagnées :**")
cols_show = ["start_date_local", "name", "description", "distance_km", "pace_min_km"]
cols_show = [c for c in cols_show if c in df_act.columns]
df_show = df_act[df_act["is_accompagne"] == 1][cols_show].copy()
df_show["start_date_local"] = pd.to_datetime(df_show["start_date_local"]).dt.strftime("%Y-%m-%d")
df_show = df_show.rename(columns={
    "start_date_local": "Date", "name": "Titre Strava",
    "description": "Description", "distance_km": "Distance (km)",
    "pace_min_km": "Pace (min/km)",
})
df_show["Distance (km)"] = df_show["Distance (km)"].round(2)
df_show["Pace (min/km)"] = df_show["Pace (min/km)"].round(2)
st.dataframe(df_show, use_container_width=True, hide_index=True)

with st.expander("Règle de détection (voir `src/enrich_features.py`)"):
    st.markdown("""
    Règle hybride à 3 conditions, appliquée automatiquement sur chaque sortie
    lors de l'étape d'enrichissement du pipeline (`enrich_features.py`) :

    1. **Indicateur dans la description Strava** : regex sur mots-clés
       (`avec X`, `parents`, prénoms famille/proches, `#LanaRun`, `LanaRun#N`, etc.)
    2. **Pas d'exclusion explicite** : filtre les cas "accompagnateur à vélo"
       (`au vélo`, `cycliste`, `vtt`)
    3. **Pace réellement lente** : seuil absolu `pace ≥ 6 min/km`.
       Permet de rattraper les cas où le partenaire tient le rythme solo (frère qui a progressé, par ex.).

    Approche méthodologiquement supérieure à l'annotation manuelle pure :
    reproductible, automatisable sur futures sorties, et validable par inspection des cas limites.
    """)

# ── Section 4 : Negative split (modèle mixte) ────────────────────────────────
st.divider()
st.subheader("🏃‍♂️ Pattern de pacing : negative split")

coef_frac = full.fe_params["fraction_completed"]
p_frac = full.pvalues["fraction_completed"]
accel_sec = -coef_frac * 60

col_x, col_y = st.columns(2)
col_x.metric("Accélération du 1er au dernier km", f"{accel_sec:.1f} s/km",
             help="Effet marginal de fraction_completed (modèle mixte), conditions médianes")
col_y.metric("Significativité", f"p = {p_frac:.1e}")

# Médianes au niveau km pour la figure negative split (modèle mixte)
med_T_km = dfm["weather_temperature"].median()
med_dist_km = dfm["dist_totale_km"].median()
med_pace5_km = dfm["pace_last_5_mean"].median()
med_grade_km = dfm["avg_grade_pct"].median()
med_T_x_sun_km = dfm["T_x_sun"].median()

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
             + pf["is_accompagne"] * 0)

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
    x=frac_grid, y=pred_frac,
    mode="lines",
    line=dict(color=STRAVA_ORANGE, width=4),
    name=f"Effet marginal : -{accel_sec:.1f} s/km",
))
fig_split.update_layout(
    plot_bgcolor=PLOT_BG, paper_bgcolor=PAPER_BG,
    font=dict(color="white"),
    xaxis=dict(gridcolor="#3D3D42", title="Fraction de la sortie complétée", tickformat=",.0%"),
    yaxis=dict(gridcolor="#3D3D42", title="Pace (min/km)", autorange="reversed"),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    height=450,
)
st.plotly_chart(fig_split, use_container_width=True)

with st.expander("Interprétation"):
    st.markdown(f"""
    - J'accélère **systématiquement en fin de sortie** : -{accel_sec:.1f} s/km entre le premier km et le dernier (p = {p_frac:.1e}).
    - Pattern **negative split**, l'une des 5 stratégies génériques identifiées par Pryor et al. (2020).
    - L'amplitude est robuste au contrôle de la T°, de l'ensoleillement, de la distance, de la pente locale,
      de la forme physique récente et du contexte social : c'est bien un **choix de pacing**, pas un artefact.
    """)

# ── Section 5 : coefs ───────────────────────────────────────────────────────
st.divider()
st.subheader("📐 Coefficients du modèle mixte final")

coef_df = pd.DataFrame({
    "Coefficient": full.fe_params.round(4),
    "Erreur std": full.bse_fe.round(4),
    "z": (full.fe_params / full.bse_fe).round(2),
    "p-value": full.pvalues.loc[full.fe_params.index].round(4),
})
coef_df.index.name = "Variable"
st.dataframe(coef_df, use_container_width=True)

st.caption(f"Modèle mixte : `pace_km ~ T + T² + dist_totale + pace_last_5 + fraction_completed "
           f"+ avg_grade + T × sun + (T × sun)² + is_accompagne + (1 | activity_id)` · "
           f"n = {int(full.nobs)} km, {dfm['activity_id'].nunique()} sorties")

# ── Caveat ──────────────────────────────────────────────────────────────────
st.divider()
with st.container(border=True):
    n_sans_desc = (df_act["description"].isna() | (df_act["description"].astype(str).str.strip() == "")).sum()
    st.markdown(f"""
    **Limites de l'analyse**
    - **{pct_jour:.0f} % de forme du jour résiduelle** encore inexpliquée. Facteurs probables non mesurés :
      sommeil, nutrition, humeur, fatigue cumulée.
    - **{n_accompagne} sorties flaggées accompagnées** sur {len(df_act)} : le coefficient est basé sur un petit nombre d'observations positives.
    - **{n_sans_desc} sorties sans description Strava** :
      elles ne peuvent pas être flaggées, qu'elles aient été accompagnées ou non. Biais potentiel.
    - **Effet thermique brut non significatif** dans le modèle mixte final une fois `is_accompagne` ajouté : confusion saisonnière
      (les sorties accompagnées étaient concentrées en été chaud). La figure météo repose sur le modèle par-sortie qui isole mieux l'effet.
    - **FC exclue** du modèle principal (seulement les sorties post-Garmin l'ont). À réintégrer sur sous-échantillon.
    - La question TZ officielle porte sur l'allure *instantanée* : le modèle par-km en est l'approximation la plus fine
      permise par la data (après le point par point, trop autocorrélé).
    """)