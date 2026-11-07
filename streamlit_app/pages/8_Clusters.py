"""
Page Clusters - typologie des sorties (projet TZ).

Affiche les 4 clusters identifiés par l'approche hybride (règle manuelle +
K-means) et leur interprétation. Les labels sont lus directement depuis
activities_enriched (colonnes cluster et cluster_name).

Permet à l'utilisateur de :
- voir la distribution et les tailles des clusters
- comprendre ce qui caractérise chaque cluster (heatmap z-scores)
- explorer les sorties de chaque cluster
- comprendre l'impact du cluster dans le modèle mixte TZ
"""
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv
from sqlalchemy import create_engine

from utils import format_pace, PAPER_BG, PLOT_BG, STRAVA_BLUE, STRAVA_ORANGE


# ── Chargement ────────────────────────────────────────────────────────────────

@st.cache_data(ttl=3600)
def load_enriched():
    url = os.environ["DATABASE_URL"].replace("postgres://", "postgresql://", 1)
    engine = create_engine(url, pool_pre_ping=True)
    return pd.read_sql("SELECT * FROM activities_enriched", engine)


df = load_enriched()

# Vérification que le clustering a été exécuté
if "cluster" not in df.columns:
    st.title("🎯 Types de sorties - Clustering")
    st.warning(
        "⚠️ La table `activities_enriched` ne contient pas encore de colonne `cluster`.\n\n"
        "**Action à faire** : lance le notebook `notebooks/10_clustering.ipynb` "
        "jusqu'à la cellule 11 (export) pour générer les labels de cluster en base, "
        "puis recharge cette page."
    )
    st.stop()

df_cl = df[df["cluster"].notna()].copy()
df_cl["cluster"] = df_cl["cluster"].astype(int)

if len(df_cl) == 0:
    st.error(
        "La colonne `cluster` existe mais aucune sortie n'a de label. "
        "Relance le notebook 10 jusqu'à la fin."
    )
    st.stop()


# ── En-tête ───────────────────────────────────────────────────────────────────

st.title("🎯 Types de sorties - Clustering")
st.caption("Typologie émergente des 124 sorties exploitables, approche hybride règle + K-means (projet TZ)")

n_total = len(df)
n_clustered = len(df_cl)
n_clusters = df_cl["cluster"].nunique()

# Palette fixe pour les 4 clusters (dans l'ordre 0, 1, 2, 3)
PALETTE = ["#E63946", "#F4A261", "#2A9D8F", "#4A4E69"]


# ── KPI header ────────────────────────────────────────────────────────────────

col1, col2, col3, col4 = st.columns(4)
col1.metric("Types de sorties identifiés", f"{n_clusters}")
col2.metric("Sorties classifiées", f"{n_clustered}/{n_total}",
            delta=f"{(n_total - n_clustered)} exclues",
            delta_color="off",
            help="Exclues par les filtres du notebook : distance < 1 km, > 30 km, ou pace_last_5 manquante")
col3.metric("ARI stabilité", "0.854",
            help="Adjusted Rand Index sur 50 bootstraps à 90 %. > 0.80 = très stable.")
col4.metric("Impact modèle mixte", "p < 0.001",
            delta="−25 % variance 'forme du jour'",
            delta_color="off",
            help="Test du rapport de vraisemblance du cluster dans le modèle mixte par-km. Réduction de la variance between résiduelle.")


# ── Section 1 : Distribution des clusters ─────────────────────────────────────

st.divider()
st.subheader("📊 Distribution et profil des 4 clusters")

summary = df_cl.groupby(["cluster", "cluster_name"]).agg(
    n=("id", "count"),
    pace_moy=("pace_min_km", "mean"),
    dist_moy=("distance_km", "mean"),
    elev_moy=("elev_per_km", "mean"),
    temp_moy=("weather_temperature", "mean"),
    sun_moy=("sun_load", "mean"),
).reset_index().sort_values("cluster")

# Graphique en barres horizontales (tailles)
fig_dist = go.Figure()
for _, row in summary.iterrows():
    cl = int(row["cluster"])
    fig_dist.add_trace(go.Bar(
        y=[row["cluster_name"]],
        x=[row["n"]],
        orientation="h",
        marker=dict(color=PALETTE[cl % len(PALETTE)]),
        text=f"n = {row['n']}",
        textposition="inside",
        textfont=dict(color="white", size=14),
        showlegend=False,
        hovertemplate=f"<b>{row['cluster_name']}</b><br>"
                      f"n = {row['n']}<br>"
                      f"pace moyenne = {row['pace_moy']:.2f} min/km<br>"
                      f"distance moyenne = {row['dist_moy']:.1f} km"
                      f"<extra></extra>",
    ))

fig_dist.update_layout(
    plot_bgcolor=PLOT_BG, paper_bgcolor=PAPER_BG,
    font=dict(color="white"),
    xaxis=dict(title="Nombre de sorties", gridcolor="#3D3D42"),
    yaxis=dict(showgrid=False, categoryorder="total ascending"),
    height=260, margin=dict(l=20, r=20, t=30, b=20),
    title=dict(text="Tailles des clusters", font=dict(size=14)),
)
st.plotly_chart(fig_dist, use_container_width=True)


# ── Section 2 : Caractérisation (heatmap z-scores) ────────────────────────────

st.divider()
st.subheader("🔍 Caractérisation des clusters (écarts à la moyenne globale)")

st.markdown("""
Chaque cellule montre l'écart du cluster à la moyenne globale, exprimé en nombre d'écarts-types.
**Rouge** = au-dessus de la moyenne, **bleu** = en-dessous.
Un cluster bien défini a plusieurs cellules fortement colorées.
""")

profile_cols = [
    "distance_km", "elev_per_km", "weather_temperature", "sun_load",
    "pace_last_5_mean", "pr_count", "days_since_last",
    "pace_min_km", "is_accompagne",
]
profile_mean = df_cl.groupby("cluster_name")[profile_cols].mean()
profile_z = (profile_mean - df_cl[profile_cols].mean()) / df_cl[profile_cols].std()

# On veut ordonner par cluster (0..3) ; pour ça on fait une correspondance name → cluster
name_order = df_cl.drop_duplicates("cluster").sort_values("cluster")["cluster_name"].tolist()
profile_z = profile_z.loc[name_order]

# Renommage colonnes pour lisibilité
rename_cols = {
    "distance_km": "Distance (km)",
    "elev_per_km": "D+/km (m)",
    "weather_temperature": "T° (°C)",
    "sun_load": "Ensoleillement (°)",
    "pace_last_5_mean": "Pace des 5 dernières",
    "pr_count": "PR obtenus",
    "days_since_last": "Jours depuis dernière",
    "pace_min_km": "Pace sortie",
    "is_accompagne": "Accompagnée",
}
profile_z_display = profile_z.rename(columns=rename_cols)

fig_heat = go.Figure(data=go.Heatmap(
    z=profile_z_display.values,
    x=profile_z_display.columns,
    y=profile_z_display.index,
    colorscale="RdBu_r",
    zmid=0,
    zmin=-2, zmax=3,
    text=profile_z_display.round(2).values,
    texttemplate="%{text}",
    textfont=dict(size=12),
    colorbar=dict(title="écart σ"),
    hovertemplate="<b>%{y}</b><br>%{x} : %{z:.2f} σ<extra></extra>",
))
fig_heat.update_layout(
    plot_bgcolor=PLOT_BG, paper_bgcolor=PAPER_BG,
    font=dict(color="white"),
    height=max(300, 60 * len(profile_z_display)),
    margin=dict(l=20, r=20, t=30, b=100),
    xaxis=dict(side="bottom", tickangle=-30),
)
st.plotly_chart(fig_heat, use_container_width=True)


# ── Section 3 : Interprétation ────────────────────────────────────────────────

st.divider()
st.subheader("💡 Interprétation des 4 clusters")

INTERPRETATIONS = {
    "Sortie accompagnée": {
        "emoji": "👥",
        "resume": "Sorties avec adaptation du rythme à un.e partenaire.",
        "detail": "Flag déterminé par règle métier (regex sur description Strava + exclusion vélo + pace ≥ 6 min/km). "
                  "Ces sorties sont en moyenne 1 à 1.5 min/km plus lentes que les autres, et réparties sur toute l'année.",
    },
    "Footing solo soirée": {
        "emoji": "🌙",
        "resume": "Footings du soir solo, à ton rythme, par temps chaud.",
        "detail": "Soleil couché (sun_load ≈ 4°), température élevée (≈ 20 °C), pace rapide (≈ 4.78 min/km). "
                  "Typique de tes sorties en semaine après le travail, printemps-été.",
    },
    "Sortie vallonnée": {
        "emoji": "⛰️",
        "resume": "Sorties avec dénivelé significatif, souvent par temps frais et ensoleillé.",
        "detail": "D+/km ≈ 10 m (près de 2× la moyenne), température fraîche (≈ 13 °C), soleil haut. "
                  "Inclut tes sorties avec montées, courses BDS, trails, parcours en forêt.",
    },
    "Longue avec PR": {
        "emoji": "🏆",
        "resume": "Sorties longues avec records personnels.",
        "detail": "Distance moyenne 8 km, pr_count ≈ 2 par sortie, pace relativement rapide. "
                  "Sorties où tu pousses sur un semi-marathon, un 10 km ou un run long en forme.",
    },
}

ncols = 2
cols = st.columns(ncols)
for i, name in enumerate(name_order):
    info = INTERPRETATIONS.get(name)
    if info is None:
        continue
    with cols[i % ncols].container(border=True):
        st.markdown(f"### {info['emoji']} {name}")
        n = int(summary.loc[summary["cluster_name"] == name, "n"].iloc[0])
        pace = float(summary.loc[summary["cluster_name"] == name, "pace_moy"].iloc[0])
        st.markdown(f"**{n} sorties** · pace moyenne **{format_pace(pace)}**")
        st.markdown(f"*{info['resume']}*")
        st.markdown(info["detail"])


# ── Section 4 : Exploration par cluster ───────────────────────────────────────

st.divider()
st.subheader("🔎 Explorer les sorties d'un cluster")

selected_name = st.selectbox(
    "Choisis un cluster à inspecter :",
    options=name_order,
    index=0,
)

mask = df_cl["cluster_name"] == selected_name
df_sel = df_cl[mask].copy()
st.caption(f"{len(df_sel)} sorties dans ce cluster")

# Tableau trié par date desc
cols_show = ["start_date_local", "name", "description",
             "distance_km", "pace_min_km", "elev_per_km",
             "weather_temperature", "sun_load"]
cols_show = [c for c in cols_show if c in df_sel.columns]
df_show = df_sel[cols_show].copy()
df_show["start_date_local"] = pd.to_datetime(df_show["start_date_local"]).dt.strftime("%Y-%m-%d")
df_show = df_show.sort_values("start_date_local", ascending=False).rename(columns={
    "start_date_local": "Date",
    "name": "Titre Strava",
    "description": "Description",
    "distance_km": "Distance (km)",
    "pace_min_km": "Pace (min/km)",
    "elev_per_km": "D+/km (m)",
    "weather_temperature": "T° (°C)",
    "sun_load": "Soleil (°)",
})
df_show["Distance (km)"] = df_show["Distance (km)"].round(2)
df_show["Pace (min/km)"] = df_show["Pace (min/km)"].round(2)
df_show["D+/km (m)"] = df_show["D+/km (m)"].round(1)
df_show["T° (°C)"] = df_show["T° (°C)"].round(1)
df_show["Soleil (°)"] = df_show["Soleil (°)"].round(0)

st.dataframe(df_show, use_container_width=True, hide_index=True)


# ── Section 5 : Distribution pace par cluster ─────────────────────────────────

st.divider()
st.subheader("🏃 Pace par cluster")

fig_box = go.Figure()
for i, name in enumerate(name_order):
    subset = df_cl.loc[df_cl["cluster_name"] == name, "pace_min_km"]
    fig_box.add_trace(go.Box(
        y=subset, name=name,
        marker_color=PALETTE[i % len(PALETTE)],
        boxmean=True,
    ))
fig_box.update_layout(
    plot_bgcolor=PLOT_BG, paper_bgcolor=PAPER_BG,
    font=dict(color="white"),
    yaxis=dict(gridcolor="#3D3D42", title="Pace (min/km)", autorange="reversed"),
    height=400, showlegend=False,
    title=dict(text="Distribution de pace par cluster", font=dict(size=14)),
)
st.plotly_chart(fig_box, use_container_width=True)


# ── Section 6 : Méthodologie ──────────────────────────────────────────────────

st.divider()
with st.expander("ℹ️ Méthodologie du clustering", expanded=False):
    st.markdown("""
    **Approche hybride règle + K-means (combo A+D), validée après exploration de 5 variantes concurrentes (voir `notebooks/debug.ipynb`).**

    ### Étape 1 — Règle métier
    Les sorties avec `is_accompagne = 1` (règle hybride regex sur description Strava +
    exclusion `au vélo` / `cycliste` + seuil pace ≥ 6 min/km) sont forcées dans le
    cluster 0. Pas de machine learning ici, juste une règle claire et reproductible.

    ### Étape 2 — K-means (K = 3) sur les sorties solo
    Les 111 sorties solo sont partitionnées via K-means sur un pool de **7 features
    de contexte pur** (standardisées) :
    - `log(distance)`, `sqrt(elev/km)`, `weather_temperature`, `sun_load`
    - `pace_last_5_mean`, `pr_count ≥ 1` (binaire), `log(days_since_last)`

    **Choix méthodologiques importants** :
    - `pace_min_km` **exclue du pool** → évite la fuite dans le modèle mixte qui
      prédit justement pace. Cluster utilisable comme feature prédictive sans biais.
    - `is_accompagne` **exclue du pool** → cette variable binaire sparse domine
      sinon la standardisation et force un cluster trivial. Elle est déjà traitée
      à l'étape 1.

    ### Validation
    - **ARI 0.854** sur 50 bootstraps à 90 % (> 0.80 = très stable)
    - **Impact modèle mixte par-km** : LRT p = 0.0005, réduction de 25 % de la
      variance between résiduelle ("forme du jour non observée")

    ### Trade-off assumé
    Les métriques Silhouette (0.19) et Davies-Bouldin (1.83) ne sont pas optimales
    sur K=3 pour les solo (préférées K=5+), mais le choix K=3 garantit
    l'interprétabilité et la stabilité. Documenté en soutenance.
    """)
