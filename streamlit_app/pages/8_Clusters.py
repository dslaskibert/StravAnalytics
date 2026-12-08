"""
Page Clusters - typologie v3 des sorties (projet TZ).

Affiche les 5 clusters de la typologie v3 (1 règle accompagnée + 4 Ward k=4
sur pool 7 features de contexte pur, dont reprise_density). Les labels sont
lus depuis activities_enriched (colonnes cluster + cluster_name).

Résultat honnête à documenter : typologie descriptivement riche mais
n'améliore pas le pouvoir prédictif du modèle mixte au-delà du binaire
accompagnée/solo (les 4 coefs clusters solo sont quasi identiques).
À garder comme outil de narration, pas comme feature prédictive.
"""
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv
from sqlalchemy import create_engine

from utils import format_pace, PAPER_BG, PLOT_BG

load_dotenv()


# ── Chargement ────────────────────────────────────────────────────────────────

@st.cache_data(ttl=3600)
def load_enriched():
    url = os.environ["DATABASE_URL"].replace("postgres://", "postgresql://", 1)
    engine = create_engine(url, pool_pre_ping=True)
    return pd.read_sql("SELECT * FROM activities_enriched", engine)


df = load_enriched()

if "cluster" not in df.columns:
    st.title("🎯 Types de sorties — Clustering v3")
    st.warning(
        "⚠️ La table `activities_enriched` ne contient pas de colonne `cluster`.\n\n"
        "**Action** : lance `python src/16_cluster.py` puis `python src/16c_rename.py` "
        "pour générer les labels de la typologie v3 en base, puis recharge cette page."
    )
    st.stop()

df_cl = df[df["cluster"].notna()].copy()
df_cl["cluster"] = df_cl["cluster"].astype(int)

if len(df_cl) == 0:
    st.error(
        "La colonne `cluster` existe mais aucune sortie n'a de label. "
        "Relance `python src/16_cluster.py` puis `python src/16c_rename.py`."
    )
    st.stop()

# Alias reprise_density pour la heatmap z-scores
if "reprise_density" not in df_cl.columns and "ewma_dsl_a01" in df_cl.columns:
    df_cl["reprise_density"] = df_cl["ewma_dsl_a01"]


# ── En-tête ───────────────────────────────────────────────────────────────────

st.title("🎯 Types de sorties — Typologie v3")
st.caption(
    f"Typologie émergente de mes {len(df_cl)} sorties exploitables. "
    "Ward k=4 sur pool 7 features de contexte pur (dont `reprise_density`), "
    "+ règle métier pour les sorties accompagnées. Projet TZ."
)

n_total = len(df)
n_clustered = len(df_cl)
n_clusters = df_cl["cluster"].nunique()

# Palette fixe pour 5 clusters (0 accompagnée puis 2,3,4,5 solo)
PALETTE_BY_ID = {
    0: "#E63946",  # accompagnée — rouge
    2: "#F4A261",  # reprise — orange
    3: "#E9C46A",  # footing estival — jaune
    4: "#2A9D8F",  # longue diurne — vert
    5: "#4A4E69",  # vallonnée — gris-bleu
}


# ── KPI header ────────────────────────────────────────────────────────────────

col1, col2, col3, col4 = st.columns(4)
col1.metric("Régimes identifiés", f"{n_clusters}")
col2.metric("Sorties classifiées", f"{n_clustered}/{n_total}",
            delta=f"{(n_total - n_clustered)} exclues",
            delta_color="off",
            help="Exclues par les filtres : distance < 1 km ou > 30 km, pace_last_5 manquante, ou reprise_density manquante (premières sorties).")
col3.metric("Bootstrap ARI (Ward k=4)", "0.43",
            help="Stabilité modérée du clustering au bootstrap. Trade-off assumé : k=4 est plus interprétable que k=3 (ARI 0.96) mais moins stable — cohérent avec le fait que la typologie n'apporte pas au modèle prédictif au-delà du binaire accompagnée/solo.")
col4.metric("Impact modèle mixte",
            "descriptif",
            delta="n'améliore pas vs is_accompagne",
            delta_color="off",
            help="Testée comme feature du mixte par-km (H4 du nb 08) : les 4 coefs clusters solo sont quasi identiques (-1.30 à -1.45 min/km) → la typologie ne différencie pas les régimes solo au-delà du binaire accompagnée/solo. À garder comme outil descriptif, pas prédictif. Résultat négatif honnête.")


# ── Section 1 : Distribution ──────────────────────────────────────────────────

st.divider()
st.subheader("📊 Distribution et profil des 5 régimes")

summary = df_cl.groupby(["cluster", "cluster_name"]).agg(
    n=("id", "count"),
    pace_moy=("pace_min_km", "mean"),
    dist_moy=("distance_km", "mean"),
    elev_moy=("elev_per_km", "mean"),
    temp_moy=("weather_temperature", "mean"),
    sun_moy=("sun_load", "mean"),
    reprise_moy=("reprise_density", "mean") if "reprise_density" in df_cl.columns
               else ("pace_min_km", "mean"),
).reset_index().sort_values("cluster")

fig_dist = go.Figure()
for _, row in summary.iterrows():
    cl = int(row["cluster"])
    fig_dist.add_trace(go.Bar(
        y=[row["cluster_name"]], x=[row["n"]], orientation="h",
        marker=dict(color=PALETTE_BY_ID.get(cl, "#888")),
        text=f"n = {row['n']}", textposition="inside",
        textfont=dict(color="white", size=14), showlegend=False,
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
    height=300, margin=dict(l=20, r=20, t=30, b=20),
    title=dict(text="Tailles des 5 régimes", font=dict(size=14)),
)
st.plotly_chart(fig_dist, use_container_width=True)


# ── Section 2 : Heatmap z-scores ──────────────────────────────────────────────

st.divider()
st.subheader("🔍 Caractérisation (écarts à la moyenne globale)")

st.markdown("""
Chaque cellule montre l'écart du régime à la moyenne globale, exprimé en nombre d'écarts-types.
**Rouge** = au-dessus de la moyenne, **bleu** = en-dessous.
Un régime bien défini a plusieurs cellules fortement colorées.
""")

profile_cols = [
    "distance_km", "elev_per_km", "weather_temperature", "sun_load",
    "pace_last_5_mean", "days_since_last", "reprise_density",
    "pace_min_km", "is_accompagne",
]
profile_cols = [c for c in profile_cols if c in df_cl.columns]
profile_mean = df_cl.groupby("cluster_name")[profile_cols].mean()
profile_z = (profile_mean - df_cl[profile_cols].mean()) / df_cl[profile_cols].std()

name_order = df_cl.drop_duplicates("cluster").sort_values("cluster")["cluster_name"].tolist()
profile_z = profile_z.loc[name_order]

rename_cols = {
    "distance_km": "Distance (km)",
    "elev_per_km": "D+/km (m)",
    "weather_temperature": "T° (°C)",
    "sun_load": "Ensoleillement (°)",
    "pace_last_5_mean": "Pace des 5 dernières",
    "days_since_last": "Jours depuis dernière",
    "reprise_density": "Densité de reprise",
    "pace_min_km": "Pace sortie",
    "is_accompagne": "Accompagnée",
}
profile_z_display = profile_z.rename(columns=rename_cols)

fig_heat = go.Figure(data=go.Heatmap(
    z=profile_z_display.values,
    x=profile_z_display.columns,
    y=profile_z_display.index,
    colorscale="RdBu_r", zmid=0, zmin=-2, zmax=3,
    text=profile_z_display.round(2).values,
    texttemplate="%{text}", textfont=dict(size=12),
    colorbar=dict(title="écart σ"),
    hovertemplate="<b>%{y}</b><br>%{x} : %{z:.2f} σ<extra></extra>",
))
fig_heat.update_layout(
    plot_bgcolor=PLOT_BG, paper_bgcolor=PAPER_BG,
    font=dict(color="white"),
    height=max(320, 55 * len(profile_z_display)),
    margin=dict(l=20, r=20, t=30, b=100),
    xaxis=dict(side="bottom", tickangle=-30),
)
st.plotly_chart(fig_heat, use_container_width=True)


# ── Section 3 : Interprétation ────────────────────────────────────────────────

st.divider()
st.subheader("💡 Interprétation des 5 régimes")

INTERPRETATIONS = {
    "Sortie accompagnée": {
        "emoji": "👥",
        "resume": "Sorties avec adaptation du rythme à un.e partenaire.",
        "detail": "Flag déterminé par règle métier (regex sur description Strava + exclusion vélo + pace ≥ 6 min/km). "
                  "En moyenne 1 à 1.5 min/km plus lentes que les sorties solo, réparties sur toute l'année. "
                  "Capté dans le modèle mixte par le coef `is_accompagne` (+1.35 min/km, p<10⁻¹³).",
    },
    "Reprise après pause": {
        "emoji": "🔄",
        "resume": "Sorties qui suivent une période d'inactivité relative.",
        "detail": "`reprise_density` élevé (ewma des days_since_last), repos moyen ≈ 18 j. "
                  "La feature capture la régularité sur plusieurs sorties successives, "
                  "pas juste le gap isolé. Cluster entièrement porté par cette nouvelle variable.",
    },
    "Footing estival modéré": {
        "emoji": "☀️",
        "resume": "Sorties en période chaude, dans un contexte de forme moyenne.",
        "detail": "T° élevée (≈ 20 °C), pace des 5 dernières elle-même lente, distance modérée. "
                  "Pas une signature franche sur une seule variable — plutôt le régime typique "
                  "des sorties d'été quand la forme n'est pas au pic.",
    },
    "Longue diurne en forme": {
        "emoji": "🏃‍♂️",
        "resume": "Sorties longues, en bonne forme, de jour.",
        "detail": "Distance > 7 km, pace des 5 dernières rapide, ensoleillement positif. "
                  "Le régime 'standard quand ça tourne bien' : sorties semi-dominicales, "
                  "runs longs ou tempo.",
    },
    "Vallonnée fraîche": {
        "emoji": "⛰️",
        "resume": "Sorties courtes à forte composante dénivelé, par temps frais.",
        "detail": "D+/km ≈ 2× la moyenne, température basse (≈ 12 °C), distance courte. "
                  "Inclut parcours en forêt, courses BDS, sorties trail hors période estivale.",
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
st.subheader("🔎 Explorer les sorties d'un régime")

selected_name = st.selectbox("Choisis un régime à inspecter :",
                             options=name_order, index=0)

df_sel = df_cl[df_cl["cluster_name"] == selected_name].copy()
st.caption(f"{len(df_sel)} sorties dans ce régime")

cols_show = ["start_date_local", "name", "description",
             "distance_km", "pace_min_km", "elev_per_km",
             "weather_temperature", "sun_load", "reprise_density"]
cols_show = [c for c in cols_show if c in df_sel.columns]
df_show = df_sel[cols_show].copy()
df_show["start_date_local"] = pd.to_datetime(df_show["start_date_local"]).dt.strftime("%Y-%m-%d")
df_show = df_show.sort_values("start_date_local", ascending=False).rename(columns={
    "start_date_local": "Date", "name": "Titre Strava",
    "description": "Description", "distance_km": "Distance (km)",
    "pace_min_km": "Pace (min/km)", "elev_per_km": "D+/km (m)",
    "weather_temperature": "T° (°C)", "sun_load": "Soleil (°)",
    "reprise_density": "Densité reprise (j)",
})
for col, dec in [("Distance (km)", 2), ("Pace (min/km)", 2),
                 ("D+/km (m)", 1), ("T° (°C)", 1),
                 ("Soleil (°)", 0), ("Densité reprise (j)", 1)]:
    if col in df_show.columns:
        df_show[col] = df_show[col].round(dec)

st.dataframe(df_show, use_container_width=True, hide_index=True)


# ── Section 5 : Boxplot pace par cluster ──────────────────────────────────────

st.divider()
st.subheader("🏃 Pace par régime")

fig_box = go.Figure()
for name in name_order:
    cl_id = int(df_cl.loc[df_cl["cluster_name"] == name, "cluster"].iloc[0])
    subset = df_cl.loc[df_cl["cluster_name"] == name, "pace_min_km"]
    fig_box.add_trace(go.Box(
        y=subset, name=name,
        marker_color=PALETTE_BY_ID.get(cl_id, "#888"),
        boxmean=True,
    ))
fig_box.update_layout(
    plot_bgcolor=PLOT_BG, paper_bgcolor=PAPER_BG,
    font=dict(color="white"),
    yaxis=dict(gridcolor="#3D3D42", title="Pace (min/km)", autorange="reversed"),
    height=400, showlegend=False,
    title=dict(text="Distribution de pace par régime", font=dict(size=14)),
)
st.plotly_chart(fig_box, use_container_width=True)


# ── Section 6 : Méthodologie et résultat négatif honnête ──────────────────────

st.divider()
with st.expander("ℹ️ Méthodologie du clustering v3", expanded=False):
    st.markdown("""
    **Approche hybride règle + Ward k=4 (typologie v3), validée après exploration
    de plusieurs variantes (voir `notebooks/15_linkages.py` et `notebooks/16_cluster.py`).**

    ### Étape 1 — Règle métier
    Les sorties avec `is_accompagne = 1` (règle hybride regex + exclusion vélo +
    seuil pace ≥ 6 min/km) sont forcées dans le cluster 0.

    ### Étape 2 — Ward k=4 sur les sorties solo
    Les sorties solo sont partitionnées via clustering hiérarchique **critère Ward**
    sur un pool de **7 features de contexte pur** (standardisées) :
    - `log(distance_km)`, `sqrt(elev_per_km)`, `weather_temperature`, `sun_load`
    - `pace_last_5_mean`, `log(days_since_last)`, **`reprise_density`** (EWMA α=0.1)

    **Choix méthodologiques importants** :
    - `pace_min_km` **exclue du pool** → évite la fuite dans le modèle mixte.
    - `is_accompagne` **exclue du pool** → variable binaire sparse, déjà traitée à l'étape 1.
    - `pr_count` **exclue** → résultat de la sortie, pas un contexte (méthodo pure).
    - `reprise_density` **ajoutée au pool v3** (nouveauté) → permet au cluster "Reprise après pause" d'émerger.

    ### Comparaison des linkages (nb 15)
    - **Single** chaîne (113-2-1), inutilisable — effet classique sur continuum.
    - **Average & Complete** (ARI 0.88 entre eux) : logique outliers (1 gros cluster standard + 2-3 petits).
    - **Ward** : partition exploitable pour une narration, cophénétique plus basse (0.457) car optimise la variance intra plutôt que la préservation des distances.

    ### Validation
    - **Bootstrap ARI 0.43** sur 100 bootstraps à 90 % (vs 0.96 à k=3 en v2).
      Stabilité modérée assumée : k=4 est **plus interprétable** mais **moins reproductible exactement**.

    ### Résultat négatif honnête
    La typologie, testée comme feature catégorielle dans le modèle mixte (H4 du nb 08),
    **n'améliore pas** le pouvoir prédictif au-delà du binaire `is_accompagne` :
    - Les 4 coefs clusters solo sont quasi identiques (-1.30 à -1.45 min/km vs référence accompagnée).
    - σ_between du mixte : 19.3 s/km avec H3 (reprise + is_accompagne) vs 19.7 s/km avec H4 (cluster seul).

    **Conclusion** : la typologie reste utile **descriptivement** (comprendre et communiquer
    les régimes de sortie) mais **pas prédictivement**. C'est un résultat à défendre
    honnêtement, pas à cacher. Cohérent avec le bootstrap ARI qui chute : si la partition
    était très porteuse d'info prédictive, elle serait aussi plus stable.
    """)
