"""Exploration : volumes, habitudes, distance, relief et météo."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils import (BLEU, COULEURS_TYPE, STRAVA_ORANGE, afficher, axe_allure, format_pace,
                   load_km, load_sorties, nb, style)

JOURS = ["Lundi", "Mardi", "Mercredi", "Jeudi", "Vendredi", "Samedi", "Dimanche"]

toutes = load_sorties()

st.title("Exploration")

c1, c2 = st.columns([1, 2])
type_choisi = c1.segmented_control(
    "Type de sortie", ["Toutes", "Solo", "Accompagnée"], default="Toutes", key="exp_type") or "Toutes"
annees = sorted(toutes["jour"].dt.year.unique())
annees_choisies = c2.pills(
    "Années", annees, selection_mode="multi", default=annees, key="exp_annees") or annees

df = toutes[toutes["jour"].dt.year.isin(annees_choisies)]
if type_choisi != "Toutes":
    df = df[df["type"] == type_choisi]
if df.empty:
    st.info("Aucune sortie ne correspond à ces filtres.")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Sorties", nb(len(df)))
c2.metric("Distance", f"{nb(df['distance_km'].sum())} km")
c3.metric("Allure moyenne", f"{format_pace(df['moving_time_seconds'].sum() / 60 / df['distance_km'].sum())} /km",
          help="Temps total divisé par la distance totale.")
c4.metric("Sortie la plus longue", f"{nb(df['distance_km'].max(), 1)} km")


def nuage(x, titre_x, format_x, titre):
    """Allure en fonction d'une variable, une couleur par type de sortie."""
    fig = go.Figure()
    for nom, couleur in COULEURS_TYPE.items():
        d = df[(df["type"] == nom) & df[x].notna()]
        if d.empty:
            continue
        fig.add_trace(go.Scatter(
            x=d[x], y=d["pace_min_km"], mode="markers", name=nom,
            marker=dict(size=9, color=couleur, line=dict(color="#242428", width=1)),
            customdata=np.column_stack([d["date_fr"], d["pace_min_km"].map(format_pace)]),
            hovertemplate="%{customdata[0]}<br>%{x:" + format_x + "}<br>%{customdata[1]} /km<extra></extra>",
        ))
    style(fig, hauteur=430, titre=titre, legende=df["type"].nunique() > 1)
    fig.update_xaxes(title=titre_x)
    return axe_allure(fig, df["pace_min_km"])


progression, habitudes, terrain, meteo, records = st.tabs(
    ["Progression", "Habitudes", "Distance et relief", "Météo", "Records"])

with progression:
    mois = df.set_index("jour")["distance_km"].resample("MS").sum()
    fig = go.Figure(go.Bar(x=mois.index, y=mois.values, marker_color=BLEU,
                           hovertemplate="%{x|%m/%Y}<br>%{y:.0f} km<extra></extra>"))
    style(fig, hauteur=280, titre="Distance par mois")
    fig.update_yaxes(title="km")
    fig.update_xaxes(tickformat="%m/%Y")
    afficher(fig)

    fig = go.Figure()
    for nom, couleur in COULEURS_TYPE.items():
        d = df[df["type"] == nom]
        if d.empty:
            continue
        fig.add_trace(go.Scatter(
            x=d["jour"], y=d["pace_min_km"], mode="markers", name=nom,
            marker=dict(size=8, color=couleur, opacity=0.75),
            customdata=d["pace_min_km"].map(format_pace),
            hovertemplate="%{x|%d/%m/%Y}<br>%{customdata} /km<extra></extra>"))
    solo = df[df["type"] == "Solo"]
    if len(solo) >= 10:
        mediane = solo["pace_min_km"].rolling(10).median()
        fig.add_trace(go.Scatter(
            x=solo["jour"], y=mediane, mode="lines", name="Médiane des 10 dernières solo",
            line=dict(color="#FFFFFF", width=2), hoverinfo="skip"))
    style(fig, hauteur=400, titre="Allure de chaque sortie", legende=True)
    axe_allure(fig, df["pace_min_km"])
    fig.update_xaxes(tickformat="%m/%Y")
    afficher(fig)

with habitudes:
    c1, c2 = st.columns(2)
    with c1:
        par_jour = df["day_of_week"].value_counts().reindex(JOURS, fill_value=0)
        fig = go.Figure(go.Bar(x=par_jour.index, y=par_jour.values, marker_color=BLEU,
                               hovertemplate="%{x} : %{y} sorties<extra></extra>"))
        style(fig, titre="Sorties par jour de la semaine")
        afficher(fig)
    with c2:
        par_heure = df["hour"].value_counts().reindex(
            range(min(6, int(df["hour"].min())), 24), fill_value=0)
        fig = go.Figure(go.Bar(x=par_heure.index, y=par_heure.values, marker_color=BLEU,
                               hovertemplate="%{x} h : %{y} sorties<extra></extra>"))
        style(fig, titre="Sorties par heure de départ")
        fig.update_xaxes(dtick=2, ticksuffix=" h")
        afficher(fig)

with terrain:
    afficher(nuage("distance_km", "Distance (km)", ".1f", "Allure selon la distance"))

    km = load_km()
    km = km[~km["is_partial"] & km["pace_min_per_km"].between(3, 10)
            & km["activity_id"].isin(df["id"])].dropna(subset=["avg_grade_pct"])
    if len(km) >= 10:
        fig = go.Figure(go.Scatter(
            x=km["avg_grade_pct"], y=km["pace_min_per_km"], mode="markers", name="Un kilomètre",
            marker=dict(size=7, color=BLEU, opacity=0.35),
            customdata=km["pace_min_per_km"].map(format_pace),
            hovertemplate="Pente %{x:.1f} %<br>%{customdata} /km<extra></extra>"))
        pente, constante = np.polyfit(km["avg_grade_pct"], km["pace_min_per_km"], 1)
        x = np.array([km["avg_grade_pct"].min(), km["avg_grade_pct"].max()])
        fig.add_trace(go.Scatter(x=x, y=constante + pente * x, mode="lines", name="Tendance linéaire",
                                 line=dict(color=STRAVA_ORANGE, width=2), hoverinfo="skip"))
        style(fig, hauteur=400, titre="Allure de chaque kilomètre selon la pente", legende=True)
        fig.update_xaxes(title="Pente moyenne du kilomètre (%)")
        axe_allure(fig, km["pace_min_per_km"])
        afficher(fig)
        st.caption(f"{nb(len(km))} kilomètres complets. Un point de pente en plus correspond à "
                   f"{nb(pente * 60, signe=True)} s/km.")

with meteo:
    afficher(nuage("weather_temperature", "Température (°C)", ".0f", "Allure selon la température"))
    st.caption("Lecture brute : la chaleur va de pair avec la saison, l'heure et les sorties "
               "accompagnées. La page Modèles sépare ces effets.")

with records:
    c1, c2 = st.columns([1, 2])
    minimum = c1.selectbox("Distance minimale", [1, 5, 10, 15, 20], index=1,
                           format_func=lambda d: f"{d} km")
    eligibles = df[df["distance_km"] >= minimum]
    if eligibles.empty:
        st.info("Aucune sortie aussi longue avec ces filtres.")
    else:
        meilleures = eligibles.nsmallest(10, "pace_min_km")
        st.dataframe(
            pd.DataFrame({
                "Date": meilleures["jour"],
                "Allure (/km)": meilleures["pace_min_km"].map(format_pace),
                "Distance (km)": meilleures["distance_km"],
                "D+ (m)": meilleures["total_elevation_gain_m"],
                "Température (°C)": meilleures["weather_temperature"],
            }),
            hide_index=True, width="stretch",
            column_config={
                "Date": st.column_config.DateColumn(format="DD/MM/YYYY"),
                "Distance (km)": st.column_config.NumberColumn(format="%.1f"),
                "D+ (m)": st.column_config.NumberColumn(format="%.0f"),
                "Température (°C)": st.column_config.NumberColumn(format="%.0f"),
            })
        st.caption(f"Les 10 sorties les plus rapides d'au moins {minimum} km.")
