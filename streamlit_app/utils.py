"""Chargement des données, mise en forme et constantes communes au dashboard."""
import ast
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sqlalchemy import create_engine

# Couleurs. L'orange signale ce qu'il faut regarder, le bleu les sorties solo.
STRAVA_ORANGE = "#FC4C02"
STRAVA_BLUE = "#4FC3F7"  # conservé pour les notebooks
BLEU = "#3987E5"
AMBRE = "#C98500"
GRIS = "#6B6F7A"
GRIS_CLAIR = "#9A9DA6"
GRILLE = "#3D3D42"
PLOT_BG = "#242428"
PAPER_BG = "#242428"
COULEURS_TYPE = {"Solo": BLEU, "Accompagnée": STRAVA_ORANGE}

DUREE_CACHE = 24 * 3600


# Chargement

@st.cache_resource
def _engine():
    url = os.environ["DATABASE_URL"].replace("postgres://", "postgresql://", 1)
    return create_engine(url, pool_pre_ping=True)


@st.cache_data(ttl=DUREE_CACHE)
def load_data(path="data/activities_clean.csv"):
    """Lit la table Postgres qui porte le nom du CSV demandé."""
    table = os.path.splitext(os.path.basename(path))[0]
    df = pd.read_sql(f"SELECT * FROM {table}", _engine())
    if "month" in df.columns:
        df["month"] = df["month"].astype("period[M]")
    return df


@st.cache_data(ttl=DUREE_CACHE)
def load_sorties():
    """Une ligne par sortie, avec les colonnes dérivées utilisées par les pages."""
    df = pd.read_sql("SELECT * FROM activities_enriched", _engine())
    df["jour"] = pd.to_datetime(df["start_date_local"], utc=True).dt.tz_localize(None).dt.normalize()
    df["is_accompagne"] = df["is_accompagne"].fillna(0).astype(int)
    df["type"] = np.where(df["is_accompagne"] == 1, "Accompagnée", "Solo")
    # Même règle que is_accompagne, mais sans le seuil d'allure
    df["mention"] = (
        df["has_hint_accompagne"].astype(bool) & ~df["has_exclude_accompagne"].astype(bool)
    ).astype(int)
    df["reprise_density"] = df["ewma_dsl_a01"]
    return df.sort_values("start_date_local").reset_index(drop=True)


@st.cache_data(ttl=DUREE_CACHE)
def load_km():
    """Une ligne par kilomètre."""
    df = pd.read_sql("SELECT * FROM activities_km", _engine())
    df["is_partial"] = df["is_partial"].astype(bool)
    return df


@st.cache_data(ttl=DUREE_CACHE)
def load_traces():
    return pd.read_sql("SELECT id, summary_polyline FROM activities_map", _engine())


# Mise en forme

def format_pace(allure):
    """4.75 -> '4:45'. Les secondes ne dépassent jamais 59."""
    if pd.isna(allure):
        return "N/A"
    signe = "-" if allure < 0 else ""
    minutes, secondes = divmod(round(abs(allure) * 60), 60)
    return f"{signe}{minutes}:{secondes:02d}"


def nb(valeur, decimales=0, signe=False):
    """Nombre au format français : 1234.5 -> '1 234,5'."""
    if pd.isna(valeur):
        return "N/A"
    valeur = round(float(valeur), decimales) + 0.0  # + 0.0 évite « −0,0 »
    texte = f"{valeur:{'+' if signe and valeur else ''},.{decimales}f}"
    return texte.replace(",", "\u202f").replace(".", ",").replace("-", "\u2212")


def p_txt(p):
    """p-value lisible, sans notation scientifique."""
    if p is None or pd.isna(p):
        return "p non calculée"
    if p < 0.001:
        return "p < 0,001"
    return "p = " + nb(p, 3 if p < 0.1 else 2)


def parse_latlng(val):
    if pd.isna(val):
        return None
    val_parsed = ast.literal_eval(val)
    return tuple(val_parsed[0][1])


# Graphiques

def style(fig, hauteur=360, titre=None, legende=False):
    """Applique le même habillage à toutes les figures."""
    fig.update_layout(
        title=dict(text=titre or "", font=dict(size=16)),
        separators=",\u202f",
        plot_bgcolor=PLOT_BG,
        paper_bgcolor=PAPER_BG,
        font=dict(color="#E6E6E6", size=14),
        height=hauteur,
        margin=dict(l=10, r=20, t=70 if titre and legende else 50 if titre else 20, b=10),
        showlegend=legende,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, title=None),
        bargap=0.15,
    )
    fig.update_xaxes(gridcolor=GRILLE, zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor=GRILLE, zeroline=False, automargin=True)
    return fig


def axe_allure(fig, valeurs, axe="y", titre="Allure (min/km)", **kwargs):
    """Axe gradué en min:s. En vertical, les allures rapides sont en haut."""
    bas, haut = float(np.nanmin(valeurs)), float(np.nanmax(valeurs))
    pas = 0.5 if haut - bas <= 5 else 1.0
    graduations = np.arange(np.floor(bas / pas) * pas, haut + pas, pas)
    marge = 0.04 * (haut - bas)
    options = dict(
        title=titre,
        tickvals=graduations,
        ticktext=[format_pace(g) for g in graduations],
        range=[haut + marge, bas - marge] if axe == "y" else [bas - marge, haut + marge],
    )
    (fig.update_yaxes if axe == "y" else fig.update_xaxes)(**options, **kwargs)
    return fig


def carte_traces(traces, hauteur=560, epaisseur=2, opacite=0.6, zoom=None):
    """Carte d'une liste de tracés, chacun étant une liste de (latitude, longitude)."""
    lats, lons = [], []
    for trace in traces:
        # None coupe la ligne entre deux sorties
        lats += [point[0] for point in trace] + [None]
        lons += [point[1] for point in trace] + [None]
    if zoom is None:
        # Cadre la carte sur le tracé
        lat, lon = [v for v in lats if v is not None], [v for v in lons if v is not None]
        centre = dict(lat=(min(lat) + max(lat)) / 2, lon=(min(lon) + max(lon)) / 2)
        etendue = max((max(lat) - min(lat)) * 2.8, max(lon) - min(lon), 0.002)
        zoom = float(np.clip(np.log2(360 / etendue) + 0.3, 1, 16))
    else:
        # Départ médian : quelques sorties lointaines ne décalent pas la carte
        centre = dict(lat=float(np.median([t[0][0] for t in traces])),
                      lon=float(np.median([t[0][1] for t in traces])))
    fig = go.Figure(go.Scattermap(lat=lats, lon=lons, mode="lines", hoverinfo="skip",
                                  opacity=opacite, line=dict(color=STRAVA_ORANGE, width=epaisseur)))
    fig.update_layout(height=hauteur, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor=PAPER_BG,
                      title=dict(text=""), map=dict(style="carto-darkmatter", center=centre, zoom=zoom))
    return fig


def afficher(fig, cle=None):
    st.plotly_chart(fig, width="stretch", key=cle, config={"displayModeBar": False, "scrollZoom": fig.layout.map.zoom is not None})
