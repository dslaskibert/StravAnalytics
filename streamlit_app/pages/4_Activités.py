import os

import streamlit as st
import pandas as pd
from sqlalchemy import create_engine
from dotenv import load_dotenv

from utils import format_pace, STRAVA_ORANGE, STRAVA_BLUE, PLOT_BG, PAPER_BG

load_dotenv()


# ── Chargement activities_enriched (avec is_accompagne et description) ──
@st.cache_data(ttl=3600)
def load_enriched():
    url = os.environ["DATABASE_URL"].replace("postgres://", "postgresql://", 1)
    engine = create_engine(url, pool_pre_ping=True)
    return pd.read_sql("SELECT * FROM activities_enriched", engine)


df = load_enriched()

# ── Colonnes calculées ──
df["moving_time_minutes"] = (df["moving_time_seconds"] / 60).round(1)
df["is_accompagne"] = df.get("is_accompagne", 0).fillna(0).astype(int)
df["description"] = df.get("description", "").fillna("")
df["acc_badge"] = df["is_accompagne"].map({1: "👥", 0: ""})
df["date_only"] = pd.to_datetime(df["start_date_local"]).dt.date


# ── Valeurs par défaut des filtres (utilisées aussi par le bouton Reset) ──
DIST_MIN, DIST_MAX = 0.0, float(df["distance_km"].max())
PACE_SEC_MIN = int(df["pace_min_km"].min() * 60)
PACE_SEC_MAX = int(df["pace_min_km"].max() * 60) + 1
DUR_MIN, DUR_MAX = 0, int(df["moving_time_minutes"].max()) + 1
DATE_MIN = df["date_only"].min()
DATE_MAX = df["date_only"].max()
TEMP_MIN = float(df["weather_temperature"].min()) if df["weather_temperature"].notna().any() else -10.0
TEMP_MAX = float(df["weather_temperature"].max()) if df["weather_temperature"].notna().any() else 40.0

DEFAULT_FILTERS = {
    "flt_type":  "Toutes",
    "flt_date":  (DATE_MIN, DATE_MAX),
    "flt_dist":  (DIST_MIN, DIST_MAX),
    "flt_pace":  (PACE_SEC_MIN, PACE_SEC_MAX),
    "flt_dur":   (DUR_MIN, DUR_MAX),
    "flt_temp":  (TEMP_MIN, TEMP_MAX),
}

# ── Reset filtres : clear les keys AVANT de recréer les widgets ──
if st.session_state.get("_reset_filters"):
    for key in DEFAULT_FILTERS:
        if key in st.session_state:
            del st.session_state[key]
    st.session_state["_reset_filters"] = False


# ── Sidebar ──
st.sidebar.header("Filtres")

if st.sidebar.button("🔄 Reset filtres", use_container_width=True):
    st.session_state["_reset_filters"] = True
    st.rerun()

type_sortie = st.sidebar.radio(
    "Type de sortie",
    options=["Toutes", "Solo", "Accompagnée"],
    index=0,
    key="flt_type",
    help="Détection auto via description Strava + seuil pace ≥ 6 min/km.",
)

# Petit compteur type pour contexte
n_solo_total = int((df["is_accompagne"] == 0).sum())
n_acc_total = int((df["is_accompagne"] == 1).sum())
st.sidebar.caption(f"Base : {n_solo_total} solo · {n_acc_total} 👥 accompagnée")

# ── Filtre date ──
date_sel = st.sidebar.date_input(
    "Période",
    value=DEFAULT_FILTERS["flt_date"],
    min_value=DATE_MIN,
    max_value=DATE_MAX,
    format="DD/MM/YYYY",
    key="flt_date",
)
# Normalisation robuste : date_input peut renvoyer tuple de 1 ou 2, ou date simple
if isinstance(date_sel, (tuple, list)):
    if len(date_sel) == 2:
        date_from, date_to = date_sel
    elif len(date_sel) == 1:
        date_from = date_to = date_sel[0]
    else:
        date_from, date_to = DATE_MIN, DATE_MAX
else:
    date_from = date_to = date_sel

# ── Distance ──
dist_range = st.sidebar.slider(
    "Distance (km)",
    DIST_MIN, DIST_MAX,
    DEFAULT_FILTERS["flt_dist"],
    key="flt_dist",
)

# ── Allure (en sec/km pour avoir des secondes 0-59 lisibles) ──
def sec_to_pace_label(sec):
    m, s = divmod(int(sec), 60)
    return f"{m}:{s:02d}"


pace_sec_range = st.sidebar.slider(
    "Allure (sec/km)",
    PACE_SEC_MIN, PACE_SEC_MAX,
    DEFAULT_FILTERS["flt_pace"],
    step=5,
    format="%d s/km",
    key="flt_pace",
    help="Slider en secondes/km, incréments de 5s.",
)
st.sidebar.caption(f"Allure : **{sec_to_pace_label(pace_sec_range[0])}** → **{sec_to_pace_label(pace_sec_range[1])}** min/km")
pace_range = (pace_sec_range[0] / 60, pace_sec_range[1] / 60)

# ── Durée ──
duration_range = st.sidebar.slider(
    "Durée (min)",
    DUR_MIN, DUR_MAX,
    DEFAULT_FILTERS["flt_dur"],
    key="flt_dur",
)

# ── Température ──
temp_range = st.sidebar.slider(
    "Température (°C)",
    TEMP_MIN, TEMP_MAX,
    DEFAULT_FILTERS["flt_temp"],
    step=0.5,
    key="flt_temp",
    help="Sorties sans donnée météo (si existe) sont exclues du filtre.",
)

# ── Filtrage ──
df_filtered = df[
    (df["distance_km"]         >= dist_range[0])      &
    (df["distance_km"]         <= dist_range[1])      &
    (df["pace_min_km"]         >= pace_range[0])      &
    (df["pace_min_km"]         <= pace_range[1])      &
    (df["moving_time_minutes"] >= duration_range[0])  &
    (df["moving_time_minutes"] <= duration_range[1])  &
    (df["date_only"]           >= date_from)          &
    (df["date_only"]           <= date_to)            &
    (df["weather_temperature"] >= temp_range[0])      &
    (df["weather_temperature"] <= temp_range[1])
].copy()

if type_sortie == "Solo":
    df_filtered = df_filtered[df_filtered["is_accompagne"] == 0]
elif type_sortie == "Accompagnée":
    df_filtered = df_filtered[df_filtered["is_accompagne"] == 1]

# Tri par défaut par date décroissante
df_filtered = df_filtered.sort_values("date_only", ascending=False)


# ── Compteur en pied de sidebar ──
n_total = len(df)
n_show = len(df_filtered)
n_acc_in_filter = int((df_filtered["is_accompagne"] == 1).sum())

st.sidebar.divider()
st.sidebar.markdown(
    f"**{n_show}** / {n_total} sorties affichées  \n"
    f"dont **{n_acc_in_filter}** 👥 accompagnée(s)"
)


# ── Tableau affiché ──
df_table = df_filtered[[
    "id", "name", "day_of_week", "date_fr", "hour", "hour_fr",
    "distance_km", "pace_min_km", "moving_time_minutes",
    "total_elevation_gain_m", "suffer_score", "acc_badge", "description"
]].copy()

st.title("🏃 Liste de mes sorties")
st.caption(f"{n_show}/{n_total} sortie(s) affichée(s) · {n_acc_in_filter} 👥 accompagnée(s) dans la sélection")

# ── Sélecteur rapide avec badge dans le label ──
df_table["label"] = (
    df_table["acc_badge"].apply(lambda b: f"{b} " if b else "")
    + df_table["name"]
    + "  -  le " + df_table["date_fr"]
    + " à " + df_table["hour_fr"]
)

if n_show > 0:
    selected_label = st.selectbox(
        "Voir le détail d'une sortie :",
        df_table["label"].tolist()
    )
    if st.button("Voir →"):
        activity_id = df_table[df_table["label"] == selected_label]["id"].iloc[0]
        st.session_state["selected_activity_id"] = int(activity_id)
        st.switch_page("pages/5_Détail.py")
else:
    st.info("Aucune sortie ne correspond aux filtres actifs. Utilise le bouton Reset dans la sidebar pour revenir aux valeurs par défaut.")

# ── Tableau cliquable ──
df_display = df_table.drop(columns=["id", "label"]).copy()
df_display["description"] = df_display["description"].where(
    df_display["description"].str.len() <= 50,
    df_display["description"].str.slice(0, 50) + "…"
)

selection = st.dataframe(
    df_display,
    use_container_width=True,
    hide_index=True,
    on_select="rerun",
    selection_mode="single-row",
    column_config={
        "name":                   st.column_config.TextColumn("Sortie"),
        "day_of_week":            st.column_config.TextColumn("Jour"),
        "date_fr":                st.column_config.TextColumn("Date"),
        "hour":                   st.column_config.NumberColumn("Heure", format="%dh00"),
        "distance_km":            st.column_config.NumberColumn("Distance (km)", format="%.2f km"),
        "pace_min_km":            st.column_config.NumberColumn("Allure (min/km)", format="%.2f"),
        "moving_time_minutes":    st.column_config.NumberColumn("Durée (min)", format="%.0f min"),
        "total_elevation_gain_m": st.column_config.NumberColumn("Dénivelé (m)", format="%.0f m"),
        "suffer_score":           st.column_config.NumberColumn("Suffer score", format="%.0f"),
        "acc_badge":              st.column_config.TextColumn("👥", width="small",
                                                               help="Sortie accompagnée (détection auto)"),
        "description":            st.column_config.TextColumn("Description Strava", width="medium"),
        "hour_fr":                None,
    }
)

if selection["selection"]["rows"]:
    selected_idx = selection["selection"]["rows"][0]
    activity_id = df_table.iloc[selected_idx]["id"]
    st.session_state["selected_activity_id"] = int(activity_id)
    st.switch_page("pages/5_Détail.py")
