"""Mes sorties : liste filtrable, carte et détail d'une sortie."""
import pandas as pd
import plotly.graph_objects as go
import polyline
import streamlit as st
from plotly.subplots import make_subplots

from models import modele_sortie
from utils import (BLEU, GRIS_CLAIR, STRAVA_ORANGE, afficher, axe_allure, carte_traces, format_pace,
                   load_km, load_sorties, load_traces, nb, style)

df = load_sorties()


def duree(secondes):
    heures, reste = divmod(int(secondes), 3600)
    minutes, secondes = divmod(reste, 60)
    return f"{heures} h {minutes:02d}" if heures else f"{minutes} min {secondes:02d}"


def ou_nd(valeur, decimales, unite):
    return f"{nb(valeur, decimales)} {unite}" if pd.notna(valeur) else "N/A"


def fermer_detail():
    st.session_state.pop("sortie_id", None)
    # Nouvelle clé : la ligne cochée dans le tableau est oubliée
    st.session_state["version_table"] = st.session_state.get("version_table", 0) + 1


def afficher_detail(sortie):
    st.button("Retour à la liste", icon=":material/arrow_back:", on_click=fermer_detail)
    st.title(sortie["name"])
    regime = sortie.get("cluster_name")
    st.caption(f"{sortie['day_of_week']} {sortie['date_fr']} à {sortie['hour_fr']}"
               + (f" · {regime}" if pd.notna(regime) else ""))

    attendue = modele_sortie()["ajuste"].get(sortie["id"])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Distance", f"{nb(sortie['distance_km'], 2)} km")
    c2.metric("Durée", duree(sortie["moving_time_seconds"]))
    c3.metric("Allure", f"{format_pace(sortie['pace_min_km'])} /km")
    if attendue is not None:
        ecart = (sortie["pace_min_km"] - attendue) * 60
        c4.metric("Allure selon le modèle", f"{format_pace(attendue)} /km",
                  delta=f"{nb(abs(ecart))} s/km plus {'lent' if ecart > 0 else 'rapide'} en réalité",
                  delta_color="off", delta_arrow="off",
                  help="Allure attendue pour ce contexte. La sortie fait partie des données du modèle.")
    else:
        c4.metric("Allure selon le modèle", "N/A", help="Sortie hors du périmètre du modèle.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dénivelé positif", ou_nd(sortie["total_elevation_gain_m"], 0, "m"))
    c2.metric("Température", ou_nd(sortie["weather_temperature"], 0, "°C"))
    c3.metric("Repos avant la sortie", ou_nd(sortie["days_since_last"], 0, "j"))
    c4.metric("Fréquence cardiaque", ou_nd(sortie["average_heartrate"], 0, "bpm"))

    km = load_km()
    km = km[(km["activity_id"] == sortie["id"]) & ~km["is_partial"]].sort_values("km_index")
    if len(km) >= 3:
        cardio = km["avg_heartrate"].notna().any()
        series = [("Allure (min/km)", "pace_min_per_km", STRAVA_ORANGE),
                  ("Pente (%)", "avg_grade_pct", GRIS_CLAIR)]
        if cardio:
            series.append(("FC (bpm)", "avg_heartrate", BLEU))
        fig = make_subplots(rows=len(series), cols=1, shared_xaxes=True, vertical_spacing=0.08,
                            row_heights=[2] + [1] * (len(series) - 1))
        for i, (titre, colonne, couleur) in enumerate(series, start=1):
            allure = colonne == "pace_min_per_km"
            valeurs = km[colonne].map(format_pace) if allure else km[colonne].map(lambda v: nb(v, 1))
            fig.add_trace(go.Scatter(
                x=km["km_index"], y=km[colonne], mode="lines+markers",
                line=dict(color=couleur, width=2), marker=dict(size=8),
                customdata=valeurs, hovertemplate="Km %{x} : %{customdata}<extra></extra>"), row=i, col=1)
            fig.update_yaxes(title=titre, row=i, col=1)
        style(fig, hauteur=300 + 130 * (len(series) - 1), titre="Kilomètre par kilomètre")
        axe_allure(fig, km["pace_min_per_km"], row=1, col=1)
        fig.update_xaxes(dtick=1 if len(km) <= 15 else 2)
        fig.update_xaxes(title="Kilomètre", row=len(series), col=1)
        afficher(fig)

    traces = load_traces()
    trace = traces.loc[traces["id"] == sortie["id"], "summary_polyline"].dropna()
    if len(trace):
        points = polyline.decode(trace.iloc[0])
        afficher(carte_traces([points], hauteur=420, epaisseur=4, opacite=1))
    st.link_button("Voir sur Strava", f"https://www.strava.com/activities/{sortie['id']}")


selection = df[df["id"] == st.session_state.get("sortie_id")]
if len(selection):
    afficher_detail(selection.iloc[0])
    st.stop()

st.title("Mes sorties")
c1, c2, c3 = st.columns(3)
types = ["Tous"] + sorted(df["cluster_name"].dropna().unique())
type_choisi = c1.selectbox("Type de sortie", types, key="liste_type")
distance_max = float(df["distance_km"].max().round(1)) + 0.1
distances = c2.slider("Distance (km)", 0.0, distance_max, (0.0, distance_max), step=0.5)
debut, fin = df["jour"].min().date(), df["jour"].max().date()
periode = c3.date_input("Période", (debut, fin), min_value=debut, max_value=fin, format="DD/MM/YYYY")

filtre = df["distance_km"].between(*distances)
if type_choisi != "Tous":
    filtre &= df["cluster_name"] == type_choisi
# Tant que la seconde date n'est pas choisie, date_input ne renvoie qu'une valeur
if len(periode) == 2:
    filtre &= df["jour"].between(pd.Timestamp(periode[0]), pd.Timestamp(periode[1]))
liste = df[filtre].sort_values("start_date_local", ascending=False)

vue = st.segmented_control("Affichage", ["Liste", "Carte"], default="Liste",
                           label_visibility="collapsed") or "Liste"
if liste.empty:
    st.info("Aucune sortie ne correspond à ces filtres.")
    st.stop()

if vue == "Liste":
    st.caption(f"{len(liste)} sorties sur {len(df)}. Coche une ligne pour ouvrir le détail.")
    choix = st.dataframe(
        pd.DataFrame({
            "Date": liste["jour"],
            "Sortie": liste["name"],
            "Type": liste["cluster_name"].fillna("Non classée"),
            "Distance (km)": liste["distance_km"],
            "Allure (/km)": liste["pace_min_km"].map(format_pace),
            "Durée (min)": liste["moving_time_seconds"] / 60,
            "D+ (m)": liste["total_elevation_gain_m"],
            "Température (°C)": liste["weather_temperature"],
        }),
        hide_index=True, width="stretch", height=560,
        on_select="rerun", selection_mode="single-row",
        key=f"table_{st.session_state.get('version_table', 0)}",
        column_config={
            "Date": st.column_config.DateColumn(format="DD/MM/YYYY"),
            "Distance (km)": st.column_config.NumberColumn(format="%.1f"),
            "Durée (min)": st.column_config.NumberColumn(format="%.0f"),
            "D+ (m)": st.column_config.NumberColumn(format="%.0f"),
            "Température (°C)": st.column_config.NumberColumn(format="%.0f"),
        })
    if choix.selection.rows:
        st.session_state["sortie_id"] = int(liste.iloc[choix.selection.rows[0]]["id"])
        st.rerun()
else:
    traces = load_traces()
    traces = traces[traces["id"].isin(liste["id"])].dropna(subset=["summary_polyline"])
    traces = [polyline.decode(t) for t in traces["summary_polyline"] if t]
    if not traces:
        st.info("Aucun tracé GPS pour ces sorties.")
        st.stop()
    afficher(carte_traces(traces, hauteur=620, zoom=12))
    st.caption(f"{len(traces)} tracés, centrés sur ma zone habituelle. Dézoome pour voir les autres.")
