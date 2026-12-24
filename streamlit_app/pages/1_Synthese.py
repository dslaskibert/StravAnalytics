"""Synthèse : la question, les données et les résultats en un écran."""
import plotly.graph_objects as go
import streamlit as st

from models import REGLES, modele_km, modele_sortie
from utils import (AMBRE, GRIS, GRIS_CLAIR, PAPER_BG, STRAVA_ORANGE, afficher,
                   load_sorties, nb, style)

df = load_sorties()
km = modele_km()
sortie = modele_sortie()

st.title("Qu'est-ce qui explique mon allure de course\u00a0?")
st.markdown(
    "Projet de TZ (UTC, automne 2026). À partir de mes sorties Strava, je modélise mon allure "
    "selon le contexte de la sortie, la météo, ma forme récente et l'avancement dans la course. "
    "L'allure se lit en minutes par kilomètre : **plus elle est basse, plus je cours vite**."
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Sorties", nb(len(df)))
c2.metric("Distance totale", f"{nb(df['distance_km'].sum())} km")
mois = (df["jour"].max() - df["jour"].min()).days / 30.44
c3.metric("Période", f"{nb(mois)} mois",
          help=f"Du {df['jour'].min():%d/%m/%Y} au {df['jour'].max():%d/%m/%Y}.")
c4.metric("Kilomètres modélisés", nb(km["n_km"]),
          help=f"Kilomètres complets, issus de {km['n_sorties']} sorties d'au moins 3 km.")

# Résultat principal
parts = km["parts"]
expliquee = parts["contexte"] + parts["avancement"]
st.header(f"Le modèle explique {nb(expliquee)} % des variations de mon allure", divider="gray")

blocs = [
    ("Contexte de la sortie", parts["contexte"], STRAVA_ORANGE),
    ("Avancement et pente", parts["avancement"], AMBRE),
    ("Forme du jour", parts["forme"], GRIS),
    ("Variations d'un km à l'autre", parts["bruit"], GRIS_CLAIR),
]
fig = go.Figure()
for nom, part, couleur in blocs:
    fig.add_trace(go.Bar(
        x=[part], y=[""], orientation="h", name=nom,
        marker=dict(color=couleur, line=dict(color=PAPER_BG, width=2)),
        text=f"{nb(part)} %" if part >= 4 else "", textposition="inside", insidetextanchor="middle",
        textangle=0, textfont=dict(size=18, color="#FFFFFF" if couleur != GRIS_CLAIR else "#1A1A1A"),
        hovertemplate=f"{nom} : {nb(part, 1)} %<extra></extra>",
    ))
style(fig, hauteur=190, legende=True)
fig.update_layout(barmode="stack", legend_traceorder="normal")
fig.update_xaxes(range=[0, 100], ticksuffix=" %", title="Part de la variance de l'allure")
afficher(fig)
st.caption(
    "En couleur, ce que le modèle explique. En gris, ce qu'il n'explique pas : la forme du jour "
    "regroupe tout ce qui change d'une sortie à l'autre sans être mesuré (sommeil, fatigue, envie)."
)

# Effets principaux
st.header("Trois effets à retenir", divider="gray")
effets = sortie["effets"].set_index("effet")
c1, c2, c3 = st.columns(3)
with c1:
    st.metric("Courir accompagné", f"{nb(effets.loc['Courir accompagné', 's_km'], signe=True)} s/km")
    st.markdown("C'est l'écart le plus net : je m'adapte au rythme de l'autre.")
with c2:
    st.metric("5 km de plus", f"{nb(effets.loc['5 km de plus', 's_km'], signe=True)} s/km")
    st.markdown("Plus la sortie est longue, plus je cours lentement.")
with c3:
    st.metric("Du début à la fin d'une sortie", f"{nb(-km['gain_moyen'], signe=True)} s/km")
    st.markdown("J'accélère en moyenne, mais l'ampleur dépend de la sortie.")
st.caption("Effets estimés toutes choses égales par ailleurs. Un signe moins veut dire plus rapide.")

# Limites
robustesse = sortie["robustesse"].set_index("regle")
sans_seuil = list(REGLES)[1]
part_sans_seuil = km["parts_regles"][sans_seuil]
st.header("Limites", divider="gray")
st.markdown(f"""
- **Un seul coureur.** Les résultats décrivent mon allure, pas celle des coureurs en général.
- **La variable « accompagnée » dépend en partie de l'allure**, car la règle exige au moins 6:00 min/km.
  Sans ce seuil, l'effet passe de {nb(robustesse.iloc[0]['effet'], signe=True)} à
  {nb(robustesse.loc[sans_seuil, 'effet'], signe=True)} s/km et la part expliquée de {nb(expliquee)} à
  {nb(part_sans_seuil['contexte'] + part_sans_seuil['avancement'])} %.
- **Des associations, pas des causes.** Je n'ai rien contrôlé : ce sont mes sorties telles quelles.
""")

c1, c2 = st.columns(2)
c1.page_link("pages/3_Modeles.py", label="Voir les modèles et les tests", icon=":material/function:")
c2.page_link("pages/2_Exploration.py", label="Explorer les données", icon=":material/query_stats:")
