"""Types de sorties : la typologie, ce qu'elle décrit et ses limites."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from models import stabilite_typologie, tests_complementaires
from utils import (BLEU, STRAVA_ORANGE, afficher, axe_allure, format_pace, load_sorties, nb, p_txt,
                   style)

ACCOMPAGNEE = "Sortie accompagnée"

toutes = load_sorties()
if "cluster_name" not in toutes.columns or toutes["cluster_name"].isna().all():
    st.title("Types de sorties")
    st.warning("Les types de sorties ne sont pas en base. Relance les notebooks 16 et 16c.")
    st.stop()

df = toutes[toutes["cluster_name"].notna()].copy()
tests = tests_complementaires()
ari = stabilite_typologie()

st.title("Types de sorties")
st.markdown(
    "Les sorties accompagnées forment un groupe à part. Les sorties solo sont regroupées "
    "automatiquement en quatre types (classification hiérarchique de Ward) selon leur contexte : "
    "distance, relief, température, soleil, forme et repos. **L'allure n'est pas utilisée**, "
    "ce qui permet ensuite de la comparer d'un type à l'autre."
)

c1, c2, c3 = st.columns(3)
c1.metric("Types", df["cluster_name"].nunique())
c2.metric("Sorties classées", f"{len(df)} sur {len(toutes)}",
          help="Les autres sont trop courtes, ou trop anciennes pour avoir une forme récente calculée.")
c3.metric("Stabilité (ARI)", nb(ari[4], 2),
          help="Moyenne sur 100 tirages de 90 % des sorties. 1 : les groupes ne changent pas. "
               "0 : pas mieux que le hasard.")

st.header("Ce qui caractérise chaque type", divider="gray")
variables = {
    "distance_km": "Distance",
    "elev_per_km": "Relief",
    "weather_temperature": "Température",
    "sun_load": "Soleil",
    "pace_last_5_mean": "Allure récente",
    "days_since_last": "Repos",
    "reprise_density": "Densité de reprise",
}
colonnes = list(variables)
ordre = [ACCOMPAGNEE] + sorted(
    [c for c in df["cluster_name"].unique() if c != ACCOMPAGNEE],
    key=lambda c: -(df["cluster_name"] == c).sum())
ordre = [c for c in ordre if c in set(df["cluster_name"])]
moyennes = df.groupby("cluster_name")[colonnes].mean().loc[ordre]
ecarts = (moyennes - df[colonnes].mean()) / df[colonnes].std()

fig = go.Figure(go.Heatmap(
    z=ecarts.values, x=list(variables.values()), y=ordre,
    colorscale=[[0, BLEU], [0.5, "#383835"], [1, "#D95926"]], zmin=-1.5, zmax=1.5,
    text=[[nb(v, 1, signe=True) for v in ligne] for ligne in ecarts.values],
    texttemplate="%{text}", textfont=dict(size=14, color="#FFFFFF"), xgap=2, ygap=2,
    colorbar=dict(title="Écarts-types", tickvals=[-1.5, 0, 1.5], ticktext=["−1,5", "0", "+1,5"]),
    hovertemplate="%{y}<br>%{x} : %{text} écart-type<extra></extra>"))
style(fig, hauteur=360)
fig.update_yaxes(autorange="reversed", showgrid=False)
fig.update_xaxes(showgrid=False)
afficher(fig)
st.caption("Écart à la moyenne de toutes les sorties. Orange : au-dessus, bleu : en dessous. "
           "Pour l'allure récente, au-dessus veut dire plus lent.")

st.header("L'allure de chaque type", divider="gray")
fig = go.Figure()
for nom in ordre:
    d = df[df["cluster_name"] == nom]
    fig.add_trace(go.Box(
        x=d["pace_min_km"], name=f"{nom} ({len(d)})", orientation="h", boxpoints="all", jitter=0.4,
        pointpos=0, marker=dict(size=5, opacity=0.6),
        marker_color=STRAVA_ORANGE if nom == ACCOMPAGNEE else BLEU, line=dict(width=2),
        text=[format_pace(p) for p in d["pace_min_km"]], hoveron="points",
        hovertemplate="%{text} /km<extra></extra>"))
style(fig, hauteur=400)
axe_allure(fig, df["pace_min_km"], axe="x")
fig.update_yaxes(autorange="reversed")
afficher(fig)

medianes = df[df["cluster_name"] != ACCOMPAGNEE].groupby("cluster_name")["pace_min_km"].median()
st.markdown(
    f"Les médianes solo vont de {format_pace(medianes.min())} à {format_pace(medianes.max())} /km. "
    f"À contexte égal, {'on ne détecte pas de différence' if tests['p_niveaux'] >= 0.05 else 'une différence subsiste'} "
    f"de niveau entre les types solo ({p_txt(tests['p_niveaux'])}). "
    "L'écart du groupe accompagné s'explique en partie par sa définition, qui impose au moins 6:00."
)

st.header("Comment utiliser cette typologie", divider="gray")
st.markdown(f"""
- **Pour décrire, pas pour prédire.** Elle résume bien mes habitudes, mais n'améliore pas les modèles.
- **Des frontières floues.** Avec un ARI de {nb(ari[4], 2)}, beaucoup de sorties changent de groupe
  quand on en retire 10 %. Les types ne sont pas des catégories nettes.
- **Quatre groupes, un choix de lecture.** Avec trois, la stabilité est du même ordre
  ({nb(ari[3], 2)}) et les reprises après une pause se mélangent aux footings d'été.
""")
