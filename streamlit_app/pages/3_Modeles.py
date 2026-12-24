"""Modèles : par sortie, par kilomètre, robustesse et hypothèses écartées."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from models import modele_km, modele_sortie, tests_complementaires
from utils import (BLEU, GRIS_CLAIR, STRAVA_ORANGE, afficher, axe_allure, format_pace, nb, p_txt,
                   style)

sortie = modele_sortie()
km = modele_km()
tests = tests_complementaires()
df = sortie["df"]

st.title("Modèles")
st.markdown(
    "Deux modèles répondent à deux questions. Le premier explique l'allure moyenne d'une sortie. "
    "Le second descend au kilomètre et sépare ce qui change **entre** les sorties de ce qui change "
    "**pendant** une sortie."
)

onglet_sortie, onglet_km, onglet_robustesse, onglet_tests = st.tabs(
    ["Par sortie", "Par kilomètre", "Robustesse", "Hypothèses testées"])

with onglet_sortie:
    c1, c2, c3 = st.columns(3)
    c1.metric("R² ajusté", nb(sortie["modele"].rsquared_adj, 2))
    c2.metric("Erreur typique", f"{nb(sortie['rmse'])} s/km")
    c3.metric("Sorties utilisées", nb(len(df)))

    effets = sortie["effets"].iloc[::-1]
    fig = go.Figure(go.Scatter(
        x=effets["s_km"], y=effets["effet"], mode="markers+text",
        marker=dict(size=12, color=STRAVA_ORANGE),
        text=[nb(v, signe=True) for v in effets["s_km"]], textposition="top center",
        error_x=dict(type="data", symmetric=False, array=effets["haut"] - effets["s_km"],
                     arrayminus=effets["s_km"] - effets["bas"], color=GRIS_CLAIR, thickness=2, width=0),
        customdata=np.column_stack([effets["bas"], effets["haut"]]),
        hovertemplate="%{y}<br>%{x:+.0f} s/km (IC 95 % : %{customdata[0]:+.0f} à "
                      "%{customdata[1]:+.0f})<extra></extra>"))
    fig.add_vline(x=0, line=dict(color="#FFFFFF", width=1))
    style(fig, hauteur=330, titre="Effet sur l'allure, toutes choses égales par ailleurs")
    fig.update_xaxes(title="s/km (à droite : plus lent). Trait : intervalle de confiance à 95 %")
    fig.update_yaxes(range=[-0.5, len(effets) - 0.3])
    afficher(fig)

    st.subheader("Simuler une sortie")
    c1, c2, c3 = st.columns(3)
    distance = c1.slider("Distance (km)", 1, int(df["distance_km"].max()), 8)
    t_min, t_max = int(df["weather_temperature"].min()), int(df["weather_temperature"].max())
    temperature = c2.slider("Température (°C)", t_min, t_max, min(15, t_max))
    positions = {"Couché": 0, "Bas (15°)": 15, "Haut (45°)": 45}
    soleil = c3.segmented_control("Soleil", list(positions), default="Couché") or "Couché"
    c1, c2, c3 = st.columns(3)
    accompagne = c1.toggle("Sortie accompagnée")
    cas = pd.DataFrame([{
        "weather_temperature": temperature,
        "distance_km": distance,
        "elev_per_km": df["elev_per_km"].median(),
        "pace_last_5_mean": df["pace_last_5_mean"].median(),
        "T_x_sun": temperature * positions[soleil] / 100,
        "is_accompagne": int(accompagne),
    }])
    prediction = sortie["modele"].get_prediction(cas).summary_frame(alpha=0.2).iloc[0]
    c2.metric("Allure prédite", f"{format_pace(prediction['mean'])} /km")
    c3.metric("Intervalle à 80 %",
              f"{format_pace(prediction['obs_ci_lower'])} – {format_pace(prediction['obs_ci_upper'])}")
    st.caption("Relief et forme récente fixés à leur médiane. L'intervalle montre où tomberait une "
               "nouvelle sortie 8 fois sur 10 : le modèle décrit une tendance, il ne prédit pas "
               "une sortie précise.")

with onglet_km:
    parts = km["parts"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Variance expliquée", f"{nb(parts['contexte'] + parts['avancement'])} %")
    c2.metric("Forme du jour", f"{nb(parts['forme'])} %",
              help="Différences entre sorties que les variables n'expliquent pas.")
    c3.metric("Variations km à km", f"{nb(parts['bruit'])} %",
              help="Différences entre kilomètres d'une même sortie, non expliquées.")
    c4.metric("ICC", nb(km["icc"], 2),
              help="Part de la variance qui se joue entre les sorties, dans un modèle sans variable.")
    st.markdown(
        f"Les kilomètres d'une même sortie se ressemblent : {nb(100 * km['icc'])} % de la variance se "
        f"joue entre les sorties. Une régression classique les traiterait comme indépendants. "
        f"Le modèle mixte ajoute donc un niveau propre à chaque sortie "
        f"({nb(km['n_km'])} km, {km['n_sorties']} sorties)."
    )

    st.subheader("J'accélère en fin de sortie, mais pas toujours autant")
    gains = km["gains"]
    fig = go.Figure(go.Histogram(
        x=gains, nbinsx=25, marker_color=BLEU,
        hovertemplate="%{x} s/km<br>%{y} sorties<extra></extra>"))
    fig.add_vline(x=km["gain_moyen"], line=dict(color=STRAVA_ORANGE, width=2),
                  annotation_text=f"Moyenne : {nb(km['gain_moyen'])} s/km",
                  annotation_position="top")
    style(fig, hauteur=330)
    fig.update_xaxes(title="Accélération estimée entre le début et la fin (s/km)")
    fig.update_yaxes(title="Sorties")
    afficher(fig)
    differe = km["p_pente"] < 0.05
    st.markdown(
        f"Laisser l'accélération varier d'une sortie à l'autre "
        f"{'améliore' if differe else 'n’améliore pas nettement'} le modèle ({p_txt(km['p_pente'])}). "
        "Les valeurs par sortie sont tirées vers la moyenne par le modèle, surtout pour les sorties "
        "courtes : la dispersion réelle est donc plus large."
    )

    with st.expander("Tous les coefficients"):
        noms = {
            "Intercept": "Constante",
            "weather_temperature": "Température (°C)",
            "I(weather_temperature ** 2)": "Température²",
            "distance_km": "Distance totale (km)",
            "pace_last_5_mean": "Allure des 5 dernières sorties (min/km)",
            "fraction_completed": "Avancement (de 0 à 1)",
            "avg_grade_pct": "Pente (%)",
            "T_x_sun": "Température × soleil / 100",
            "I(T_x_sun ** 2)": "(Température × soleil / 100)²",
            "reprise_density": "Densité de reprise (jours)",
            "is_accompagne": "Accompagnée",
        }
        table = km["coefs"].rename(index=noms)
        st.dataframe(pd.DataFrame({
            "Variable": table.index,
            "Effet (s/km)": [nb(v, 2, signe=True) for v in table["coef"]],
            "Erreur type": [nb(v, 2) for v in table["erreur"]],
            "p-value": [p_txt(p).removeprefix("p ").removeprefix("= ") for p in table["p"]],
        }), hide_index=True, width="stretch")
        st.caption("Densité de reprise : moyenne pondérée des jours de repos entre sorties, "
                   "avec plus de poids aux plus récentes (EWMA, α = 0,1).")

with onglet_robustesse:
    robustesse = sortie["robustesse"]
    retenue, mention = robustesse.iloc[0], robustesse.iloc[1]
    st.subheader("Que devient le résultat sans le seuil d'allure ?")
    st.markdown(
        "Une sortie est dite « accompagnée » si sa description mentionne quelqu'un, sans vélo, **et** "
        "si l'allure est d'au moins 6:00 min/km. Ce seuil écarte les cas où l'autre suivait mon "
        "rythme, mais il utilise l'allure que je cherche à expliquer. J'ai donc refait les calculs "
        "avec la mention seule, puis sans cette variable."
    )
    parts_regles = km["parts_regles"]
    st.dataframe(pd.DataFrame({
        "Définition": robustesse["regle"],
        "Sorties": [nb(n) if n else "–" for n in robustesse["n_acc"]],
        "Effet par sortie": [
            nb(e, signe=True) if pd.notna(e) else "–" for e in robustesse["effet"]],
        "Effet par km": [
            nb(e, signe=True) if pd.notna(e) else "–"
            for e in (km["effets_regles"][r] for r in robustesse["regle"])],
        "R² ajusté": [nb(r, 2) for r in robustesse["r2"]],
        "Variance expliquée": [
            f"{nb(parts_regles[r]['contexte'] + parts_regles[r]['avancement'])} %"
            for r in robustesse["regle"]],
        "Température × soleil": [p_txt(p) for p in robustesse["p_soleil"]],
    }), hide_index=True, width="stretch")
    st.caption("Effets en s/km. Le R² ajusté et le test température × soleil viennent du modèle par "
               "sortie, la variance expliquée du modèle par kilomètre. Ce dernier ne garde que les "
               "sorties d'au moins 3 km complets : les deux effets diffèrent donc un peu.")
    st.markdown(
        f"**Courir accompagné reste associé à une allure plus lente** : par sortie, "
        f"{nb(mention['effet'], signe=True)} s/km avec la mention seule, contre "
        f"{nb(retenue['effet'], signe=True)} avec la règle retenue. Le seuil gonfle l'effet. À l'inverse, "
        "la mention seule le dilue, car elle compte aussi les sorties où l'autre suivait mon rythme. "
        "La vraie valeur est sans doute entre les deux."
    )

    st.subheader("Température et soleil")
    p = retenue["p_soleil"]
    if p < 0.05:
        conclusion = "L'effet reste significatif avec la règle retenue"
    else:
        conclusion = "L'effet n'est pas significatif avec la règle retenue"
    st.markdown(
        f"L'idée : 25 °C en plein soleil ne pèse pas comme 25 °C le soir. {conclusion} ({p_txt(p)}), "
        f"alors qu'il l'est sans tenir compte des sorties accompagnées "
        f"({p_txt(robustesse.iloc[2]['p_soleil'])}). Beaucoup de ces sorties ont eu lieu en été : les "
        "deux effets se confondent en partie. Je garde la variable comme contrôle, pas comme résultat."
        if p >= 0.05 else
        f"L'idée : 25 °C en plein soleil ne pèse pas comme 25 °C le soir. {conclusion} ({p_txt(p)}). "
        "Les sorties accompagnées ont souvent lieu en été, donc les deux effets se confondent en partie."
    )

with onglet_tests:
    st.subheader("Un seuil mental à 5:00 min/km ?")
    st.markdown("Si j'évitais les allures proches de 5:00, l'histogramme des sorties solo montrerait "
                "deux bosses séparées par un creux.")
    allures = tests["allures_solo"]
    largeur = st.select_slider("Largeur des classes (s/km)", [5, 10, 15, 20, 30], value=15)
    pas = largeur / 60
    debut = 5 - np.ceil((5 - allures.min()) / pas) * pas
    bords = np.arange(debut, allures.max() + pas, pas)
    effectifs, bords = np.histogram(allures, bins=bords)
    fig = go.Figure(go.Bar(
        x=(bords[:-1] + bords[1:]) / 2, y=effectifs, width=pas * 0.94, marker_color=BLEU,
        customdata=[f"{format_pace(a)} à {format_pace(b)}" for a, b in zip(bords[:-1], bords[1:])],
        hovertemplate="%{customdata} /km<br>%{y} sorties<extra></extra>"))
    fig.add_vline(x=5, line=dict(color=STRAVA_ORANGE, width=2),
                  annotation_text="5:00", annotation_position="top")
    style(fig, hauteur=340)
    fig.update_yaxes(title="Sorties solo")
    axe_allure(fig, bords, axe="x")
    afficher(fig)
    if tests["p_dip"] >= 0.05 and tests["dbic"] > 0:
        st.markdown(
            "**Pas de preuve de deux groupes distincts.** Un creux apparaît juste avant 5:00 avec des "
            "classes étroites et s'efface avec des classes larges. Les tests ne le distinguent pas du "
            "hasard : celui de Hartigan ne rejette pas une seule bosse "
            f"({p_txt(tests['p_dip'])}), et un mélange de deux gaussiennes fait moins bien qu'une seule "
            f"(ΔBIC = {nb(tests['dbic'], 1, signe=True)}). Avec {len(allures)} sorties, un effet "
            "faible pourrait toutefois passer inaperçu.")
    else:
        st.markdown(f"Test de Hartigan : {p_txt(tests['p_dip'])}. Mélange de deux gaussiennes contre "
                    f"une : ΔBIC = {nb(tests['dbic'], 1, signe=True)}.")
    st.caption(f"Le test utilise les données brutes, sans lissage. En retirant toutes les sorties avec "
               f"mention, quelle que soit l'allure ({tests['n_sans_mention']} sorties restantes) : "
               f"{p_txt(tests['p_dip_sans_mention'])}.")

    st.subheader("Autres pistes")
    st.dataframe(pd.DataFrame([
        {"Question": "Les sorties de 10 km et plus suivent-elles une autre logique ?",
         "Test": f"Variable « ≥ 10 km » ajoutée à la distance ({tests['n_longues']} sorties)",
         "Résultat": f"{p_txt(tests['p_longue'])}, ΔAIC = {nb(tests['daic_longue'], 1, signe=True)}"},
        {"Question": "L'allure moyenne change-t-elle selon le type de sortie ?",
         "Test": "Un niveau par type de sortie",
         "Résultat": p_txt(tests["p_niveaux"])},
        {"Question": "Faut-il un modèle par type de sortie ?",
         "Test": "Des pentes différentes par type",
         "Résultat": f"{p_txt(tests['p_pentes'])}, ΔBIC = {nb(tests['dbic_pentes'], signe=True)}"},
    ]), hide_index=True, width="stretch")
    st.caption(f"Tests sur {tests['n_pool']} sorties solo. Un ΔAIC ou un ΔBIC positif veut dire que le "
               "modèle plus complexe n'en vaut pas la peine, même quand la p-value est faible.")
