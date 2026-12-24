"""Modèles statistiques du dashboard.

Chaque fonction charge ses données, ajuste ses modèles et garde le résultat en cache.
Les pages ne font qu'afficher : aucun chiffre de modèle n'est écrit en dur.
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import streamlit as st
from diptest import diptest
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.stats import chi2
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from utils import DUREE_CACHE, load_km, load_sorties

# Modèle par sortie (nb 07)
OLS_BASE = (
    "pace_min_km ~ weather_temperature + I(weather_temperature**2) "
    "+ distance_km + elev_per_km + pace_last_5_mean"
)
SOLEIL = " + T_x_sun + I(T_x_sun**2)"

# Modèle par kilomètre (nb 08), sans la variable « accompagnée »
KM_BASE = (
    "pace_km ~ weather_temperature + I(weather_temperature**2) "
    "+ distance_km + pace_last_5_mean + fraction_completed + avg_grade_pct "
    "+ T_x_sun + I(T_x_sun**2) + reprise_density"
)

# Modèle solo utilisé pour les tests complémentaires (nb 19 et 20)
VARIABLES_SOLO = [
    "distance_km", "elev_per_km", "weather_temperature",
    "sun_load", "pace_last_5_mean", "reprise_density",
]

REGLES = {
    "Règle retenue (mention + allure ≥ 6:00)": "is_accompagne",
    "Mention dans la description seule": "mention",
    "Sans cette variable": None,
}


def _avec(formule, variable):
    return formule if variable is None else f"{formule} + {variable}"


def sorties_modelisables():
    df = load_sorties()
    colonnes = ["pace_min_km", "weather_temperature", "elev_per_km",
                "pace_last_5_mean", "reprise_density", "T_x_sun"]
    return df[(df["distance_km"] >= 1) & (df["distance_km"] < 30)].dropna(subset=colonnes)


def km_modelisables():
    """Kilomètres complets des sorties d'au moins 3 km complets."""
    colonnes = ["id", "distance_km", "weather_temperature", "pace_last_5_mean", "T_x_sun",
                "reprise_density", "is_accompagne", "mention"]
    df = load_km().merge(sorties_modelisables()[colonnes], left_on="activity_id", right_on="id")
    df = df.rename(columns={"pace_min_per_km": "pace_km"})
    df = df[~df["is_partial"] & df["pace_km"].between(3, 10)]
    df = df.dropna(subset=["fraction_completed", "avg_grade_pct"])
    return df[df.groupby("activity_id")["km_index"].transform("count") >= 3].copy()


@st.cache_resource(ttl=DUREE_CACHE, show_spinner="Ajustement du modèle par sortie…")
def modele_sortie():
    """OLS par sortie, et sensibilité à la définition de « accompagnée »."""
    df = sorties_modelisables()
    lignes = []
    for nom, variable in REGLES.items():
        complet = smf.ols(_avec(OLS_BASE + SOLEIL, variable), df).fit()
        sans_soleil = smf.ols(_avec(OLS_BASE, variable), df).fit()
        lignes.append({
            "regle": nom,
            "n_acc": int(df[variable].sum()) if variable else 0,
            "r2": complet.rsquared_adj,
            "effet": complet.params[variable] * 60 if variable else np.nan,
            "p_soleil": float(complet.compare_f_test(sans_soleil)[1]),
        })
    modele = smf.ols(_avec(OLS_BASE + SOLEIL, "is_accompagne"), df).fit()

    # Effets ramenés à des écarts parlants, en s/km
    unites = [
        ("Courir accompagné", "is_accompagne", 1),
        ("5 km de plus", "distance_km", 5),
        ("10 m de D+ par km en plus", "elev_per_km", 10),
        ("5 dernières sorties plus lentes de 10 s/km", "pace_last_5_mean", 1 / 6),
    ]
    ic = modele.conf_int()
    effets = pd.DataFrame([
        {"effet": nom, "s_km": modele.params[v] * k * 60,
         "bas": ic.loc[v, 0] * k * 60, "haut": ic.loc[v, 1] * k * 60,
         "p": modele.pvalues[v]}
        for nom, v, k in unites
    ])
    return {
        "modele": modele,
        "df": df,
        "effets": effets,
        "robustesse": pd.DataFrame(lignes),
        "rmse": float(np.sqrt(modele.mse_resid) * 60),
        "ajuste": pd.Series(modele.fittedvalues.values, index=df["id"].values),
    }


def _decomposition(nul, complet):
    inter_nul, intra_nul = float(nul.cov_re.iloc[0, 0]), float(nul.scale)
    inter, intra = float(complet.cov_re.iloc[0, 0]), float(complet.scale)
    total = inter_nul + intra_nul
    return {
        "contexte": 100 * (inter_nul - inter) / total,
        "avancement": 100 * (intra_nul - intra) / total,
        "forme": 100 * inter / total,
        "bruit": 100 * intra / total,
    }


@st.cache_resource(ttl=DUREE_CACHE, show_spinner="Ajustement des modèles par kilomètre…")
def modele_km():
    """Modèle mixte par km : décomposition de la variance et pente aléatoire."""
    df = km_modelisables()
    groupes = df["activity_id"]
    methodes = ["bfgs", "powell", "cg"]

    nul = smf.mixedlm("pace_km ~ 1", df, groups=groupes).fit(method="lbfgs")
    modeles = {
        nom: smf.mixedlm(_avec(KM_BASE, v), df, groups=groupes).fit(method=methodes)
        for nom, v in REGLES.items()
    }
    parts = {nom: _decomposition(nul, m) for nom, m in modeles.items()}
    final = modeles[next(iter(REGLES))]

    # Pente aléatoire sur l'avancement (nb 17), comparée en maximum de vraisemblance
    formule = _avec(KM_BASE, "is_accompagne")
    fixe = smf.mixedlm(formule, df, groups=groupes).fit(method=methodes, reml=False)
    pente = smf.mixedlm(formule, df, groups=groupes, re_formula="~fraction_completed").fit(
        method=methodes, reml=False)
    moyenne = float(pente.fe_params["fraction_completed"])
    gains = pd.Series({
        k: -60 * (moyenne + float(v["fraction_completed"]))
        for k, v in pente.random_effects.items()
    })

    coefs = pd.DataFrame({
        "coef": final.fe_params * 60,
        "erreur": final.bse_fe * 60,
        "p": final.pvalues.loc[final.fe_params.index],
    })
    inter, intra = float(nul.cov_re.iloc[0, 0]), float(nul.scale)
    return {
        "n_km": len(df),
        "n_sorties": groupes.nunique(),
        "icc": inter / (inter + intra),
        "sigma": np.sqrt(inter + intra) * 60,
        "parts": parts[next(iter(REGLES))],
        "parts_regles": parts,
        "effets_regles": {
            nom: float(modeles[nom].fe_params[v]) * 60 if v else np.nan for nom, v in REGLES.items()
        },
        "coefs": coefs,
        "gain_moyen": -60 * moyenne,
        "gains": gains,
        "p_pente": float(chi2.sf(2 * (pente.llf - fixe.llf), 2)),
        "converge": bool(final.converged and pente.converged),
    }


@st.cache_resource(ttl=DUREE_CACHE, show_spinner="Tests complémentaires…")
def tests_complementaires():
    """Bimodalité (nb 18), seuil de distance (nb 20), modèle par régime (nb 19)."""
    df = load_sorties()
    df = df[df["distance_km"].between(1, 30, inclusive="left")]
    solo = df.loc[df["is_accompagne"] == 0, "pace_min_km"].dropna()
    sans_mention = df.loc[df["mention"] == 0, "pace_min_km"].dropna()
    x = solo.to_numpy().reshape(-1, 1)
    bic = {k: GaussianMixture(k, random_state=42, n_init=10).fit(x).bic(x) for k in (1, 2)}

    pool = sorties_modelisables()
    pool = pool[(pool["is_accompagne"] == 0) & pool["cluster_name"].notna()].copy()
    formule = "pace_min_km ~ " + " + ".join(VARIABLES_SOLO)
    base = smf.ols(formule, pool).fit()
    pool["longue"] = (pool["distance_km"] >= 10).astype(int)
    longue = smf.ols(formule + " + longue", pool).fit()

    niveaux = smf.ols(formule + " + C(cluster_name)", pool).fit()
    pentes = smf.ols(
        "pace_min_km ~ (" + " + ".join(VARIABLES_SOLO) + ") * C(cluster_name)", pool).fit()

    def rapport(petit, grand):
        return float(chi2.sf(2 * (grand.llf - petit.llf), grand.df_model - petit.df_model))

    return {
        "allures_solo": solo,
        "p_dip": float(diptest(solo.to_numpy())[1]),
        "p_dip_sans_mention": float(diptest(sans_mention.to_numpy())[1]),
        "n_sans_mention": len(sans_mention),
        "dbic": bic[2] - bic[1],
        "n_longues": int(pool["longue"].sum()),
        "p_longue": float(longue.pvalues["longue"]),
        "daic_longue": longue.aic - base.aic,
        "n_pool": len(pool),
        "p_niveaux": rapport(base, niveaux),
        "p_pentes": rapport(niveaux, pentes),
        "dbic_pentes": pentes.bic - niveaux.bic,
    }


@st.cache_resource(ttl=DUREE_CACHE, show_spinner="Stabilité de la typologie…")
def stabilite_typologie(tirages=100, part=0.9):
    """Refait la classification de Ward sur des tirages de 90 % des sorties solo (nb 16).

    Renvoie, pour 3 et 4 groupes, l'ARI moyen entre la partition complète et celle du tirage.
    """
    df = load_sorties()
    df = df[(df["is_accompagne"] == 0) & df["cluster_name"].notna()]
    x = np.column_stack([
        np.log1p(df["distance_km"]), np.sqrt(df["elev_per_km"]), df["weather_temperature"],
        df["sun_load"], df["pace_last_5_mean"], np.log1p(df["days_since_last"]),
        df["reprise_density"],
    ])

    def ward(donnees, k):
        return fcluster(linkage(StandardScaler().fit_transform(donnees), "ward"), k, "maxclust")

    hasard = np.random.default_rng(42)
    lots = [hasard.choice(len(x), int(part * len(x)), replace=False) for _ in range(tirages)]
    return {
        k: float(np.mean([adjusted_rand_score(ward(x, k)[lot], ward(x[lot], k)) for lot in lots]))
        for k in (3, 4)
    }
