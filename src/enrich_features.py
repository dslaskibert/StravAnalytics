"""
Enrichit activities_clean avec les features d'entraînement, de forme et de contexte.
Sortie : table Postgres `activities_enriched`.

Features calculées :
- Forme : volumes glissants 7/14/28/90j, n_runs, ACWR, monotonie
- Pacing : days_since_last, pace_last_5_mean, days_since_last_fast
- Reprise : mean_days_since_last_5, ewma_dsl (alpha ∈ {0.1, 0.2, 0.3, 0.4, 0.5})
- Dérivées simples : pause_ratio, elev_per_km
- Contexte météo-solaire : solar_elev, sun_load, T_x_sun
- Contexte social : is_accompagne

Usage :
    python src/enrich_features.py
"""
import os
import re

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine

load_dotenv()

# ──────────────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────────────

WINDOWS_VOL = [7, 14, 28, 90]
WINDOW_MONOTONY = 28
LAST_N_PACE = 5
LAST_N_DSL = 5                       # fenêtre pour mean_days_since_last_N
EWMA_ALPHAS = [0.1, 0.2, 0.3, 0.4, 0.5]
FAST_THRESHOLD_MIN_KM = 0.5

# Coordonnées Compiègne pour calcul solaire géométrique
LAT_COMPIEGNE = 49.4179
LON_COMPIEGNE = 2.8260

# Règle flag course accompagnée
ACCOMPAGNE_PATTERNS = [
    r"\bavec\b", r"\bparents?\b", r"\bgrands?[- ]parents?\b",
    r"\bmaman\b|\bpapa\b", r"\bmadre\b|\bpadre\b",
    r"\byanis\b", r"\bmaxime\b", r"\bromance\b",
    r"\blana(?:run)?\b|\blanarun\b|#?LanaRun",
    r"\b(?:p['’]?tit|petit)\s+fr[èe]re\b",
    r"\bfr[èe]re\b|\bsoeur\b|\bsœur\b",
]
PATTERN_RE = re.compile("|".join(ACCOMPAGNE_PATTERNS), flags=re.IGNORECASE)
EXCLUDE_PATTERNS = [r"\bau\s+v[ée]lo\b", r"\b[àa]\s+v[ée]lo\b",
                    r"\bcycliste\b", r"\bvtt\b"]
EXCLUDE_RE = re.compile("|".join(EXCLUDE_PATTERNS), flags=re.IGNORECASE)
SEUIL_PACE_ACCOMPAGNE = 6.0


# ──────────────────────────────────────────────────────────────────────────────
# Features de forme
# ──────────────────────────────────────────────────────────────────────────────

def rolling_backward_sum(dates, values, days):
    """Somme glissante backward exclusive (ne compte pas la sortie elle-même)."""
    out = np.zeros(len(dates))
    d = dates.values
    v = np.asarray(values)
    for i in range(len(d)):
        mask = (d < d[i]) & (d >= d[i] - pd.Timedelta(days=days))
        out[i] = v[mask].sum()
    return out


def rolling_backward_count(dates, days):
    out = np.zeros(len(dates), dtype=int)
    d = dates.values
    for i in range(len(d)):
        mask = (d < d[i]) & (d >= d[i] - pd.Timedelta(days=days))
        out[i] = mask.sum()
    return out


def rolling_monotony(dates, values, days):
    """Monotonie = mean(volumes journaliers) / std sur fenêtre glissante."""
    out = np.full(len(dates), np.nan)
    d = dates.values
    v = np.asarray(values)
    for i in range(len(d)):
        mask = (d < d[i]) & (d >= d[i] - pd.Timedelta(days=days))
        if mask.sum() >= 3:
            daily = pd.Series(v[mask]).values
            if daily.std() > 0:
                out[i] = daily.mean() / daily.std()
    return out


def last_n_pace_mean(dates, paces, n):
    out = np.full(len(dates), np.nan)
    d = dates.values
    p = np.asarray(paces)
    for i in range(len(d)):
        past = p[(d < d[i])]
        if len(past) >= n:
            out[i] = past[-n:].mean()
        elif len(past) > 0:
            out[i] = past.mean()
    return out


def days_since_last_fast(dates, paces, threshold):
    out = np.full(len(dates), np.nan)
    d = dates.values
    p = np.asarray(paces)
    pace_global_mean = np.nanmean(p)
    fast_mask = p < (pace_global_mean - threshold)
    for i in range(len(d)):
        past_dates = d[(d < d[i]) & fast_mask]
        if len(past_dates) > 0:
            out[i] = (d[i] - past_dates.max()) / np.timedelta64(1, "D")
    return out


# ──────────────────────────────────────────────────────────────────────────────
# Features « densité de reprise » (nouvelles)
# ──────────────────────────────────────────────────────────────────────────────

def rolling_mean_days_since_last(days_since_last, n, min_periods=3):
    """Moyenne glissante des `days_since_last` sur une fenêtre de n sorties
    (fenêtre INCLUANT la sortie courante — captée par days_since_last[i]).

    Pourquoi inclure la sortie courante : days_since_last[i] = gap(i-1, i),
    donc l'info la plus récente est bien la valeur d'index i. On fait une
    moyenne sur les n valeurs [i-n+1 .. i].
    """
    s = pd.Series(days_since_last)
    return s.rolling(window=n, min_periods=min_periods).mean().to_numpy()


def ewma_days_since_last(days_since_last, alpha, min_periods=3):
    """EWMA des `days_since_last`. alpha élevé → poids concentré sur la sortie
    courante (retombe vers days_since_last brut). alpha faible → l'info d'une
    reprise persiste plusieurs sorties après.
    """
    s = pd.Series(days_since_last)
    return s.ewm(alpha=alpha, adjust=True, min_periods=min_periods).mean().to_numpy()


# ──────────────────────────────────────────────────────────────────────────────
# Contexte météo-solaire
# ──────────────────────────────────────────────────────────────────────────────

def solar_elevation(dt_utc, lat_deg=LAT_COMPIEGNE, lon_deg=LON_COMPIEGNE):
    """Élévation solaire (°) au-dessus de l'horizon à l'instant dt_utc.
    Négatif = soleil couché. Approximation NOAA, précision ~0.1°."""
    dt_utc = pd.to_datetime(dt_utc, utc=True)
    doy = dt_utc.timetuple().tm_yday
    h = dt_utc.hour + dt_utc.minute / 60
    gamma = 2 * np.pi / 365 * (doy - 1 + (h - 12) / 24)
    decl = (0.006918 - 0.399912 * np.cos(gamma) + 0.070257 * np.sin(gamma)
            - 0.006758 * np.cos(2 * gamma) + 0.000907 * np.sin(2 * gamma))
    solar_hour = h + lon_deg / 15
    hour_angle = np.radians((solar_hour - 12) * 15)
    lat_rad = np.radians(lat_deg)
    sin_elev = (np.sin(lat_rad) * np.sin(decl)
                + np.cos(lat_rad) * np.cos(decl) * np.cos(hour_angle))
    return np.degrees(np.arcsin(np.clip(sin_elev, -1, 1)))


# ──────────────────────────────────────────────────────────────────────────────
# Flag course accompagnée
# ──────────────────────────────────────────────────────────────────────────────

def compute_is_accompagne(df):
    """Flag course accompagnée : indicateur dans description + pas d'exclusion vélo + pace >= 6."""
    desc = df["description"].fillna("") if "description" in df.columns else pd.Series([""] * len(df))
    has_hint = desc.str.contains(PATTERN_RE)
    has_exclude = desc.str.contains(EXCLUDE_RE)
    is_acc = has_hint & ~has_exclude & (df["pace_min_km"] >= SEUIL_PACE_ACCOMPAGNE)
    return is_acc.astype(int), has_hint, has_exclude


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    url = os.environ["DATABASE_URL"].replace("postgres://", "postgresql://", 1)
    engine = create_engine(url, pool_pre_ping=True)

    print("Chargement activities_clean...")
    df = pd.read_sql("SELECT * FROM activities_clean", engine)
    print(f"  {len(df)} sorties")

    # Tri chronologique
    df["date_utc"] = pd.to_datetime(df["start_date_local"], utc=True)
    df = df.sort_values("date_utc").reset_index(drop=True)
    df["date_only"] = df["date_utc"].dt.floor("D").dt.tz_localize(None)

    # Features dérivées simples
    df["pause_ratio"] = df["pause_seconds"] / df["moving_time_seconds"]
    df["elev_per_km"] = df["total_elevation_gain_m"] / df["distance_km"]

    # Volumes glissants
    print("Calcul volumes glissants...")
    for w in WINDOWS_VOL:
        df[f"vol_{w}d_km"] = rolling_backward_sum(df["date_only"], df["distance_km"], w)
        df[f"n_runs_{w}d"] = rolling_backward_count(df["date_only"], w)

    # ACWR = charge aiguë (7j) / charge chronique (28j)
    df["acwr_7_28"] = df["vol_7d_km"] / df["vol_28d_km"].replace(0, np.nan)

    # Monotonie
    print("Calcul monotonie...")
    df["monotony_28d"] = rolling_monotony(df["date_only"], df["distance_km"], WINDOW_MONOTONY)

    # Temps depuis dernière sortie (sans fillna artefact)
    df["days_since_last"] = df["date_only"].diff().dt.days.astype(float)

    # Pace moyenne des N dernières sorties
    print(f"Calcul pace moyenne des {LAST_N_PACE} dernières sorties...")
    df["pace_last_5_mean"] = last_n_pace_mean(df["date_only"], df["pace_min_km"], LAST_N_PACE)

    # Jours depuis dernière sortie rapide
    print("Calcul jours depuis dernière sortie rapide...")
    df["days_since_last_fast"] = days_since_last_fast(
        df["date_only"], df["pace_min_km"], FAST_THRESHOLD_MIN_KM
    )

    # ── Features « densité de reprise » ───────────────────────────────────────
    print(f"Calcul densité de reprise (mean_{LAST_N_DSL}, EWMA alphas={EWMA_ALPHAS})...")
    df[f"mean_days_since_last_{LAST_N_DSL}"] = rolling_mean_days_since_last(
        df["days_since_last"], LAST_N_DSL
    )
    for a in EWMA_ALPHAS:
        tag = f"ewma_dsl_a{int(a*10):02d}"   # ewma_dsl_a01, a02, ..., a05
        df[tag] = ewma_days_since_last(df["days_since_last"], alpha=a)

    print("Calcul élévation solaire géométrique...")
    df["solar_elev"] = df["start_date_local"].apply(solar_elevation)
    df["sun_load"] = df["solar_elev"].clip(lower=0)
    df["T_x_sun"] = df["weather_temperature"] * df["sun_load"] / 100

    # Flag course accompagnée
    print("Calcul flag course accompagnée...")
    df["is_accompagne"], df["has_hint_accompagne"], df["has_exclude_accompagne"] = compute_is_accompagne(df)
    n_acc = int(df["is_accompagne"].sum())
    n_hint = int(df["has_hint_accompagne"].sum())
    n_excl = int((df["has_hint_accompagne"] & df["has_exclude_accompagne"]).sum())
    print(f"  {n_hint} indicateurs détectés / {n_excl} exclus vélo / {n_acc} flaggés accompagné")

    # Nettoyage colonnes utilitaires avant push
    df = df.drop(columns=["date_utc", "date_only"])

    # ── Préservation des labels de clustering ─────────────────────────────────
    try:
        old = pd.read_sql(
            "SELECT id, cluster, cluster_name FROM activities_enriched",
            engine,
        )
        if not old.empty and "cluster" in old.columns:
            df = df.merge(old, on="id", how="left")
            n_restored = int(df["cluster"].notna().sum())
            print(f"  cluster/cluster_name préservés : {n_restored} sorties")
    except Exception as e:
        print(f"  (pas de cluster préexistant : {e.__class__.__name__})")

    # Push Postgres
    print("\nPush activities_enriched...")
    df.to_sql("activities_enriched", engine, if_exists="replace", index=False)
    print(f"OK: activities_enriched ({len(df)} lignes, {len(df.columns)} colonnes)")

    # Récap
    new_cols = [c for c in df.columns if c.startswith(("vol_", "n_runs_", "acwr_",
                                                        "monotony_", "pace_last_",
                                                        "days_since_", "mean_days_since_",
                                                        "ewma_dsl_"))]
    new_cols += ["pause_ratio", "elev_per_km",
                 "solar_elev", "sun_load", "T_x_sun",
                 "is_accompagne"]
    print(f"\nColonnes ajoutées : {new_cols}")
    print("\nStats des nouvelles features de reprise :")
    reprise_cols = [c for c in df.columns if c.startswith(("mean_days_since_", "ewma_dsl_"))]
    print(df[reprise_cols].describe().round(2))


if __name__ == "__main__":
    main()
