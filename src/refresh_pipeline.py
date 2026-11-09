"""
Orchestration de la pipeline StravAnalytics.

Enchaîne, dans l'ordre :
  1. fetch.py            → actualise les CSV depuis l'API Strava
  2. fetch_descriptions  → récupère les descriptions (incrémental)
  3. clean.py            → filtrage Run + météo
  4. migrate_csv_to_pg   → pousse les CSV vers Postgres (raw/clean/map)
  5. fetch_streams       → cache les streams des nouvelles activités (incrémental)
  6. build_km_table      → agrège streams → activities_km
  7. enrich_features     → calcule features de forme → activities_enriched

Chaque étape qui échoue stoppe la chaîne et affiche l'erreur.

Usage :
    python src/refresh_pipeline.py
    python src/refresh_pipeline.py --skip-fetch   # saute fetch + descriptions
    python src/refresh_pipeline.py --only enrich  # une seule étape
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

# Force UTF-8 pour stdout/stderr sur Windows (sinon cp1252 fait planter les ▶ ✓ etc.)
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent

# S'assurer que les dossiers d'écriture existent (utile en prod Docker)
(ROOT / "data").mkdir(exist_ok=True)
(ROOT / "data" / "streams").mkdir(exist_ok=True)

# Env pour les subprocess : force UTF-8 côté Python ET côté Windows console
SUBPROCESS_ENV = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}

STEPS = [
    ("fetch",        [sys.executable, "-u", "src/fetch.py"],              "Récupération API Strava"),
    ("descriptions", [sys.executable, "-u", "src/fetch_descriptions.py"], "Descriptions détaillées (incrémental)"),
    ("clean",        [sys.executable, "-u", "src/clean.py"],              "Filtrage Run + enrichissement météo"),
    ("migrate",      [sys.executable, "-u", "src/migrate_csv_to_pg.py"],  "CSV → Postgres (raw/clean/map)"),
    ("streams",      [sys.executable, "-u", "src/fetch_streams.py"],      "Streams par activité"),
    ("km_table",     [sys.executable, "-u", "src/build_km_table.py"],     "Agrégation par km"),
    ("enrich",       [sys.executable, "-u", "src/enrich_features.py"],    "Features de forme"),
]


def run_step(name, cmd, label):
    print(f"\n{'='*70}")
    print(f"▶ {name.upper():<10} — {label}")
    print(f"  {' '.join(cmd)}")
    print("=" * 70)
    t0 = time.time()
    result = subprocess.run(cmd, cwd=ROOT, env=SUBPROCESS_ENV)
    dt = time.time() - t0
    if result.returncode != 0:
        print(f"\n✗ ÉCHEC étape '{name}' (code {result.returncode}), arrêt de la pipeline.")
        sys.exit(result.returncode)
    print(f"\n✓ OK en {dt:.1f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-fetch", action="store_true",
                    help="Saute fetch + descriptions (si tu as juste modifié enrich)")
    ap.add_argument("--only", choices=[s[0] for s in STEPS],
                    help="Lance une seule étape")
    args = ap.parse_args()

    t_start = time.time()

    if args.only:
        for name, cmd, label in STEPS:
            if name == args.only:
                run_step(name, cmd, label)
                break
    else:
        for name, cmd, label in STEPS:
            if args.skip_fetch and name in ("fetch", "descriptions"):
                print(f"\n⇢ SKIP {name}")
                continue
            run_step(name, cmd, label)

    print(f"\n{'='*70}")
    print(f"✓ PIPELINE COMPLÈTE en {time.time()-t_start:.1f}s")
    print("=" * 70)


if __name__ == "__main__":
    main()