# StravAnalytics

Dashboard full-stack data science analysant mes données de course Strava, et prolongé en
projet académique **TZ à l'UTC Compiègne** (6 ECTS, encadré par M. Benjamin Quost,
filière IAD, semestre A26).

Résultats principaux : **51 % de la variance** de ma pace instantanée expliquée par un
modèle mixte linéaire (vs 25 % en version naïve), avec deux découvertes documentées :
l'interaction **température × ensoleillement** comme vraie chaleur ressentie, et un flag
**course accompagnée** auto-détecté sur les descriptions Strava.

## Live demo

👉 **[stravanalytics.slaskibert.fr](https://stravanalytics.slaskibert.fr)** (self-hosted sur VPS OVH via Coolify)

⚠️ Bug connu sur Firefox 155 (compression zstd HTTP/3). Utiliser Chrome ou Edge en attendant.

## Résultats principaux

### Question scientifique TZ

> Comment l'allure instantanée en course s'explique-t-elle par le contexte local
> et l'état d'avancement dans la sortie ?

### Décomposition de la variance (modèle mixte par-km)

| Composante | Part de la variance totale |
|---|---|
| Features (T°, forme, distance, pente, ensoleillement, accompagnée) | **51 %** |
| Forme du jour résiduelle (effet aléatoire sortie) | 24 % |
| Bruit intra-sortie | 24 % |

σ total pace instantanée = 39 s/km, basé sur 592 km dans 91 sorties.

### 3 découvertes scientifiques

- **Interaction thermo-solaire** : la T° de l'air seule n'explique pas le ralentissement
  en été ; c'est l'interaction T × élévation solaire géométrique qui porte le signal.
  25 °C à 22 h ≠ 25 °C à 14 h. Modèle par-sortie : ΔR²_adj = +0.10 (p < 10⁻⁴).

- **Flag course accompagnée auto-détecté** : règle hybride (regex description +
  exclusion `au vélo` + seuil pace ≥ 6 min/km). 14 sorties flaggées sur 134,
  effet marginal +70 s/km dans le modèle mixte (p < 10⁻¹⁴). Divise par 2 la
  part de "forme du jour non expliquée" (de 50 % à 24 %).

- **Negative split confirmé statistiquement** : accélération systématique de
  -24 s/km entre le 1er et le dernier km (p ≈ 10⁻¹⁴), robuste au contrôle de la T°,
  distance, pente et contexte social.

### Démarche méthodologique

- **Calibration Monte Carlo du seuil de bruit** : 100 tirages d'une variable
  gaussienne aléatoire pour poser un critère de significativité honnête
  (ΔR²_adj > 0.06 = vraie découverte, en-dessous = indistinguable du hasard).
- **Identification et exclusion des fuites de données** : moving_time,
  max_speed, suffer_score — gains apparents mais tautologiques, exclus
  volontairement du modèle final.
- **Règle de détection reproductible** plutôt qu'annotation manuelle pour le
  flag accompagnée : automatisable sur futures sorties, validable par
  inspection des cas limites.

Détails complets dans `docs/journal.md` et `docs/notes/`.

## Stack technique

- **Data** : Python 3.10, Pandas, Scikit-learn, StatsMoldels (MixedLM, OLS),
  Pyarrow (Parquet)
- **Modélisation** : OLS par-sortie, Mixed Linear Model par-km avec random intercept
  sur `activity_id`, décomposition de variance en 4 blocs
- **Pipeline reproductible** : fetch Strava → clean → descriptions → migrate → streams
  → km_table → enrich, orchestré par `src/refresh_pipeline.py`
- **Base** : PostgreSQL 18 (tables agrégées), Parquet local (streams bruts)
- **Dashboard** : Streamlit multi-pages avec `st.navigation`, Plotly, Folium
- **Infra** : VPS OVH + Coolify + Docker + domaine `slaskibert.fr`
- **Enrichissement externe** : Open-Meteo API (météo historique)

## Structure du projet

```
StravAnalytics/
├── src/
│   ├── auth.py                  # OAuth2 Strava
│   ├── fetch.py                 # Récupération activités (SummaryActivity → CSV)
│   ├── fetch_descriptions.py    # Récupération descriptions (DetailedActivity, incrémental)
│   ├── clean.py                 # Filtrage Run + enrichissement météo
│   ├── migrate_csv_to_pg.py     # Sync CSV → Postgres
│   ├── fetch_streams.py         # Streams par activité (Parquet local)
│   ├── build_km_table.py        # Agrégation par-km → Postgres
│   ├── enrich_features.py       # Features (volumes glissants, sun_load, is_accompagne, …)
│   └── refresh_pipeline.py      # Orchestrateur
├── notebooks/
│   ├── 01-06                    # Nettoyage, exploration, vérifs, ACP, heatmap
│   ├── 07_regression_multiple   # Modèle OLS par-sortie (découverte T × sun + is_accompagne)
│   ├── 08_mixed_model_par_km    # Modèle mixte + décomposition variance
│   ├── 09_boxplots_pace         # EDA boxplots pace vs features candidates
│   └── debug                    # Exploration systématique (Monte Carlo, fuites, interactions)
├── streamlit_app/
│   ├── app.py                   # Routing st.navigation
│   ├── utils.py                 # Load Postgres, format, constantes
│   └── pages/
│       ├── 1_Vue_générale.py
│       ├── 2_Distances.py
│       ├── 3_Carte.py
│       ├── 4_Activités.py
│       ├── 5_Détail.py          # Vue sortie unique + contexte météo-solaire
│       ├── 6_Analyse.py         # Résultats TZ + simulateur interactif
│       └── 7_Exploration.py     # Rythmes, saisonnalité, météo, dénivelé
├── docs/
│   ├── journal.md               # Journal de bord TZ (8 sessions)
│   ├── notes/                   # Notes de synthèse pour Quost + rapport debug
│   ├── biblio/                  # Fiches Zotero + synthèse scientifique
│   └── figures/                 # Figures générées pour rapport et dashboard
├── data/                        # Local (non versionné)
└── tunnel.ps1                   # Ouverture tunnel SSH vers Postgres du VPS
```

## Setup local

Prérequis : Python 3.10+, un compte Strava avec une app enregistrée, et un tunnel SSH
vers la base Postgres du VPS (ou une base Postgres locale).

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
source .venv/bin/activate   # Mac/Linux
pip install -r requirements.txt

# Copier .env.example en .env et remplir CLIENT_ID, CLIENT_SECRET, DATABASE_URL
cp .env.example .env

# Si tunnel SSH nécessaire (dev contre VPS prod) :
./tunnel.ps1
```

## Usage

```bash
# 1. Authentification OAuth Strava (une fois)
python src/auth.py

# 2. Pipeline complet (fetch → clean → descriptions → migrate → streams → km → enrich)
python src/refresh_pipeline.py

# 3. Lancer le dashboard
streamlit run streamlit_app/app.py
```

Pour relancer uniquement une étape (ex. après modification de `enrich_features.py`) :

```bash
python src/refresh_pipeline.py --only enrich
```

## Roadmap

### ✅ V2.1 — Terminé (automne 2026)

- [x] Pipeline reproductible fetch → clean → descriptions → migrate → streams → km → enrich
- [x] Table `activities_km` (agrégation par-km) et `activities_enriched` (features de forme)
- [x] Modèle OLS par-sortie : R²_adj = 0.52
- [x] Modèle mixte linéaire par-km : décomposition de variance 4 blocs
- [x] Features sun_load, T × sun, is_accompagne intégrées en base
- [x] Dashboard : pages Analyse et Exploration avec simulateur interactif
- [x] Bibliographie physio et méthodologique (5 refs principales)
- [x] Validation méthodologique Monte Carlo + identification fuites

### 🚧 TZ (fin A26) — En cours

- [ ] Rapport LaTeX (soutenance avant Noël)
- [ ] Biblio datasets Strava publics (Endomondo, Strava Metro, etc.)
- [ ] Random slopes sur `fraction_completed` (bonus modélisation)

### Court / moyen terme

- [ ] Automatisation du fetch via scheduler
- [ ] Détection automatique du type de séance (endurance / seuil / VMA)
- [ ] Score de forme sur 4 dernières semaines
- [ ] Flag "précision dégradée" pour tout segment < 200 m (ref De Cock 2023)
- [ ] Internationalisation FR/EN

### Long terme

- [ ] Commentaire IA sur la situation actuelle (LLM)
- [ ] Multi-utilisateurs (authentification, tokens personnalisés)
- [ ] Suggestions de sorties types pour la prochaine semaine

## Contexte académique

Ce projet fait l'objet d'une **TZ** (unité de valeur UTC pour un projet personnel
encadré, 6 ECTS PSF/CS), encadré par M. Benjamin Quost (filière IAD). Rendu attendu
avant Noël 2026 :

- Rapport technique
- Soutenance devant M. Quost et un second examinateur
- Dashboard utilisable comme démonstration

Journal de bord dans `docs/journal.md`, synthèse biblio dans `docs/biblio/synthesis.md`.
