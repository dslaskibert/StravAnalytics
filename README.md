# StravAnalytics

Qu'est-ce qui explique mon allure en course à pied ? Ce projet analyse mes sorties Strava avec des
modèles statistiques et présente les résultats dans un dashboard.

Projet personnel, prolongé en **TZ à l'UTC** (Compiègne, filière IAD, automne 2026), encadré par
M. Benjamin Quost.

**Démo : [stravanalytics.slaskibert.fr](https://stravanalytics.slaskibert.fr)**

## Résultats

Données : 142 sorties entre mai 2024 et décembre 2026. Le modèle principal est un modèle linéaire
mixte au kilomètre, ajusté sur 628 km issus de 97 sorties d'au moins 3 km complets.

| Composante | Part de la variance de l'allure |
|---|---|
| Expliquée par le contexte, l'avancement et la pente | **54 %** |
| Forme du jour (différences entre sorties non expliquées) | 23 % |
| Variations d'un kilomètre à l'autre non expliquées | 23 % |

**Ce qui ressort**

- **Courir accompagné : +80 s/km.** C'est l'effet le plus net.
- **Distance : +3,5 s/km par kilomètre de plus.** Plus la sortie est longue, plus je cours lentement.
- **Fin de sortie : −25 s/km en moyenne par rapport au début.** L'ampleur varie d'une sortie à
  l'autre (p = 0,002).
- **Pente : environ +5,5 s/km par point de pourcentage.**

**Ce que les données ne montrent pas**

- **Température × ensoleillement :** l'effet n'est plus détectable une fois les sorties accompagnées
  prises en compte.
- **Seuil mental à 5:00 min/km :** aucune preuve de deux groupes d'allures (test de Hartigan, p = 0,44).
- **Types de sorties :** la typologie décrit mes habitudes, mais n'améliore pas les modèles.

## Limites

- Les résultats portent sur un seul coureur et décrivent des associations, pas des causes.
- Une sortie est dite « accompagnée » si sa description mentionne quelqu'un, sans vélo, **et** si
  l'allure est d'au moins 6:00 min/km. Ce seuil utilise la variable à expliquer et gonfle l'effet.
  La page Modèles du dashboard montre ce que deviennent les résultats sans lui.
- Seules 15 sorties sont classées accompagnées, et celles sans description ne peuvent pas l'être.

## Dashboard

| Page | Contenu |
|---|---|
| Synthèse | La question, les résultats et les limites en un écran |
| Exploration | Progression, habitudes, distance, relief, météo, records |
| Modèles | Modèle par sortie et simulateur, modèle par kilomètre, robustesse, hypothèses testées |
| Types de sorties | Typologie des sorties (classification de Ward) et sa stabilité |
| Mes sorties | Liste, carte et détail de chaque sortie, comparée à l'allure attendue |

Les chiffres des modèles sont recalculés à partir de la base et gardés en cache 24 h. Ils peuvent donc
s'écarter un peu de ceux de ce README quand de nouvelles sorties arrivent.

## Stack

- **Analyse :** Python 3.10, pandas, statsmodels, scikit-learn, SciPy
- **Dashboard :** Streamlit, Plotly
- **Données :** API Strava, météo historique Open-Meteo, PostgreSQL, Parquet pour les streams
- **Hébergement :** Docker et Coolify sur un VPS OVH

## Structure

```
├── src/
│   ├── auth.py                 # Authentification Strava (OAuth2)
│   ├── fetch.py                # Récupération des activités
│   ├── fetch_descriptions.py   # Récupération des descriptions
│   ├── clean.py                # Nettoyage et météo
│   ├── migrate_csv_to_pg.py    # CSV vers PostgreSQL
│   ├── fetch_streams.py        # Données seconde par seconde
│   ├── build_km_table.py       # Agrégation par kilomètre
│   ├── enrich_features.py      # Variables de forme, de soleil et de contexte
│   └── refresh_pipeline.py     # Enchaîne toutes les étapes
├── notebooks/
│   ├── 01 à 06                 # Exploration, vérifications, ACP
│   ├── 07                      # Modèle par sortie
│   ├── 08                      # Modèle mixte par kilomètre
│   ├── 09 à 12                 # Boxplots, premiers clusterings, analyse de l'allure
│   ├── 14                      # Densité de reprise
│   ├── 15, 16, 16c             # Typologie des sorties
│   ├── 17                      # Accélération propre à chaque sortie
│   ├── 18, 20                  # Bimodalité, seuil de distance
│   ├── 19                      # Modèle par type de sortie
│   └── rapport, rapport_int    # Figures des rapports
├── streamlit_app/
│   ├── app.py                  # Navigation
│   ├── models.py               # Modèles affichés dans le dashboard
│   ├── utils.py                # Chargement, mise en forme, graphiques
│   └── pages/
├── data/                       # CSV des activités
├── Dockerfile
└── requirements.txt
```

## Installation

Il faut Python 3.10, une base PostgreSQL et une [application Strava](https://www.strava.com/settings/api).

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS, Linux
pip install -r requirements.txt
```

Crée ensuite un fichier `.env` à la racine :

```
STRAVA_CLIENT_ID=
STRAVA_CLIENT_SECRET=
STRAVA_ACCESS_TOKEN=
STRAVA_REFRESH_TOKEN=
STRAVA_TOKEN_EXPIRES_AT=
DATABASE_URL=postgresql://utilisateur:mot_de_passe@localhost:5432/stravanalytics

# Facultatif : affiche les outils d'administration. À ne pas activer sur un site public.
STRAVANALYTICS_ADMIN=1
```

## Utilisation

```bash
python src/auth.py                              # Première connexion : affiche les tokens à copier dans .env
python src/refresh_pipeline.py                  # Met à jour toutes les données
python src/refresh_pipeline.py --only enrich    # Relance une seule étape
streamlit run streamlit_app/app.py              # Lance le dashboard
```

La typologie n'est pas calculée par la pipeline : lance les notebooks 16 puis 16c pour la créer ou la
mettre à jour.

## Suite

- [x] Pipeline de données, de l'API Strava à PostgreSQL
- [x] Modèles par sortie et par kilomètre, tests de robustesse
- [x] Dashboard en 5 pages
- [ ] Rapport et soutenance de la TZ (janvier 2027)
- [ ] Mise à jour automatique des données
- [ ] Détection du type de séance (endurance, seuil, VMA)