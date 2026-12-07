# src/16c_rename.py
import os
from dotenv import load_dotenv
from sqlalchemy import create_engine
import pandas as pd

load_dotenv()
engine = create_engine(os.environ["DATABASE_URL"].replace("postgres://", "postgresql://", 1))

NAME_MAP = {
    0: "Sortie accompagnée",
    2: "Reprise après pause",
    3: "Footing estival modéré",
    4: "Longue diurne en forme",
    5: "Vallonnée fraîche",
}

df = pd.read_sql("SELECT * FROM activities_enriched", engine)
df["cluster_name"] = df["cluster"].map(NAME_MAP)
df.to_sql("activities_enriched", engine, if_exists="replace", index=False)
print(df.groupby(["cluster", "cluster_name"]).size())