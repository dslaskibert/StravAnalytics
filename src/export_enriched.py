import os, pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine
load_dotenv()
e = create_engine(os.environ["DATABASE_URL"].replace("postgres://", "postgresql://", 1))
pd.read_sql("SELECT * FROM activities_enriched", e).to_csv("activities_enriched.csv", index=False)
print("OK: activities_enriched.csv")