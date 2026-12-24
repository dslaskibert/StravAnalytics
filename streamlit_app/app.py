import os
import subprocess
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="StravAnalytics", page_icon="🏃", layout="wide")

page = st.navigation([
    st.Page("pages/1_Synthese.py", title="Synthèse", icon=":material/summarize:", default=True),
    st.Page("pages/2_Exploration.py", title="Exploration", icon=":material/query_stats:"),
    st.Page("pages/3_Modeles.py", title="Modèles", icon=":material/function:"),
    st.Page("pages/4_Types_de_sorties.py", title="Types de sorties", icon=":material/category:"),
    st.Page("pages/5_Mes_sorties.py", title="Mes sorties", icon=":material/list_alt:"),
])


def lancer_pipeline():
    racine = Path(__file__).resolve().parents[1]
    try:
        return subprocess.run(
            [sys.executable, str(racine / "src" / "refresh_pipeline.py")],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            cwd=str(racine), timeout=1800,
        )
    except subprocess.TimeoutExpired:
        return None


# Outils réservés à l'usage local : STRAVANALYTICS_ADMIN=1 dans le .env, jamais en prod
if os.getenv("STRAVANALYTICS_ADMIN") == "1":
    with st.sidebar.expander("Administration"):
        if st.button("Vider le cache", width="stretch"):
            st.cache_data.clear()
            st.cache_resource.clear()
            st.rerun()
        if st.button("Actualiser depuis Strava", width="stretch"):
            with st.spinner("Pipeline en cours…"):
                resultat = lancer_pipeline()
            if resultat is None:
                st.error("La pipeline a dépassé 30 minutes.")
            elif resultat.returncode != 0:
                st.error("La pipeline a échoué.")
                st.code((resultat.stdout + "\n" + resultat.stderr)[-3000:])
            else:
                st.cache_data.clear()
                st.cache_resource.clear()
                st.success("Données à jour.")

page.run()
