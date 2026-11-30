"""Application Streamlit de démonstration du classifieur d'étiquettes."""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from Preparation_Donnees import pipeline_pretraitement as prep  # noqa: E402,F401
from Deploiement.carte import creer_carte  # noqa: E402

RESULTS = ROOT / "Optimisation_Modeles" / "resultats"
MODEL_PATH = RESULTS / "meilleur_pipeline.joblib"
REPORT_PATH = RESULTS / "rapport_modelisation.json"
PREDICTIONS_PATH = RESULTS / "predictions_test.csv"
BOUNDARY_PATH = ROOT / "Analyse_et_Modelisation" / "data" / "maroc.geojson"

st.set_page_config(page_title="Détection des feux au Maroc", page_icon="🔥", layout="wide")
st.title("Détection des étiquettes de feu — Maroc")
st.caption("Prototype de démonstration du projet de machine learning")

if not MODEL_PATH.exists() or not REPORT_PATH.exists():
    st.error("Le modèle optimisé est introuvable. Lancez d'abord optimiser_modeles.py depuis la racine du dépôt.")
    st.stop()

@st.cache_resource
def load_artifacts():
    return joblib.load(MODEL_PATH), json.loads(REPORT_PATH.read_text(encoding="utf-8"))

model, report = load_artifacts()
threshold = float(report["seuil_f1_validation_2024"])

st.info(
    "Le score estime la probabilité de reproduire l'étiquette feu=1 dans le jeu de données. "
    "La météo correspond à la journée saisie : cette démonstration ne prédit pas un feu à l'avance "
    "et le score n'est pas calibré sur le risque réel."
)

left, right = st.columns([1, 1])
with left:
    st.subheader("Évaluer une observation")
    with st.form("prediction"):
        lat = st.number_input("Latitude", min_value=-90.0, max_value=90.0, value=31.6, step=0.1)
        lon = st.number_input("Longitude", min_value=-180.0, max_value=180.0, value=-8.0, step=0.1)
        observed_date = st.date_input("Date observée", value=date(2025, 8, 1))
        temp = st.number_input("Température maximale (°C)", min_value=-20.0, max_value=60.0, value=35.0, step=0.5)
        rain = st.number_input("Précipitations (mm)", min_value=0.0, max_value=500.0, value=0.0, step=1.0)
        wind = st.number_input("Vent maximal (km/h)", min_value=0.0, max_value=250.0, value=20.0, step=1.0)
        humidity = st.number_input("Humidité moyenne (%)", min_value=0.0, max_value=100.0, value=35.0, step=1.0)
        submitted = st.form_submit_button("Calculer le score", type="primary")
    if submitted:
        row = pd.DataFrame([{
            "lat_c": lat, "lon_c": lon, "acq_date": pd.Timestamp(observed_date),
            "temperature_2m_max": temp, "precipitation_sum": rain,
            "wind_speed_10m_max": wind, "humidite_moy": humidity,
        }])
        score = float(model.predict_proba(row)[0, 1])
        st.metric("Score du modèle", f"{score:.1%}", help="Score de classification, non calibré comme risque réel.")
        st.write(f"Seuil de démonstration choisi sur 2024 : **{threshold:.3f}**")
        if score >= threshold:
            st.warning("L'observation est classée dans la classe feu=1 par le seuil retenu.")
        else:
            st.success("L'observation est classée dans la classe feu=0 par le seuil retenu.")

with right:
    st.subheader("Évaluation temporelle finale")
    final = report["test_2025"]
    a, b = st.columns(2)
    a.metric("ROC-AUC · 2025", f"{final['roc_auc']:.3f}")
    b.metric("Average precision · 2025", f"{final['average_precision']:.3f}")
    a.metric("Rappel · 2025", f"{final['rappel']:.3f}")
    b.metric("F1 · 2025", f"{final['f1']:.3f}")
    st.caption(f"Modèle : {report['modele']} · entraîné 2018–2023 · seuil choisi en 2024 · test 2025")

st.subheader("Répartition géographique des observations du test 2025")
if PREDICTIONS_PATH.exists() and BOUNDARY_PATH.exists():
    map_data = pd.read_csv(PREDICTIONS_PATH)
    fig = creer_carte(map_data, BOUNDARY_PATH)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    st.caption("Les points indiquent les lieux évalués ; la couleur montre la moyenne des scores aux dates observées.")
else:
    st.caption("La visualisation sera disponible après l'exécution de l'évaluation finale.")

with st.expander("Limites à présenter pendant la soutenance"):
    for limitation in report["limites"]:
        st.markdown(f"- {limitation}")
    st.markdown("Le cours de clustering relève de l'apprentissage non supervisé ; la prédiction de `feu` présentée ici est une classification supervisée.")
