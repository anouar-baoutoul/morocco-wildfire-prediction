# Démonstration locale

L'application Streamlit charge le pipeline complet sauvegardé dans `Optimisation_Modeles/resultats/` et demande les variables brutes en unités d'origine. La carte est dessinée depuis le GeoJSON local, sans tuiles externes ni accès réseau.

1. Depuis la racine, installer Streamlit dans l'environnement du projet : `python -m pip install -r Deploiement/requirements.txt`.
2. Générer le modèle et les résultats : `python Optimisation_Modeles/optimiser_modeles.py`.
3. Démarrer la démonstration : `python -m streamlit run Deploiement/app.py`.

L'interface affiche un score de classification, les métriques du test 2025 et une carte des observations de ce test. Elle précise que le score n'est pas une estimation calibrée du risque réel et que la météo de la journée ne permet pas de prétendre à une prévision anticipée.
