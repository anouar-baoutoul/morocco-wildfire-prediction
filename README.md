# 🔥 Prédiction des feux de forêt au Maroc

Classification de la **présence ou de l'absence d'un feu** à partir de la localisation, de la date et de la météo du jour.

Projet réalisé par **Adam TALIBI** et **Anouar BAOUTOUL**, **EMSI**, année universitaire 2026/2027.

---

## En bref

| | |
|---|---|
| **Tâche** | Classification binaire (`feu = 0` ou `feu = 1`) |
| **Données** | 22 788 observations, 2018–2025, 1 232 coordonnées distinctes |
| **Source des feux** | NASA FIRMS (provenance déclarée) |
| **Météo** | Open-Meteo Historical Weather API |
| **Modèle retenu** | Régression logistique pondérée par les classes (`standard_log1p_pluie`) |
| **Validation** | Chronologique : apprentissage 2018–2023, validation 2024, test 2025 |
| **Seuil** | 0,5 (fixé avant l'évaluation de 2025) |

### Résultats sur le test final (2025)

| Métrique | Modèle retenu | Référence (fréquence du train) |
|---|---:|---:|
| ROC-AUC | 0,5861 | 0,5000 |
| Average precision | 0,4117 | 0,3510 |
| Balanced accuracy | 0,5640 | 0,5000 |
| Précision | 0,4039 | 0,0000 |
| Rappel | 0,6345 | 0,0000 |
| F1 | 0,4936 | 0,0000 |

**Lecture.** Le modèle repère environ 63 feux sur 100, mais seulement 4 alertes sur 10 correspondent à un vrai feu. Son pouvoir de discrimination est modeste (ROC-AUC proche de 0,59). Ces résultats **ne valident pas un usage opérationnel** : voir la section [Limites](#️-limites).

---

## Données

- **22 788 observations**, **13 colonnes** dans le CSV source, **17 colonnes** dans la table préparée (avec traçabilité)
- **11 variables** après transformation dans le pipeline final
- Aucune valeur manquante après préparation

Répartition de la cible `feu` :

| Classe | Observations |
|---|---:|
| `feu = 0` | 14 761 |
| `feu = 1` | 8 027 |

> Ces proportions décrivent **notre échantillon** et ne représentent pas le risque réel d'incendie au Maroc.

### Découpage chronologique

| Ensemble | Période | Observations | `feu = 0` | `feu = 1` |
|---|---|---:|---:|---:|
| Entraînement | 2018–2023 | 17 904 | 11 582 | 6 322 |
| Validation | 2024 | 2 374 | 1 550 | 824 |
| Test | 2025 | 2 510 | 1 629 | 881 |

Le découpage est fait **avant** toute transformation apprise. Les partitions aléatoires et le k-fold stratifié sont examinés uniquement à l'intérieur du train et ne remplacent pas ce protocole.

---

## Méthode

### 1. Collecte et enrichissement météo
- Les valeurs météo manquantes (21 106 observations) sont complétées via Open-Meteo à partir de la latitude, de la longitude et de la date.
- Variables : température maximale, précipitations, vent maximal, humidité relative moyenne (moyenne des 24 valeurs horaires UTC).
- Les valeurs déjà présentes dans le fichier source sont conservées.
- Une vérification sur 24 observations complètes (2018–2025) contrôle la concordance.
- Les URL et réponses de l'API sont archivées pour la traçabilité.

### 2. Nettoyage et contrôle géographique
- Outils : Pandas, NumPy, Shapely, PyProj.
- Contrôles : types, dates, valeurs manquantes, doublons (aucun), cohérence des mesures.
- Contrôle géographique contre un contour de référence du Maroc : 22 219 observations à l'intérieur, **569 en bordure** (34 coordonnées distinctes, conservées car les coordonnées sont arrondies à 0,1°).

### 3. Fusion observations / météo
Jointure validée en `one_to_one` : 100 % de couverture, aucune perte ni duplication de ligne, aucune valeur source modifiée.

### 4. Valeurs manquantes (comparaison exploratoire)
Comparaison de constante, moyenne, médiane, mode, KNN (3 voisins) et régression itérative (BayesianRidge) sur des copies, avec environ 5 % de cellules météo masquées artificiellement. L'effectif d'évaluation est petit (12 cellules par variable) : la comparaison est indicative. La cible n'est jamais imputée.

### 5. Valeurs atypiques et transformations
Z-score, IQR, Isolation Forest, LOF, distance KNN. Toutes les observations météo physiquement plausibles sont conservées. Pour les précipitations, Q1 = Q3 = 0 : la règle IQR signalerait les 3 825 pluies positives, donc aucun capping automatique n'est appliqué.

### 6. Mise à l'échelle et encodage
- Quatre scalers comparés : MinMax, MaxAbs, Robust, Standard (paramètres appris sur le train uniquement).
- Saison encodée en OneHot (trois colonnes, une saison de référence). L'humidité reste continue.

### 7. Variables construites
- `saison` à partir de la date
- `jour_sin` et `jour_cos` (cycle annuel, années bissextiles prises en compte)
- `log1p(precipitation_sum)`

Le pipeline reçoit **7 colonnes brutes** : `lat_c`, `lon_c`, `acq_date`, `temperature_2m_max`, `precipitation_sum`, `wind_speed_10m_max`, `humidite_moy`.

### 8. Sélection exploratoire et PCA
SelectKBest et PCA (7 composantes, environ 95,78 % de variance) sont exportées pour comparaison mais **ne sont pas utilisées** dans le pipeline final.

---

## Modélisation

**Sept configurations** de prétraitement sont comparées sur 2024 (aucune échelle, Standard, MinMax, MaxAbs, Robust sur pluie brute, puis Standard et Robust avec `log1p(pluie)`). Le choix repose sur l'average precision de validation, puis la ROC-AUC en cas d'égalité.

Configuration retenue : **`standard_log1p_pluie`**, soit `log1p` de la pluie, imputation par médiane, standardisation, encodage de la saison et régression logistique pondérée. Sur 2024 : average precision **0,4033**, ROC-AUC **0,5880**.

Le choix est figé avant le test de 2025, sans réentraînement sur la validation.

### Expériences préliminaires
Les notebooks 02 et 03 contiennent Random Forest, SVM calibré et XGBoost (GridSearchCV, 27 configurations, 3 plis, critère F1). Ils utilisent **un autre découpage** (apprentissage 2018–2021, test 2022–2025) : leurs scores ne sont **pas comparables** à ceux du pipeline évalué sur 2025.

---

## Structure du dépôt

```text
morocco-wildfire-prediction/
├── Analyse_et_Modelisation/
│   ├── 01_Collecte_Nettoyage_Fusion.ipynb
│   ├── 02_Feature_Engineering_et_Split.ipynb
│   ├── 03_Modelisation.ipynb
│   ├── 04_Preparation_Donnees.ipynb      ← point de départ
│   ├── preparer_donnees.py
│   ├── requirements.txt
│   ├── data/
│   └── resultats/
├── Preparation_Donnees/
│   ├── pipeline_pretraitement.py
│   ├── comparaisons.py
│   ├── aberrants.py
│   ├── verifier_resultats.py
│   ├── GUIDE_PRETRAITEMENT.md
│   └── resultats/
├── pyproject.toml
├── uv.lock
└── README.md
```

### Principales sorties (`Preparation_Donnees/resultats/`)

| Fichier | Contenu |
|---|---|
| `pipeline_complet.joblib` | Imputation, scaler, encodage et modèle dans un seul objet |
| `X_*_pretraite.csv`, `y_*.csv` | Matrices transformées et cibles (train, validation, test) |
| `predictions_test.csv` | Cible observée, score et classe prédite sur 2025 |
| `comparaison_validation.csv`, `evaluation_test_final.csv` | Comparaison des configurations et évaluation finale |
| `rapport_application.json` | Configuration retenue, métriques, versions, SHA-256 de la source |
| `verification_resultats.json` | Vérification indépendante des exports |

`id_observation` sert uniquement à l'alignement et ne doit pas être utilisé comme prédicteur. Le module `pipeline_pretraitement.py` doit rester accessible à Python pour recharger le pipeline.

---

## Installation et utilisation

Python 3.13 ou version compatible avec `pyproject.toml`.

```bash
git clone https://github.com/anouar-baoutoul/morocco-wildfire-prediction.git
cd morocco-wildfire-prediction
uv sync --locked
```

Reproduire le traitement (sans nouvelle requête météo) :

```bash
uv run python Preparation_Donnees/pipeline_pretraitement.py
uv run python Preparation_Donnees/verifier_resultats.py
```

Ou ouvrir `Analyse_et_Modelisation/04_Preparation_Donnees.ipynb`, choisir l'environnement `.venv` et exécuter les cellules dans l'ordre.

### Reproductibilité
La vérification contrôle la conservation de la source, l'alignement des 22 788 observations, l'identité des matrices exportées avec le pipeline, et l'identité des prédictions après sauvegarde et rechargement.

Une archive séparée, `Dossier_Justificatif_EMSI_3_Etapes.zip`, regroupe les données initiales et complétées, les scripts, les 6 212 réponses API en cache, les journaux d'exécution et un manifeste SHA-256.

---

## ⚠️ Limites

- **Horizon de prévision non défini** : la météo du jour de la cible (par exemple la température maximale) n'est pas connue au début de cette journée.
- **Construction des exemples `feu = 0` non documentée**, ainsi que le capteur et les filtres de qualité FIRMS.
- **Probabilités non calibrées** sur la prévalence réelle des incendies.
- **Pas de validation spatiale** : certains lieux apparaissent à la fois à l'entraînement et au test.
- **Pas de variables temporelles glissantes** (cumul de pluie sur 7 jours, jours sans pluie, etc.).
- **Pas d'occupation du sol** (forêt, agriculture, zone urbaine).
- **Surface brûlée** : la régression nécessite une variable cible absente de la base actuelle.

---

## Perspectives

1. Définir l'horizon de prévision et utiliser uniquement des variables connues à l'avance.
2. Ajouter des variables glissantes sur plusieurs jours.
3. Croiser avec l'occupation du sol.
4. Mettre en place une validation spatiale.
5. Calibrer les probabilités et ajuster le seuil selon le coût des fausses alertes.

---

## Sources

- [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/country/) et [description VIIRS](https://firms.modaps.eosdis.nasa.gov/content/descriptions/FIRMS_VIIRS_Firehotspots.html)
- [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) et [conditions d'utilisation](https://open-meteo.com/en/terms)
- [geoBoundaries MAR ADM0](https://www.geoboundaries.org/api/current/gbOpen/MAR/ADM0/) : version `9469f09`, identifiant `MAR-ADM0-5654995`, source OpenStreetMap / Wambacher, licence [ODbL](https://www.openstreetmap.org/copyright)

## Technologies

Python, Pandas, NumPy, Scikit-learn, Matplotlib, Jupyter, Shapely, PyProj, Open-Meteo API, uv.

## Auteurs

**Adam TALIBI** et **Anouar BAOUTOUL**, EMSI, 2026/2027.
