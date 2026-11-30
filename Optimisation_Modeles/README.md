# Optimisation et comparaison des modèles

Le script compare une régression logistique, Random Forest, XGBoost et un SVM linéaire à partir des mêmes sept variables brutes.
Les transformations sont intégrées à chaque pipeline et apprises uniquement sur les lignes d'entraînement.

## Protocole

- Entraînement final des candidats : 2018–2023.
- Réglage interne chronologique : entraînement jusqu'à 2021 puis validation 2022 ; entraînement jusqu'à 2022 puis validation 2023.
- Sélection du modèle : average precision sur 2024.
- Choix du seuil de classification : F1 maximal sur 2024.
- Évaluation unique du choix figé : 2025.

Lancer depuis la racine du dépôt :

```powershell
python Optimisation_Modeles/optimiser_modeles.py
```

## Résultats

Les artefacts sont écrits dans `resultats/` : tableaux d'optimisation et comparaison, rapport JSON, pipeline complet, prédictions test, matrice de confusion et courbes ROC/précision-rappel. L'importance par permutation est calculée sur la validation 2024 ; elle décrit l'influence sur le score, pas une causalité.

Le test 2025 ne sert ni au réglage ni au choix du seuil. L'expérience est rétrospective, car les variables météorologiques décrivent la journée de l'étiquette. Les négatifs et le caractère forestier des détections restent à documenter.
