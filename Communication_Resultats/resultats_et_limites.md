# Résultats de la comparaison des modèles

## Protocole

Les quatre candidats utilisent les mêmes entrées météo, date et coordonnées. Les hyperparamètres sont réglés dans deux fenêtres temporelles internes (2022 puis 2023). Le meilleur candidat est sélectionné selon l'average precision sur 2024. Le seuil maximisant le F1 est choisi sur 2024. Le test 2025 n'intervient qu'après ces choix.

## Choix du modèle

La régression logistique est retenue selon l'average precision sur 2024 : **0,4037**. XGBoost est très proche (**0,4029**), puis le SVM linéaire (**0,4022**) et Random Forest (**0,4005**). Les différences sont faibles ; on ne peut pas prétendre que la régression logistique domine nettement ces données.

| Modèle | AP validation 2024 | ROC-AUC validation 2024 | F1 au seuil 0,5 |
|---|---:|---:|---:|
| Régression logistique | 0,4037 | 0,5881 | 0,071 |
| XGBoost | 0,4029 | 0,5893 | 0,071 |
| SVM linéaire | 0,4022 | 0,5871 | 0,058 |
| Random Forest | 0,4005 | 0,5855 | 0,452 |

La recherche choisit une régression logistique avec `C=0.1` et sans pondération de classes. Ses scores probabilistes classent légèrement mieux les exemples selon l'average precision, mais le seuil standard de 0,5 détecte très peu de positifs. Le seuil retenu sur 2024 est donc **0,308** pour maximiser le F1.

## Test final 2025

| Mesure | Résultat |
|---|---:|
| ROC-AUC | 0,5865 |
| Average precision | 0,4121 |
| Average precision de référence (prévalence) | 0,3510 |
| Seuil fixé par validation 2024 | 0,3084 |
| Précision | 0,3877 |
| Rappel | 0,8468 |
| F1 | 0,5319 |
| Balanced accuracy | 0,5618 |

À ce seuil, le modèle retrouve une grande partie des étiquettes positives, au prix de nombreuses fausses alertes. Le gain de classement sur la référence est réel mais modeste ; le modèle ne doit pas être décrit comme très performant ni prêt pour une alerte opérationnelle.

La matrice contient 746 vrais positifs, 135 faux négatifs, 1 178 faux positifs et 451 vrais négatifs. Ainsi, le rappel élevé vient avec beaucoup d'exemples négatifs classés à tort dans la classe positive.

## Interprétation et précautions

- L'importance par permutation est calculée sur 2024 et rangée dans `Optimisation_Modeles/resultats/importance_permutation_validation.csv`. Elle montre la variation de performance associée au mélange d'une variable ; elle n'établit pas une cause.
- La cible est une étiquette du jeu fourni. La provenance détaillée des exemples `feu=0` et la confirmation du caractère forestier des détections restent à documenter.
- Les variables météo sont celles de la journée associée à la cible. L'expérience est rétrospective et ne démontre pas une prévision avant le départ du feu.
- Certains lieux peuvent apparaître dans le train et le test. La généralisation vers des lieux inédits n'est pas mesurée par le protocole temporel courant.
- Les probabilités ne sont pas calibrées sur la fréquence réelle des feux au Maroc.

## Fichiers à montrer

- `Optimisation_Modeles/resultats/comparaison_validation_modeles.csv`
- `Optimisation_Modeles/resultats/optimisation_cv.csv`
- `Optimisation_Modeles/resultats/evaluation_test_finale.csv`
- `Optimisation_Modeles/resultats/evaluation_test.png`
- `Optimisation_Modeles/resultats/importance_variables.png`
- `Communication_Resultats/carte_test_2025.png`
- `Deploiement/app.py`
