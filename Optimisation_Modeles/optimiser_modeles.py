"""Compare four classifiers with chronological tuning and a sealed 2025 test."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, confusion_matrix,
    f1_score, precision_recall_curve, precision_score, recall_score,
    roc_auc_score, roc_curve,
)
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from Preparation_Donnees import pipeline_pretraitement as prep  # noqa: E402

OUT = Path(__file__).resolve().parent / "resultats"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42


def create_pipeline(kind: str) -> Pipeline:
    """Pipeline accepts the same seven raw columns as the preparation pipeline."""
    scale = kind in {"LogisticRegression", "SVM"}
    numeric = Pipeline([
        ("imputation", SimpleImputer(strategy="median")),
        ("scaling", StandardScaler() if scale else "passthrough"),
    ])
    categorical = Pipeline([
        ("imputation", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False)),
    ])
    transform = ColumnTransformer([
        ("num", numeric, prep.NUMERIQUES),
        ("cat", categorical, ["saison"]),
    ])
    if kind == "LogisticRegression":
        classifier = LogisticRegression(max_iter=3000, random_state=SEED)
    elif kind == "RandomForest":
        classifier = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=1)
    elif kind == "XGBoost":
        classifier = XGBClassifier(
            n_estimators=300, random_state=SEED, n_jobs=1,
            eval_metric="logloss", verbosity=0,
        )
    elif kind == "SVM":
        classifier = LinearSVC(dual="auto", max_iter=5000, random_state=SEED)
    else:
        raise ValueError(f"Modèle inconnu : {kind}")
    return Pipeline([
        ("features", FunctionTransformer(prep.construire_caracteristiques, validate=False,
                                          kw_args={"log_pluie": True})),
        ("preparation", transform),
        ("modele", classifier),
    ])


def temporal_cv(train: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    years = pd.to_datetime(train["acq_date"]).dt.year.to_numpy()
    folds = []
    for year in (2022, 2023):
        before = np.flatnonzero(years < year)
        after = np.flatnonzero(years == year)
        if not len(before) or not len(after):
            raise ValueError(f"Fenêtre temporelle incomplète pour {year}.")
        folds.append((before, after))
    return folds


def best_f1_threshold(y_true: pd.Series, probability: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, probability)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[int(np.nanargmax(f1))])


def metrics(y_true: pd.Series, probability: np.ndarray, threshold: float) -> dict:
    predicted = (probability >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "average_precision": float(average_precision_score(y_true, probability)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "rappel": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "seuil": float(threshold),
    }


def main() -> None:
    data, _ = prep.charger_nettoyer()
    sets = prep.repartir(data)
    train, validation, test = (sets[k] for k in ("train", "validation", "test"))
    x_train, y_train = train[prep.ENTREES], train.feu
    x_valid, y_valid = validation[prep.ENTREES], validation.feu
    folds = temporal_cv(train)
    grids = {
        "LogisticRegression": {"modele__C": [0.1, 1.0, 10.0], "modele__class_weight": [None, "balanced"]},
        "RandomForest": {
            "modele__max_depth": [None, 12],
            "modele__min_samples_leaf": [2, 8],
            "modele__max_features": ["sqrt"],
            "modele__class_weight": ["balanced_subsample"],
        },
        "XGBoost": {
            "modele__n_estimators": [150, 300],
            "modele__max_depth": [3, 5],
            "modele__learning_rate": [0.05],
            "modele__min_child_weight": [3],
            "modele__subsample": [0.8],
            "modele__colsample_bytree": [0.8],
        },
        "SVM": {"modele__C": [0.1, 1.0], "modele__class_weight": [None, "balanced"]},
    }
    search_summaries = []
    validation_results = []
    fitted = {}
    for name, grid in grids.items():
        print(f"Optimisation chronologique : {name}", flush=True)
        search = GridSearchCV(
            create_pipeline(name), grid, scoring="average_precision", cv=folds,
            refit=True, n_jobs=1, return_train_score=False, error_score="raise",
        )
        search.fit(x_train, y_train)
        model = search.best_estimator_
        if name == "SVM":
            # Tune SVM ranking with its decision scores, then calibrate on train only.
            model = CalibratedClassifierCV(model, method="sigmoid", cv=2, ensemble=False)
            model.fit(x_train, y_train)
        probability = model.predict_proba(x_valid)[:, 1]
        search_summaries.append({
            "modele": name,
            "average_precision_cv": float(search.best_score_),
            "parametres": json.dumps(search.best_params_, ensure_ascii=False),
        })
        validation_results.append({"modele": name, **metrics(y_valid, probability, 0.5)})
        fitted[name] = model
    pd.DataFrame(search_summaries).to_csv(OUT / "optimisation_cv.csv", index=False, encoding="utf-8-sig")
    valid_df = pd.DataFrame(validation_results).sort_values(
        ["average_precision", "roc_auc"], ascending=False
    ).reset_index(drop=True)
    valid_df.to_csv(OUT / "comparaison_validation_modeles.csv", index=False, encoding="utf-8-sig")
    chosen_name = str(valid_df.loc[0, "modele"])
    chosen = fitted[chosen_name]
    valid_probability = chosen.predict_proba(x_valid)[:, 1]
    threshold = best_f1_threshold(y_valid, valid_probability)

    # 2025 is read only after model and threshold selection are frozen.
    x_test, y_test = test[prep.ENTREES], test.feu
    test_probability = chosen.predict_proba(x_test)[:, 1]
    test_metrics = metrics(y_test, test_probability, threshold)
    test_metrics.update({
        "modele": chosen_name,
        "baseline_average_precision": float(y_test.mean()),
        "nombre_test": int(len(y_test)),
        "annee_test": 2025,
    })
    (OUT / "evaluation_test_finale.json").write_text(
        json.dumps(test_metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pd.DataFrame([test_metrics]).to_csv(OUT / "evaluation_test_finale.csv", index=False, encoding="utf-8-sig")
    cm = confusion_matrix(y_test, test_probability >= threshold, labels=[0, 1])
    pd.DataFrame(cm, index=["réel_0", "réel_1"], columns=["prédit_0", "prédit_1"]).to_csv(
        OUT / "matrice_confusion_test.csv", encoding="utf-8-sig"
    )

    # Export probabilities and inputs to support a local demonstration.
    predictions = test[["lat_c", "lon_c", "acq_date", "feu"]].copy()
    predictions["score_modele"] = test_probability
    predictions["prediction"] = (test_probability >= threshold).astype(int)
    predictions.to_csv(OUT / "predictions_test.csv", index=False, encoding="utf-8-sig")
    joblib.dump(chosen, OUT / "meilleur_pipeline.joblib")
    metadata = {
        "modele": chosen_name, "seuil_f1_validation_2024": threshold,
        "annees_train": "2018-2023", "annee_validation": 2024, "annee_test": 2025,
        "selection": "average_precision sur validation 2024 après réglage sur les fenêtres 2022 et 2023",
        "variables_entree_brutes": prep.ENTREES,
        "limites": [
            "La météo décrit la journée associée à l'étiquette : expérience rétrospective, pas alerte avant feu.",
            "Les exemples feu=0 et le caractère forestier des détections restent à documenter.",
            "Les lieux du test peuvent aussi apparaître dans l'entraînement.",
            "Le seuil optimise le F1 sur 2024 et les probabilités ne sont pas calibrées sur le risque réel.",
        ],
        "test_2025": test_metrics,
    }
    (OUT / "rapport_modelisation.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Curves and confusion matrix for the final held-out test.
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    fpr, tpr, _ = roc_curve(y_test, test_probability)
    axes[0].plot(fpr, tpr, label=f"{chosen_name} (AUC {test_metrics['roc_auc']:.3f})")
    axes[0].plot([0, 1], [0, 1], "--", color="gray")
    axes[0].set(xlabel="Taux de faux positifs", ylabel="Taux de vrais positifs", title="Courbe ROC - test 2025")
    axes[0].legend()
    precision, recall, _ = precision_recall_curve(y_test, test_probability)
    axes[1].plot(recall, precision, label=f"AP {test_metrics['average_precision']:.3f}")
    axes[1].axhline(y_test.mean(), linestyle="--", color="gray", label=f"Base {y_test.mean():.3f}")
    axes[1].set(xlabel="Rappel", ylabel="Précision", title="Précision-rappel - test 2025")
    axes[1].legend()
    axes[2].imshow(cm, cmap="Blues")
    axes[2].set(xticks=[0, 1], yticks=[0, 1], xticklabels=["0", "1"], yticklabels=["0", "1"],
                xlabel="Prédit", ylabel="Réel", title=f"Matrice de confusion (seuil {threshold:.3f})")
    for (i, j), value in np.ndenumerate(cm):
        axes[2].text(j, i, str(value), ha="center", va="center", color="black")
    fig.tight_layout()
    fig.savefig(OUT / "evaluation_test.png", dpi=180)
    plt.close(fig)

    # Interpretable validation-based permutation importance; never used to select the model.
    importance = permutation_importance(
        chosen, x_valid, y_valid, scoring="average_precision", n_repeats=5,
        random_state=SEED, n_jobs=1,
    )
    imp = pd.DataFrame({"variable": prep.ENTREES,
                        "importance_moyenne": importance.importances_mean,
                        "ecart_type": importance.importances_std}).sort_values("importance_moyenne", ascending=False)
    imp.to_csv(OUT / "importance_permutation_validation.csv", index=False, encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(imp.variable[::-1], imp.importance_moyenne[::-1], xerr=imp.ecart_type[::-1], color="#c2410c")
    ax.set(xlabel="Baisse moyenne de l'average precision après permutation", title="Importance des variables - validation 2024")
    fig.tight_layout()
    fig.savefig(OUT / "importance_variables.png", dpi=180)
    plt.close(fig)

    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
