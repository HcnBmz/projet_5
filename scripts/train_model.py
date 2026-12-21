import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, uniform
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, fbeta_score, make_scorer, roc_auc_score
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    TunedThresholdClassifierCV,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

# Permet d'importer 'app.transformers' depuis n'importe quel répertoire d'exécution
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.transformers import (
    ALL_INPUT_FEATURES,
    CAT_FEATURES_NATIVES,
    NUM_FEATURES_SCALED,
    TARGET,
    HierarchicalTargetEncoder,
)


def main():
    data_path = ROOT_DIR / "data" / "Z_final.csv"
    if not data_path.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {data_path}. Placez Z_final.csv dans le dossier data/."
        )

    print("1. Chargement du dataset Z_final.csv...")
    df = pd.read_csv(data_path, sep=None, engine="python")


    X = df[ALL_INPUT_FEATURES].copy()
    y = np.asarray(df[TARGET]).ravel()

    # Découpage stratifié 80% entraînement / 20% test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    print("2. Configuration du pipeline de prétraitement et de modélisation...")
    num_non_linear = Pipeline(
        [
            ("splines", SplineTransformer(n_knots=3, degree=2, include_bias=False)),
            ("scaler", StandardScaler()),
        ]
    )

    preprocessor_nonlinear = ColumnTransformer(
        transformers=[
            ("cat_hier", HierarchicalTargetEncoder(), CAT_FEATURES_NATIVES),
            ("num_splines", num_non_linear, NUM_FEATURES_SCALED),
        ],
        remainder="drop",
    )

    pipeline = Pipeline(
        [
            ("prep", preprocessor_nonlinear),
            ("clf", LogisticRegression(max_iter=2000, random_state=42)),
        ]
    )

    param_distributions = {
        "prep__cat_hier__smoothing": uniform(10.0, 25.0),
        "prep__cat_hier__max_clusters": list(range(2, 5)),
        "prep__num_splines__splines__n_knots": list(range(3, 5)),
        "clf__C": loguniform(1e-3, 1.0),
    }

    cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    f2_scorer = make_scorer(fbeta_score, beta=2)

    print("3. Recherche d'hyperparamètres (RandomizedSearchCV)...")
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_distributions,
        n_iter=25,
        scoring={"pr_auc": "average_precision", "roc_auc": "roc_auc"},
        refit="pr_auc",
        cv=cv_strategy,
        random_state=42,
        error_score="raise",
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    best_pipe = search.best_estimator_
    print(f"   -> Meilleurs paramètres : {search.best_params_}")

    print("4. Optimisation du seuil de décision (Score F2)...")
    tuned_clf = TunedThresholdClassifierCV(
        estimator=best_pipe,
        scoring=f2_scorer,
        cv=cv_strategy,
        n_jobs=-1,
    )
    tuned_clf.fit(X_train, y_train)
    opt_threshold = float(tuned_clf.best_threshold_)

    # Évaluation rapide sur le jeu de test
    y_proba_test = tuned_clf.predict_proba(X_test)[:, 1]
    y_pred_test = (y_proba_test >= opt_threshold).astype(int)
    print(f"   -> Seuil optimal (F2) : {opt_threshold:.4f}")
    print(f"   -> ROC-AUC Test : {roc_auc_score(y_test, y_proba_test):.4f}")
    print(f"   -> PR-AUC Test  : {average_precision_score(y_test, y_proba_test):.4f}")
    print(f"   -> Score F2 Test: {fbeta_score(y_test, y_pred_test, beta=2):.4f}")

    print("5. Préparation des données de référence SHAP et export...")
    prep = best_pipe.named_steps["prep"]
    X_bg_transformed = prep.transform(
        X_train.sample(min(100, len(X_train)), random_state=42)
    )

    artifact = {
        "tuned_model": tuned_clf,
        "base_pipeline": best_pipe,
        "best_params": search.best_params_,
        "threshold": opt_threshold,
        "background_transformed": X_bg_transformed,
        "feature_names_out": list(prep.get_feature_names_out()),
    }

    models_dir = ROOT_DIR / "models_ml"
    models_dir.mkdir(parents=True, exist_ok=True)
    output_path = models_dir / "modele_attrition_rh.joblib"

    joblib.dump(artifact, output_path)
    print(f"Succès ! Modèle exporté proprement dans : {output_path}")


if __name__ == "__main__":
    main()