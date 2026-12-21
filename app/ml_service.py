from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import shap
from app.transformers import ALL_INPUT_FEATURES

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / "models_ml" / "modele_attrition_rh.joblib"

# Les 7 variables leviers sur lesquelles un RH peut agir
ACTIONABLE_LEVERS = {
    "poste",
    "heures_supplementaires",
    "frequence_deplacement",
    "revenu_mensuel",
    "nb_formations_suivies",
    "distance_domicile_travail",
    "niveau_hierarchique_poste",
}

SCALING_BOUNDS = {
    "age": (18, 60),
    "nombre_experiences_precedentes": (0, 9),
    "annees_experience_totale": (0, 40),
    "satisfaction_employee_environnement": (1, 4),
    "note_evaluation_precedente": (1, 4),
    "niveau_hierarchique_poste": (1, 5),
    "satisfaction_employee_nature_travail": (1, 4),
    "satisfaction_employee_equipe": (1, 4),
    "satisfaction_employee_equilibre_pro_perso": (1, 4),
    "note_evaluation_actuelle": (3, 4),
    "augmentation_salaire_precedente": (11, 25),
    "nombre_participation_pee": (0, 3),
    "nb_formations_suivies": (0, 6),
    "distance_domicile_travail": (1, 29),
    "niveau_education": (1, 5),
    "note_evaluation_evol": (-1, 3),
}


def _recode_revenu(val: float) -> int:
    if val <= 2500:
        return 1
    elif val <= 5000:
        return 2
    elif val <= 10000:
        return 3
    return 4


def _recode_ratio(val: float) -> int:
    if val <= 0.2:
        return 1
    elif val <= 0.4:
        return 2
    elif val <= 0.6:
        return 3
    elif val <= 0.8:
        return 4
    return 5


def transform_raw_to_model_features(raw_data: dict) -> pd.DataFrame:
    """Convertit les 28 variables métier brutes en variables (_recod et _scaled) pour le modèle."""
    features = {
        "genre": raw_data["genre"],
        "statut_marital": raw_data["statut_marital"],
        "departement": raw_data["departement"],
        "poste": raw_data["poste"],
        "heures_supplementaires": raw_data["heures_supplementaires"],
        "domaine_etude": raw_data["domaine_etude"],
        "frequence_deplacement": raw_data["frequence_deplacement"],
        "revenu_mensuel_recod": _recode_revenu(raw_data["revenu_mensuel"]),
        "ratio_fixation_entreprise_recod": _recode_ratio(raw_data["ratio_fixation_entreprise"]),
        "ratio_fixation_poste_recod": _recode_ratio(raw_data["ratio_fixation_poste"]),
        "ratio_stabilite_management_recod": _recode_ratio(raw_data["ratio_stabilite_management"]),
        "ratio_annees_sans_promotion_recod": _recode_ratio(raw_data["ratio_annees_sans_promotion"]),
    }

    for col, (min_v, max_v) in SCALING_BOUNDS.items():
        scaled_val = (float(raw_data[col]) - min_v) / (max_v - min_v)
        features[f"{col}_scaled"] = float(np.clip(scaled_val, 0.0, 1.0))

    return pd.DataFrame([features])[ALL_INPUT_FEATURES]


class AttritionMLService:
    """Service singleton encapsulant le modèle champion et l'explainer SHAP."""

    def __init__(self):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Artéfact modèle introuvable : {MODEL_PATH}")

        artifact = joblib.load(MODEL_PATH)
        self.tuned_model = artifact["tuned_model"]
        self.base_pipeline = artifact["base_pipeline"]
        self.threshold = float(artifact["threshold"])
        self.background_transformed = artifact["background_transformed"]
        self.feature_names_out = artifact.get("feature_names_out", [])

        self.prep = self.base_pipeline.named_steps["prep"]
        self.clf = self.base_pipeline.named_steps["clf"]
        self.explainer = shap.LinearExplainer(self.clf, self.background_transformed)

    def _aggregate_shap_by_native_feature(self, shap_row: np.ndarray) -> dict[str, float]:
        """
        Regroupe les contributions SHAP des splines et rétablit exactement le nom
        de la variable métier native (sans suffixe _scaled, _recod ou _merged_scaled).
        """
        aggregated: dict[str, float] = {}
        for feat_out, val in zip(self.feature_names_out, shap_row):
            clean_name = feat_out.replace("cat_hier__", "").replace("num_splines__", "")
            clean_name = clean_name.replace("_merged_scaled", "")
            if "_scaled_sp_" in clean_name:
                clean_name = clean_name.split("_scaled_sp_")[0]
            elif clean_name.endswith("_scaled"):
                clean_name = clean_name[: -len("_scaled")]
            elif clean_name.endswith("_recod"):
                clean_name = clean_name[: -len("_recod")]

            aggregated[clean_name] = aggregated.get(clean_name, 0.0) + float(val)
        return aggregated

    def get_aggravating_levers(self, raw_data: dict) -> list[dict]:
        """
        Retourne uniquement les variables leviers (ACTIONABLE_LEVERS) qui ont un impact
        de majoration du risque de départ (impact_shap > 0) pour ce profil précis.
        """
        X_model = transform_raw_to_model_features(raw_data)
        X_trans = self.prep.transform(X_model)
        shap_vals = self.explainer.shap_values(X_trans)[0]
        agg_shap = self._aggregate_shap_by_native_feature(shap_vals)

        aggravating = [
            {
                "variable": var,
                "valeur_actuelle": raw_data[var],
                "impact_shap": round(val, 4),
            }
            for var, val in agg_shap.items()
            if var in ACTIONABLE_LEVERS and val > 0
        ]
        # Trie du facteur levier le plus pénalisant au moins pénalisant
        return sorted(aggravating, key=lambda item: item["impact_shap"], reverse=True)

    def predict_from_raw(self, raw_data: dict, top_n: int = 5) -> dict:
        """Exécute la prédiction et retourne le Top N des variables critiques SHAP."""
        X_model = transform_raw_to_model_features(raw_data)

        proba = float(self.tuned_model.predict_proba(X_model)[0, 1])
        decision = int(proba >= self.threshold)

        if proba >= max(0.50, self.threshold * 2):
            niveau_risque = "Critique"
        elif proba >= self.threshold:
            niveau_risque = "Élevé"
        else:
            niveau_risque = "Faible"

        X_trans = self.prep.transform(X_model)
        shap_vals = self.explainer.shap_values(X_trans)[0]
        agg_shap = self._aggregate_shap_by_native_feature(shap_vals)

        sorted_factors = sorted(
            agg_shap.items(), key=lambda item: abs(item[1]), reverse=True
        )[:top_n]

        top_facteurs = [
            {
                "variable": var,
                "impact_shap": round(val, 4),
                "direction": "Augmente le risque" if val > 0 else "Réduit le risque",
            }
            for var, val in sorted_factors
        ]

        return {
            "probabilite_depart": round(proba, 4),
            "decision_binaire": decision,
            "seuil_decision": round(self.threshold, 4),
            "niveau_risque": niveau_risque,
            "top_facteurs_critiques": top_facteurs,
        }


ml_service = AttritionMLService()