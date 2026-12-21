import pandas as pd
import numpy as np

from app.ml_service import (
    ACTIONABLE_LEVERS,
    ml_service,
    transform_raw_to_model_features,
)
from app.transformers import ALL_INPUT_FEATURES
from tests.conftest import SAMPLE_AT_RISK_RAW
from app.transformers import HierarchicalTargetEncoder

def test_transform_raw_to_model_features_structure():
    """Vérifie que les 28 variables brutes sont bien converties au format exact attendu par le modèle."""
    df_out = transform_raw_to_model_features(SAMPLE_AT_RISK_RAW)

    assert isinstance(df_out, pd.DataFrame)
    assert list(df_out.columns) == ALL_INPUT_FEATURES
    assert df_out.shape == (1, 28)
    # Vérifie les recodages attendus pour l'exemple (revenu 2200 -> tranche 1, ratio 0.75 -> tranche 4)
    assert df_out["revenu_mensuel_recod"].iloc[0] == 1
    assert df_out["ratio_annees_sans_promotion_recod"].iloc[0] == 4
    # Vérifie que les variables _scaled sont bien bornées dans [0, 1]
    assert 0.0 <= df_out["age_scaled"].iloc[0] <= 1.0

def test_predict_from_raw_output_and_shap():
    """Vérifie la cohérence de la prédiction et du Top N des facteurs SHAP."""
    result = ml_service.predict_from_raw(SAMPLE_AT_RISK_RAW, top_n=5)

    assert 0.0 <= result["probabilite_depart"] <= 1.0
    assert result["decision_binaire"] in (0, 1)
    assert result["niveau_risque"] in ("Faible", "Élevé", "Critique")
    assert len(result["top_facteurs_critiques"]) == 5

    for factor in result["top_facteurs_critiques"]:
        assert "variable" in factor
        assert "impact_shap" in factor
        assert factor["direction"] in ("Augmente le risque", "Réduit le risque")

def test_get_aggravating_levers_filters_strictly():
    """Vérifie que seuls les leviers actionnables à impact SHAP positif sont retenus."""
    levers = ml_service.get_aggravating_levers(SAMPLE_AT_RISK_RAW)

    assert len(levers) > 0
    for item in levers:
        assert item["variable"] in ACTIONABLE_LEVERS
        assert item["impact_shap"] > 0
        
def test_hierarchical_target_encoder_fit_and_transform():
    """Couvre fit(), transform() et get_feature_names_out() sur variables binaires et multi-modalités."""
    X_sample = pd.DataFrame(
        {
            "binaire": ["Oui", "Non", "Oui", "Non", "Oui", "Non", "Oui", "Non"],
            "multi": ["A", "A", "B", "B", "C", "C", "D", "D"],
        }
    )
    y_sample = np.array([1, 0, 1, 0, 0, 0, 1, 1])

    encoder = HierarchicalTargetEncoder(smoothing=2.0, max_clusters=3, min_cluster_freq=0.1)
    encoder.fit(X_sample, y_sample)

    # Test sur données connues + modalité inconnue ('Inconnu')
    X_new = pd.DataFrame({"binaire": ["Oui", "Inconnu"], "multi": ["A", "Z_Inconnu"]})
    X_trans = encoder.transform(X_new)

    assert X_trans.shape == (2, 2)
    assert not np.isnan(X_trans).any()
    assert list(encoder.get_feature_names_out(["binaire", "multi"])) == [
        "binaire_merged_scaled",
        "multi_merged_scaled",
    ]