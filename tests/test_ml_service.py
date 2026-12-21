import pandas as pd
import numpy as np
import pytest
from unittest.mock import patch
from app.ml_service import AttritionMLService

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
    
def test_edge_cases_for_full_coverage():
    """Couvre les derniers garde-fous défensifs (fichier manquant, risque Élevé, etc.)."""
    # 1. FileNotFoundError si le modèle n'existe pas
    with patch("app.ml_service.MODEL_PATH") as mock_path:
        mock_path.exists.return_value = False
        with pytest.raises(FileNotFoundError):
            AttritionMLService()

    # 2. Branche risque 'Élevé' (entre seuil 0.2016 et 0.50) et préfixe _recod
    from app.ml_service import ml_service
    from tests.conftest import SAMPLE_AT_RISK_RAW

    with patch.object(ml_service.tuned_model, "predict_proba", return_value=np.array([[0.70, 0.30]])):
        res = ml_service.predict_from_raw(SAMPLE_AT_RISK_RAW)
        assert res["niveau_risque"] == "Élevé"

    agg = ml_service._aggregate_shap_by_native_feature(np.zeros(len(ml_service.feature_names_out)))
    assert "revenu_mensuel" in agg

    # 3. get_feature_names_out() sans argument et cluster minimal
    enc = HierarchicalTargetEncoder(smoothing=1.0, max_clusters=4, min_cluster_freq=0.45)
    X_tiny = pd.DataFrame({"c": ["A", "A", "A", "A", "B", "C", "D", "E"]})
    enc.fit(X_tiny, np.array([1, 1, 0, 0, 1, 0, 1, 0]))
    assert len(enc.get_feature_names_out()) == 12
    
    from app.auth import authenticate_user
    from app.ml_service import ml_service
    from tests.conftest import SAMPLE_AT_RISK_RAW

    # 1. Couvre app/auth.py ligne 43 (utilisateur inexistant)
    assert authenticate_user("utilisateur_inexistant", "1234") is False

    # 2. Couvre app/ml_service.py ligne 159 (niveau_risque == 'Faible')
    with patch.object(ml_service.tuned_model, "predict_proba", return_value=np.array([[0.92, 0.08]])):
        res_low = ml_service.predict_from_raw(SAMPLE_AT_RISK_RAW)
        assert res_low["niveau_risque"] == "Faible"

    # 3. Couvre app/ml_service.py ligne 118 (branche elif clean_name.endswith('_recod'))
    with patch.object(ml_service, "feature_names_out", ["revenu_mensuel_recod", "age_scaled"]):
        agg_clean = ml_service._aggregate_shap_by_native_feature(np.array([0.12, -0.05]))
        assert agg_clean == {"revenu_mensuel": 0.12, "age": -0.05}