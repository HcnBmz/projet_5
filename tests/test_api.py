from tests.conftest import SAMPLE_AT_RISK_RAW
from jose import jwt
from app.auth import create_access_token
from app.config import Settings, settings
from app.database import get_db
from app.ml_service import _recode_ratio, _recode_revenu

def test_health_check(client):
    res = client.get("/")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"

def test_auth_login_invalid_credentials(client):
    assert client.post("/auth/token", data={"username": "intrus", "password": "mauvais_password"}).status_code == 401
    assert client.post("/auth/token", data={"username": settings.ADMIN_USERNAME, "password": "mauvais_password"}).status_code == 401

def test_endpoints_require_authentication(client):
    """Vérifie que tous les endpoints métier renvoient 401 sans jeton JWT."""
    assert client.post("/prediction/simulation", json=SAMPLE_AT_RISK_RAW).status_code == 401
    assert client.get("/collaborateur/liste_critique").status_code == 401
    assert client.get("/collaborateur/101/leviers_critiques").status_code == 401
    assert client.post("/collaborateur/101/scenario", json={"revenu_mensuel": 5000}).status_code == 401
    assert client.get("/predictions/historique").status_code == 401
    assert client.get("/consultations/historique").status_code == 401

def test_predict_simulation_and_audit_log(client, auth_headers):
    """Vérifie la simulation libre et son enregistrement dans predictions_logs."""
    res = client.post(
        "/prediction/simulation?top_n=3",
        json=SAMPLE_AT_RISK_RAW,
        headers=auth_headers,
    )
    assert res.status_code == 200
    body = res.json()
    assert len(body["top_facteurs_critiques"]) == 3

    # Vérifie la trace dans l'historique des prédictions
    hist = client.get("/predictions/historique", headers=auth_headers)
    assert hist.status_code == 200
    logs = hist.json()
    assert len(logs) == 1
    assert logs[0]["endpoint"] == "/prediction/simulation"
    assert logs[0]["utilisateur"] == "rh_admin"

def test_validation_pydantic_rejects_invalid_data(client, auth_headers):
    """Vérifie que Pydantic bloque les saisies aberrantes avec un code 422."""
    bad_payload = SAMPLE_AT_RISK_RAW.copy()
    bad_payload["age"] = 12  # Âge < 18 interdit
    bad_payload["departement"] = "Direction Galactique"  # Modalité inconnue

    res = client.post("/prediction/simulation", json=bad_payload, headers=auth_headers)
    assert res.status_code == 422

def test_critical_employees_and_consultation_log(client, auth_headers):
    """Vérifie le radar RH et la journalisation par employee_id dans consultations_logs."""
    res = client.get("/collaborateur/liste_critique", headers=auth_headers)
    assert res.status_code == 200
    items = res.json()

    # L'employé 101 (à risque et présent) doit être présent, mais pas 999 (déjà parti)
    ids = [item["employee_id"] for item in items]
    assert 101 in ids
    assert 999 not in ids

    # Vérifie que chaque levier affiché est bien aggravant
    for item in items:
        for lever in item["leviers_aggravants"]:
            assert lever["impact_shap"] > 0

    # Vérifie la traçabilité dans consultations_logs
    consult = client.get("/consultations/historique", headers=auth_headers)
    assert consult.status_code == 200
    consult_logs = consult.json()
    assert len(consult_logs) == len(items)
    assert consult_logs[0]["employee_id"] == 101

def test_employee_leviers_critiques_and_scenario_workflow(client, auth_headers):
    """Vérifie le parcours complet : détection des leviers aggravants puis simulation ciblée."""
    # 1. Récupère les leviers aggravants de l'employé 101
    preset_res = client.get("/collaborateur/101/leviers_critiques", headers=auth_headers)
    assert preset_res.status_code == 200
    preset_data = preset_res.json()
    assert "heures_supplementaires" in preset_data["request_body_recommande"]

    # 2. Simule une amélioration sur ce levier aggravant (suppression des heures sup)
    scen_res = client.post(
        "/collaborateur/101/scenario",
        json={"heures_supplementaires": "Non"},
        headers=auth_headers,
    )
    assert scen_res.status_code == 200
    scen_data = scen_res.json()
    assert scen_data["variation_probabilite"] < 0  # Le risque doit baisser

def test_scenario_error_cases(client, auth_headers):
    """Vérifie les erreurs 404 (inconnu), 400 (déjà parti) et 400 (variable non éligible)."""
    # Employé inexistant -> 404
    res_404 = client.post(
        "/collaborateur/8888/scenario",
        json={"heures_supplementaires": "Non"},
        headers=auth_headers,
    )
    assert res_404.status_code == 404

    # Employé déjà parti (ID 999) -> 400
    res_left = client.post(
        "/collaborateur/999/scenario",
        json={"heures_supplementaires": "Non"},
        headers=auth_headers,
    )
    assert res_left.status_code == 400

    # Variable non-levier (ex: age) -> 422 (extra="forbid" dans Pydantic)
    res_forbidden_field = client.post(
        "/collaborateur/101/scenario",
        json={"age": 35},
        headers=auth_headers,
    )
    assert res_forbidden_field.status_code == 422
    
def test_environments_and_recoding_and_get_db():
    """Couvre les 3 environnements (dev/test/prod), les tranches de recodage et get_db."""
    assert Settings(ENVIRONMENT="development").is_development is True
    assert Settings(ENVIRONMENT="testing").is_testing is True
    assert Settings(ENVIRONMENT="production").is_production is True

    assert [_recode_revenu(1500), _recode_revenu(3500), _recode_revenu(7500), _recode_revenu(15000)] == [1, 2, 3, 4]
    assert [_recode_ratio(0.1), _recode_ratio(0.3), _recode_ratio(0.5), _recode_ratio(0.7), _recode_ratio(0.9)] == [1, 2, 3, 4, 5]

    gen = get_db()
    session = next(gen)
    assert session is not None
    gen.close()

def test_jwt_edge_cases(client):
    """Couvre les jetons JWT corrompus, sans 'sub' ou avec un utilisateur inconnu."""
    assert client.get("/predictions/historique", headers={"Authorization": "Bearer faux.token.jwt"}).status_code == 401

    token_no_sub = jwt.encode({"role": "rh"}, settings.SECRET_KEY, algorithm=settings.ALGORITHM)
    assert client.get("/predictions/historique", headers={"Authorization": f"Bearer {token_no_sub}"}).status_code == 401

    token_unknown = create_access_token(data={"sub": "fantome"})
    assert client.get("/predictions/historique", headers={"Authorization": f"Bearer {token_unknown}"}).status_code == 401

def test_additional_endpoint_branches(client, auth_headers):
    """Couvre les branches restantes sur /leviers_critiques, /scenario et /liste_critique."""
    assert client.get("/collaborateur/8888/leviers_critiques", headers=auth_headers).status_code == 404
    assert client.get("/collaborateur/999/leviers_critiques", headers=auth_headers).status_code == 400

    assert client.post("/collaborateur/101/scenario", json={}, headers=auth_headers).status_code == 400
    assert client.post(
        "/collaborateur/102/scenario",
        json={"heures_supplementaires": "Oui"},
        headers=auth_headers,
    ).status_code == 400

    res_dept = client.get("/collaborateur/liste_critique?departement=Commercial", headers=auth_headers)
    assert res_dept.status_code == 200
    
        # Utilisateur inexistant lors du login (couvre auth.py ligne 43)
    from app.auth import authenticate_user
    assert authenticate_user("inconnu", "1234") is False

    # Liste critique vide si département sans actifs (couvre main.py ligne 222)
    res_empty = client.get("/collaborateur/liste_critique?departement=Ressources Humaines", headers=auth_headers)
    assert res_empty.json() == []