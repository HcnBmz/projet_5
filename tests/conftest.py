import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import settings
from app.database import Base, get_db
from app.main import app
from app.ml_service import transform_raw_to_model_features
from app.models_db import Employee

# Base SQLite en mémoire partagée durant la session de test
SQLALCHEMY_DATABASE_URL = "sqlite://"

engine = create_engine(
    SQLALCHEMY_DATABASE_URL,
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

SAMPLE_AT_RISK_RAW = {
    "genre": "M",
    "statut_marital": "Célibataire",
    "departement": "Commercial",
    "poste": "Cadre Commercial",
    "heures_supplementaires": "Oui",
    "domaine_etude": "Marketing",
    "frequence_deplacement": "Frequent",
    "revenu_mensuel": 2200.0,
    "ratio_fixation_entreprise": 0.25,
    "ratio_fixation_poste": 0.30,
    "ratio_stabilite_management": 0.20,
    "ratio_annees_sans_promotion": 0.75,
    "age": 26,
    "nombre_experiences_precedentes": 3,
    "annees_experience_totale": 4,
    "satisfaction_employee_environnement": 1,
    "note_evaluation_precedente": 3,
    "niveau_hierarchique_poste": 1,
    "satisfaction_employee_nature_travail": 2,
    "satisfaction_employee_equipe": 2,
    "satisfaction_employee_equilibre_pro_perso": 1,
    "note_evaluation_actuelle": 3,
    "augmentation_salaire_precedente": 11,
    "nombre_participation_pee": 0,
    "nb_formations_suivies": 0,
    "distance_domicile_travail": 25,
    "niveau_education": 2,
    "note_evaluation_evol": 0,
}

def _build_employee_orm(emp_id: int, quit_flag: int, overrides: dict | None = None) -> Employee:
    raw = SAMPLE_AT_RISK_RAW.copy()
    if overrides:
        raw.update(overrides)
    model_df = transform_raw_to_model_features(raw)
    model_dict = model_df.iloc[0].to_dict()

    # Fusionne les colonnes natives et les colonnes _recod / _scaled
    full_fields = {**raw, **model_dict}
    return Employee(
        id_employee=emp_id,
        a_quitte_l_entreprise=quit_flag,
        **full_fields,
    )

@pytest.fixture(scope="function")
def db_session():
    Base.metadata.create_all(bind=engine)
    db = TestingSessionLocal()

    # Insertion de 3 collaborateurs témoins :
    # - ID 101 : présent et à fort risque d'attrition
    # - ID 102 : présent et à faible risque d'attrition
    # - ID 999 : ayant déjà quitté l'entreprise (a_quitte_l_entreprise = 1)
    emp_risk = _build_employee_orm(101, quit_flag=0)
    emp_safe = _build_employee_orm(
        102,
        quit_flag=0,
        overrides={
            "departement": "Consulting",
            "poste": "Manager",
            "heures_supplementaires": "Non",
            "frequence_deplacement": "Aucun",
            "revenu_mensuel": 12500.0,
            "age": 45,
            "annees_experience_totale": 20,
            "niveau_hierarchique_poste": 4,
            "satisfaction_employee_environnement": 4,
            "satisfaction_employee_equilibre_pro_perso": 4,
            "distance_domicile_travail": 3,
        },
    )
    emp_left = _build_employee_orm(999, quit_flag=1)

    db.add_all([emp_risk, emp_safe, emp_left])
    db.commit()

    try:
        yield db
    finally:
        db.close()
        Base.metadata.drop_all(bind=engine)

@pytest.fixture(scope="function")
def client(db_session):
    def override_get_db():
        try:
            yield db_session
        finally:
            pass

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()

@pytest.fixture(scope="function")
def auth_headers(client):
    response = client.post(
        "/auth/token",
        data={
            "username": settings.ADMIN_USERNAME,
            "password": settings.ADMIN_PASSWORD,
        },
    )
    assert response.status_code == 200
    token = response.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}