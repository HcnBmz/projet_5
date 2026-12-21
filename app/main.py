from typing import Optional
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.orm import Session
from app.auth import authenticate_user, create_access_token, get_current_user
from app.config import settings
from app.database import get_db
from app.ml_service import ml_service
from app.models_db import ConsultationLog, Employee, PredictionLog
from app.schemas import (
    CriticalEmployeeItem,
    DepartementType,
    EmployeeRawInput,
    EmployeeScenarioPresetOutput,
    PredictionOutput,
    ScenarioComparisonOutput,
    ScenarioUpdateInput,
    Token,
)
from app.transformers import ALL_INPUT_FEATURES

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    docs_url=None if settings.is_production else "/docs",
    redoc_url=None if settings.is_production else "/redoc",
    description=(
        "API REST sécurisée exposant le modèle de prédiction d'attrition RH, "
        "l'explicabilité locale (SHAP) et la simulation de scénarios de rétention."
    ),
)

def _extract_native_profile_from_orm(emp: Employee) -> dict:
    """Extrait les 28 variables métier natives depuis un enregistrement SQLAlchemy Employee."""
    profile = {}
    for field in EmployeeRawInput.model_fields.keys():
        val = getattr(emp, field)
        profile[field] = val.item() if hasattr(val, "item") else val
    return profile

@app.get("/", tags=["Santé"])
def health_check():
    """Vérifie que l'API est opérationnelle."""
    return {"status": "ok", "service": settings.APP_NAME, "version": settings.APP_VERSION}

@app.post("/auth/token", response_model=Token, include_in_schema=False)
async def login_for_access_token(form_data: OAuth2PasswordRequestForm = Depends()):
    """Authentifie un utilisateur RH en arrière-plan pour le bouton Authorize de Swagger."""
    user = authenticate_user(form_data.username, form_data.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Nom d'utilisateur ou mot de passe incorrect.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    access_token = create_access_token(data={"sub": user["username"]})
    return {"access_token": access_token, "token_type": "bearer"}

@app.post("/prediction/simulation", response_model=PredictionOutput, tags=["Prédictions & Scénarios"])
def predict_simulation(
    payload: EmployeeRawInput,
    top_n: int = Query(5, ge=1, le=15, description="Nombre de facteurs critiques SHAP à afficher"),
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    """Simulation libre ('Ad hoc') avec explicabilité SHAP et journalisation PostgreSQL."""
    raw_dict = payload.model_dump()
    result = ml_service.predict_from_raw(raw_dict, top_n=top_n)

    log_entry = PredictionLog(
        utilisateur=current_user["username"],
        endpoint="/prediction/simulation",
        employee_id=None,
        inputs_json=raw_dict,
        outputs_json=result,
    )
    db.add(log_entry)
    db.commit()

    return result

@app.get(
    "/collaborateur/{employee_id}/leviers_critiques",
    response_model=EmployeeScenarioPresetOutput,
    tags=["Prédictions & Scénarios"],
)
def get_employee_aggravating_levers(
    employee_id: int,
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    """Prépare les variables leviers aggravantes d'un collaborateur et trace la consultation."""
    emp_id = int(employee_id)
    emp = db.query(Employee).filter(Employee.id_employee == emp_id).first()
    if not emp:
        raise HTTPException(status_code=404, detail=f"Collaborateur {emp_id} introuvable.")

    if int(emp.a_quitte_l_entreprise) == 1:
        raise HTTPException(
            status_code=400,
            detail=f"Le collaborateur {emp_id} a déjà quitté l'entreprise.",
        )

    base_profile = _extract_native_profile_from_orm(emp)
    pred = ml_service.predict_from_raw(base_profile)
    levers = ml_service.get_aggravating_levers(base_profile)

    preset_body = {item["variable"]: item["valeur_actuelle"] for item in levers}

    consult_log = ConsultationLog(
        utilisateur=current_user["username"],
        endpoint=f"/collaborateur/{emp_id}/leviers_critiques",
        employee_id=emp_id,
        parametres_requete_json={"employee_id": emp_id},
        nb_resultats=len(levers),
    )
    db.add(consult_log)
    db.commit()

    return {
        "employee_id": emp_id,
        "probabilite_depart_actuelle": pred["probabilite_depart"],
        "request_body_recommande": preset_body,
        "details_leviers_aggravants": levers,
    }

@app.post(
    "/collaborateur/{employee_id}/scenario",
    response_model=ScenarioComparisonOutput,
    tags=["Prédictions & Scénarios"],
)
def simulate_employee_scenario(
    employee_id: int,
    scenario: ScenarioUpdateInput,
    top_n: int = Query(5, ge=1, le=15),
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    """Simulation ciblée sur un collaborateur présent (leviers aggravants uniquement)."""
    emp_id = int(employee_id)
    emp = db.query(Employee).filter(Employee.id_employee == emp_id).first()
    if not emp:
        raise HTTPException(status_code=404, detail=f"Collaborateur {emp_id} introuvable.")

    if int(emp.a_quitte_l_entreprise) == 1:
        raise HTTPException(
            status_code=400,
            detail=f"Le collaborateur {emp_id} a déjà quitté l'entreprise (simulation impossible).",
        )

    base_profile = _extract_native_profile_from_orm(emp)
    modifications = scenario.model_dump(exclude_none=True)
    if not modifications:
        raise HTTPException(
            status_code=400,
            detail="Veuillez fournir au moins une variable levier à modifier.",
        )

    aggravating_levers = ml_service.get_aggravating_levers(base_profile)
    allowed_for_employee = {item["variable"] for item in aggravating_levers}
    invalid_vars = set(modifications.keys()) - allowed_for_employee

    if invalid_vars:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Variable(s) non éligible(s) pour le collaborateur {emp_id} : {sorted(invalid_vars)}. "
                f"Leviers aggravants autorisés pour cet employé : {sorted(allowed_for_employee)}"
            ),
        )

    updated_profile = base_profile.copy()
    updated_profile.update(modifications)

    pred_avant = ml_service.predict_from_raw(base_profile, top_n=top_n)
    pred_apres = ml_service.predict_from_raw(updated_profile, top_n=top_n)
    delta = round(pred_apres["probabilite_depart"] - pred_avant["probabilite_depart"], 4)

    log_entry = PredictionLog(
        utilisateur=current_user["username"],
        endpoint=f"/collaborateur/{emp_id}/scenario",
        employee_id=emp_id,
        inputs_json=modifications,
        outputs_json={"avant": pred_avant, "apres": pred_apres, "variation": delta},
    )
    db.add(log_entry)
    db.commit()

    return {
        "employee_id": emp_id,
        "modifications_appliquees": modifications,
        "avant": pred_avant,
        "apres": pred_apres,
        "variation_probabilite": delta,
    }

@app.get(
    "/collaborateur/liste_critique",
    response_model=list[CriticalEmployeeItem],
    tags=["Pilotage RH"],
)
def get_critical_employees(
    departement: Optional[DepartementType] = Query(None, description="Filtrer par département"),
    seuil_risque: Optional[float] = Query(None, ge=0.0, le=1.0, description="Seuil minimal de probabilité"),
    limite: int = Query(20, ge=1, le=200, description="Nombre maximal de collaborateurs retournés"),
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    """
    Radar RH : retourne les collaborateurs à risque et trace chaque employee_id consulté
    dans la table consultations_logs.
    """
    seuil = float(seuil_risque) if seuil_risque is not None else float(ml_service.threshold)
    query = db.query(Employee).filter(Employee.a_quitte_l_entreprise == 0)

    if departement:
        query = query.filter(Employee.departement == departement)

    actifs_orm = query.all()
    if not actifs_orm:
        return []

    df_actifs = pd.DataFrame(
        [{col: getattr(e, col) for col in ALL_INPUT_FEATURES} for e in actifs_orm]
    )
    probas = ml_service.tuned_model.predict_proba(df_actifs)[:, 1]

    scored_employees = [
        (emp, float(proba))
        for emp, proba in zip(actifs_orm, probas)
        if float(proba) >= seuil
    ]
    scored_employees.sort(key=lambda item: item[1], reverse=True)
    scored_employees = scored_employees[:limite]

    results = []
    consult_logs = []
    total_found = len(scored_employees)

    for emp, p in scored_employees:
        emp_id = int(emp.id_employee)
        native_prof = _extract_native_profile_from_orm(emp)
        levers = ml_service.get_aggravating_levers(native_prof)

        results.append(
            {
                "employee_id": emp_id,
                "probabilite_depart": round(p, 4),
                "decision_binaire": int(p >= ml_service.threshold),
                "niveau_risque": "Critique" if p >= max(0.50, ml_service.threshold * 2) else "Élevé",
                "leviers_aggravants": levers,
            }
        )

        consult_logs.append(
            ConsultationLog(
                utilisateur=current_user["username"],
                endpoint="/collaborateur/liste_critique",
                employee_id=emp_id,
                parametres_requete_json={
                    "departement": departement,
                    "seuil_risque": round(seuil, 4),
                    "limite": limite,
                },
                nb_resultats=total_found,
            )
        )

    if consult_logs:
        db.add_all(consult_logs)
        db.commit()

    return results

@app.get("/consultations/historique", tags=["Audit & Traçabilité"])
def get_consultations_history(
    limite: int = Query(50, ge=1, le=500),
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    """Consulte l'historique des consultations RH enregistrées dans PostgreSQL."""
    logs = (
        db.query(ConsultationLog)
        .order_by(ConsultationLog.created_at.desc(), ConsultationLog.id.desc())
        .limit(limite)
        .all()
    )
    return [
        {
            "id": log.id,
            "timestamp": log.created_at.isoformat(),
            "utilisateur": log.utilisateur,
            "endpoint": log.endpoint,
            "employee_id": log.employee_id,
            "parametres": log.parametres_requete_json,
            "nb_resultats": log.nb_resultats,
        }
        for log in logs
    ]

@app.get("/predictions/historique", tags=["Audit & Traçabilité"])
def get_predictions_history(
    limite: int = Query(50, ge=1, le=500),
    db: Session = Depends(get_db),
    current_user: dict = Depends(get_current_user),
):
    """Consulte l'historique des simulations et prédictions enregistrées dans PostgreSQL."""
    logs = (
        db.query(PredictionLog)
        .order_by(PredictionLog.created_at.desc(), PredictionLog.id.desc())
        .limit(limite)
        .all()
    )
    return [
        {
            "id": log.id,
            "timestamp": log.created_at.isoformat(),
            "utilisateur": log.utilisateur,
            "endpoint": log.endpoint,
            "employee_id": log.employee_id,
            "inputs": log.inputs_json,
            "outputs": log.outputs_json,
        }
        for log in logs
    ]