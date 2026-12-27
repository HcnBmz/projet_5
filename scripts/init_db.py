import sys
from pathlib import Path
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.database import Base, SessionLocal, engine
from app.ml_service import ml_service
from app.models_db import ConsultationLog, Employee, PredictionLog


def seed_sample_logs(db) -> None:
    """Insère des exemples initiaux d'audit dans predictions_logs et consultations_logs si vides."""
    first_emp = db.query(Employee).filter(Employee.a_quitte_l_entreprise == 0).first()
    if not first_emp:
        return

    # 1. Exemple initial dans predictions_logs
    if db.query(PredictionLog).count() == 0:
        sample_inputs = {
            "genre": first_emp.genre,
            "statut_marital": first_emp.statut_marital,
            "departement": first_emp.departement,
            "poste": first_emp.poste,
            "heures_supplementaires": first_emp.heures_supplementaires,
            "domaine_etude": first_emp.domaine_etude,
            "frequence_deplacement": first_emp.frequence_deplacement,
            "revenu_mensuel": first_emp.revenu_mensuel,
            "ratio_fixation_entreprise": first_emp.ratio_fixation_entreprise,
            "ratio_fixation_poste": first_emp.ratio_fixation_poste,
            "ratio_stabilite_management": first_emp.ratio_stabilite_management,
            "ratio_annees_sans_promotion": first_emp.ratio_annees_sans_promotion,
            "age": first_emp.age,
            "nombre_experiences_precedentes": first_emp.nombre_experiences_precedentes,
            "annees_experience_totale": first_emp.annees_experience_totale,
            "satisfaction_employee_environnement": first_emp.satisfaction_employee_environnement,
            "note_evaluation_precedente": first_emp.note_evaluation_precedente,
            "niveau_hierarchique_poste": first_emp.niveau_hierarchique_poste,
            "satisfaction_employee_nature_travail": first_emp.satisfaction_employee_nature_travail,
            "satisfaction_employee_equipe": first_emp.satisfaction_employee_equipe,
            "satisfaction_employee_equilibre_pro_perso": first_emp.satisfaction_employee_equilibre_pro_perso,
            "note_evaluation_actuelle": first_emp.note_evaluation_actuelle,
            "augmentation_salaire_precedente": first_emp.augmentation_salaire_precedente,
            "nombre_participation_pee": first_emp.nombre_participation_pee,
            "nb_formations_suivies": first_emp.nb_formations_suivies,
            "distance_domicile_travail": first_emp.distance_domicile_travail,
            "niveau_education": first_emp.niveau_education,
            "note_evaluation_evol": first_emp.note_evaluation_evol,
        }
        prediction_output = ml_service.predict_from_raw(sample_inputs, top_n=5)

        db.add(
            PredictionLog(
                utilisateur="init_seed_system",
                endpoint="/prediction/simulation",
                employee_id=first_emp.id_employee,
                inputs_json=sample_inputs,
                outputs_json=prediction_output,
            )
        )
        print("Exemple initial inséré dans 'predictions_logs'.")

    # 2. Exemple initial dans consultations_logs
    if db.query(ConsultationLog).count() == 0:
        db.add(
            ConsultationLog(
                utilisateur="init_seed_system",
                endpoint=f"/collaborateur/{first_emp.id_employee}/leviers_critiques",
                employee_id=first_emp.id_employee,
                parametres_requete_json={"employee_id": first_emp.id_employee},
                nb_resultats=1,
            )
        )
        print("Exemple initial inséré dans 'consultations_logs'.")

    db.commit()


def main():
    print("1. Création des tables PostgreSQL (employees, predictions_logs, consultations_logs)...")
    Base.metadata.create_all(bind=engine)

    data_path = ROOT_DIR / "data" / "Z_final.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {data_path}")

    df = pd.read_csv(data_path, sep=None, engine="python")

    # Sélectionne uniquement les colonnes définies dans le modèle SQLAlchemy Employee
    valid_columns = [col.name for col in Employee.__table__.columns]
    df_clean = df[valid_columns].copy()

    db = SessionLocal()
    try:
        existing_count = db.query(Employee).count()
        if existing_count > 0:
            print(f"La table 'employees' contient déjà {existing_count} enregistrements. Aucun doublon ajouté.")
        else:
            print(f"2. Insertion de {len(df_clean)} collaborateurs dans PostgreSQL...")
            records = df_clean.to_dict(orient="records")
            db.bulk_insert_mappings(Employee, records)
            db.commit()
            print(f"Succès ! {db.query(Employee).count()} collaborateurs insérés dans la base 'attrition_db'.")

        # 3. Insertion idempotente des exemples initiaux d'audit dans les tables de logs
        seed_sample_logs(db)
    except Exception as e:
        db.rollback()
        raise e
    finally:
        db.close()


if __name__ == "__main__":
    main()