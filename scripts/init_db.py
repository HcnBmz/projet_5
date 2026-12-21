import sys
from pathlib import Path
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.database import Base, SessionLocal, engine
from app.models_db import Employee

def main():
    print("1. Création des tables PostgreSQL (employees, predictions_logs)...")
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
            return

        print(f"2. Insertion de {len(df_clean)} collaborateurs dans PostgreSQL...")
        records = df_clean.to_dict(orient="records")
        db.bulk_insert_mappings(Employee, records)
        db.commit()
        print(f"Succès ! {db.query(Employee).count()} collaborateurs insérés dans la base 'attrition_db'.")
    except Exception as e:
        db.rollback()
        raise e
    finally:
        db.close()

if __name__ == "__main__":
    main()