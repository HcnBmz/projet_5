from datetime import datetime, timezone
from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, JSON, String
from sqlalchemy.orm import relationship
from app.database import Base

class Employee(Base):
    """Table des collaborateurs contenant les variables métier natives et préparées."""

    __tablename__ = "employees"

    id_employee = Column(Integer, primary_key=True, index=True)
    a_quitte_l_entreprise = Column(Integer, nullable=False, index=True)

    # Variables qualitatives natives
    genre = Column(String(10), nullable=False)
    statut_marital = Column(String(30), nullable=False)
    departement = Column(String(50), nullable=False, index=True)
    poste = Column(String(60), nullable=False)
    heures_supplementaires = Column(String(10), nullable=False)
    domaine_etude = Column(String(60), nullable=False)
    frequence_deplacement = Column(String(30), nullable=False)

    # Variables numériques natives
    revenu_mensuel = Column(Float, nullable=False)
    ratio_fixation_entreprise = Column(Float, nullable=False)
    ratio_fixation_poste = Column(Float, nullable=False)
    ratio_stabilite_management = Column(Float, nullable=False)
    ratio_annees_sans_promotion = Column(Float, nullable=False)

    age = Column(Integer, nullable=False)
    nombre_experiences_precedentes = Column(Integer, nullable=False)
    annees_experience_totale = Column(Integer, nullable=False)
    satisfaction_employee_environnement = Column(Integer, nullable=False)
    note_evaluation_precedente = Column(Integer, nullable=False)
    niveau_hierarchique_poste = Column(Integer, nullable=False)
    satisfaction_employee_nature_travail = Column(Integer, nullable=False)
    satisfaction_employee_equipe = Column(Integer, nullable=False)
    satisfaction_employee_equilibre_pro_perso = Column(Integer, nullable=False)
    note_evaluation_actuelle = Column(Integer, nullable=False)
    augmentation_salaire_precedente = Column(Integer, nullable=False)
    nombre_participation_pee = Column(Integer, nullable=False)
    nb_formations_suivies = Column(Integer, nullable=False)
    distance_domicile_travail = Column(Integer, nullable=False)
    niveau_education = Column(Integer, nullable=False)
    note_evaluation_evol = Column(Integer, nullable=False)

    # Variables recodées et standardisées (pour la prédiction directe)
    revenu_mensuel_recod = Column(Integer, nullable=False)
    ratio_fixation_entreprise_recod = Column(Integer, nullable=False)
    ratio_fixation_poste_recod = Column(Integer, nullable=False)
    ratio_stabilite_management_recod = Column(Integer, nullable=False)
    ratio_annees_sans_promotion_recod = Column(Integer, nullable=False)

    age_scaled = Column(Float, nullable=False)
    nombre_experiences_precedentes_scaled = Column(Float, nullable=False)
    annees_experience_totale_scaled = Column(Float, nullable=False)
    satisfaction_employee_environnement_scaled = Column(Float, nullable=False)
    note_evaluation_precedente_scaled = Column(Float, nullable=False)
    niveau_hierarchique_poste_scaled = Column(Float, nullable=False)
    satisfaction_employee_nature_travail_scaled = Column(Float, nullable=False)
    satisfaction_employee_equipe_scaled = Column(Float, nullable=False)
    satisfaction_employee_equilibre_pro_perso_scaled = Column(Float, nullable=False)
    note_evaluation_actuelle_scaled = Column(Float, nullable=False)
    augmentation_salaire_precedente_scaled = Column(Float, nullable=False)
    nombre_participation_pee_scaled = Column(Float, nullable=False)
    nb_formations_suivies_scaled = Column(Float, nullable=False)
    distance_domicile_travail_scaled = Column(Float, nullable=False)
    niveau_education_scaled = Column(Float, nullable=False)
    note_evaluation_evol_scaled = Column(Float, nullable=False)

    # Relation vers l'historique des simulations ciblées sur ce collaborateur
    predictions = relationship("PredictionLog", back_populates="employee")

class PredictionLog(Base):
    """Journal d'audit PostgreSQL traçant chaque prédiction et simulation."""

    __tablename__ = "predictions_logs"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    utilisateur = Column(String(50), nullable=False)
    endpoint = Column(String(120), nullable=False)
    employee_id = Column(
        Integer,
        ForeignKey("employees.id_employee", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    inputs_json = Column(JSON, nullable=False)
    outputs_json = Column(JSON, nullable=False)

    employee = relationship("Employee", back_populates="predictions")
    
    
class ConsultationLog(Base):
    """Journal d'audit PostgreSQL traçant les consultations en lecture seule (RGPD / RH)."""

    __tablename__ = "consultations_logs"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    utilisateur = Column(String(50), nullable=False)
    endpoint = Column(String(120), nullable=False)
    employee_id = Column(
        Integer,
        ForeignKey("employees.id_employee", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    parametres_requete_json = Column(JSON, nullable=False)
    nb_resultats = Column(Integer, nullable=False)