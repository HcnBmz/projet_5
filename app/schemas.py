from typing import Any, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field

GenreType = Literal["M", "F"]
StatutMaritalType = Literal["Divorcé(e)", "Célibataire", "Marié(e)"]
DepartementType = Literal["Consulting", "Commercial", "Ressources Humaines"]
PosteType = Literal[
    "Consultant",
    "Assistant de Direction",
    "Cadre Commercial",
    "Tech Lead",
    "Ressources Humaines",
    "Manager",
    "Représentant Commercial",
    "Senior Manager",
    "Directeur Technique",
]
HeuresSuppType = Literal["Non", "Oui"]
DomaineEtudeType = Literal[
    "Entrepreunariat",
    "Infra & Cloud",
    "Marketing",
    "Transformation Digitale",
    "Ressources Humaines",
    "Autre",
]
FrequenceDeplacementType = Literal["Occasionnel", "Aucun", "Frequent"]


class Token(BaseModel):
    access_token: str
    token_type: str


class EmployeeRawInput(BaseModel):
    """Schéma d'entrée métier complet pour la simulation libre (POST /prediction/simulation)."""

    genre: GenreType = Field(..., description="Genre du collaborateur ('M' ou 'F')")
    statut_marital: StatutMaritalType = Field(..., description="Statut marital")
    departement: DepartementType = Field(..., description="Département d'affectation")
    poste: PosteType = Field(..., description="Intitulé du poste")
    heures_supplementaires: HeuresSuppType = Field(..., description="Effectue des heures supplémentaires")
    domaine_etude: DomaineEtudeType = Field(..., description="Domaine d'études")
    frequence_deplacement: FrequenceDeplacementType = Field(..., description="Fréquence des déplacements")

    revenu_mensuel: float = Field(..., ge=500, le=50000, description="Revenu mensuel brut en euros")
    ratio_fixation_entreprise: float = Field(..., ge=0.0, le=1.0, description="Ratio ancienneté entreprise / expérience totale [0.0 ; 1.0]")
    ratio_fixation_poste: float = Field(..., ge=0.0, le=1.0, description="Ratio ancienneté poste / ancienneté entreprise [0.0 ; 1.0]")
    ratio_stabilite_management: float = Field(..., ge=0.0, le=1.0, description="Ratio années sous manager actuel / ancienneté poste [0.0 ; 1.0]")
    ratio_annees_sans_promotion: float = Field(..., ge=0.0, le=1.0, description="Ratio années sans promotion / ancienneté entreprise [0.0 ; 1.0]")

    age: int = Field(..., ge=18, le=70, description="Âge en années")
    nombre_experiences_precedentes: int = Field(..., ge=0, le=20, description="Nombre d'entreprises précédentes")
    annees_experience_totale: int = Field(..., ge=0, le=50, description="Années d'expérience professionnelle totale")
    satisfaction_employee_environnement: int = Field(..., ge=1, le=4, description="Satisfaction environnement (1 à 4)")
    note_evaluation_precedente: int = Field(..., ge=1, le=4, description="Note d'évaluation précédente (1 à 4)")
    niveau_hierarchique_poste: int = Field(..., ge=1, le=5, description="Niveau hiérarchique du poste (1 à 5)")
    satisfaction_employee_nature_travail: int = Field(..., ge=1, le=4, description="Satisfaction nature du travail (1 à 4)")
    satisfaction_employee_equipe: int = Field(..., ge=1, le=4, description="Satisfaction relations équipe (1 à 4)")
    satisfaction_employee_equilibre_pro_perso: int = Field(..., ge=1, le=4, description="Satisfaction équilibre vie pro/perso (1 à 4)")
    note_evaluation_actuelle: int = Field(..., ge=3, le=4, description="Note d'évaluation actuelle (3 ou 4)")
    augmentation_salaire_precedente: int = Field(..., ge=10, le=30, description="Pourcentage d'augmentation précédente")
    nombre_participation_pee: int = Field(..., ge=0, le=3, description="Nombre de participations au PEE (0 à 3)")
    nb_formations_suivies: int = Field(..., ge=0, le=10, description="Nombre de formations suivies")
    distance_domicile_travail: int = Field(..., ge=1, le=50, description="Distance domicile-travail en km")
    niveau_education: int = Field(..., ge=1, le=5, description="Niveau d'éducation (1 à 5)")
    note_evaluation_evol: int = Field(..., ge=-3, le=3, description="Évolution de la note d'évaluation")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "genre": "M",
                "statut_marital": "Célibataire",
                "departement": "Commercial",
                "poste": "Cadre Commercial",
                "heures_supplementaires": "Oui",
                "domaine_etude": "Marketing",
                "frequence_deplacement": "Frequent",
                "revenu_mensuel": 3200.0,
                "ratio_fixation_entreprise": 0.35,
                "ratio_fixation_poste": 0.50,
                "ratio_stabilite_management": 0.25,
                "ratio_annees_sans_promotion": 0.65,
                "age": 31,
                "nombre_experiences_precedentes": 2,
                "annees_experience_totale": 7,
                "satisfaction_employee_environnement": 2,
                "note_evaluation_precedente": 3,
                "niveau_hierarchique_poste": 2,
                "satisfaction_employee_nature_travail": 2,
                "satisfaction_employee_equipe": 3,
                "satisfaction_employee_equilibre_pro_perso": 1,
                "note_evaluation_actuelle": 3,
                "augmentation_salaire_precedente": 12,
                "nombre_participation_pee": 0,
                "nb_formations_suivies": 1,
                "distance_domicile_travail": 18,
                "niveau_education": 3,
                "note_evaluation_evol": 0,
            }
        }
    )


class ScenarioUpdateInput(BaseModel):
    """
    Schéma pour la simulation ciblée (POST /collaborateur/{employee_id}/scenario).
    Seules les 7 variables leviers RH autorisées (et aggravantes pour l'employé) sont acceptées.
    """

    poste: Optional[PosteType] = Field(None, description="Nouveau poste envisagé")
    heures_supplementaires: Optional[HeuresSuppType] = Field(None, description="Modification des heures supplémentaires")
    frequence_deplacement: Optional[FrequenceDeplacementType] = Field(None, description="Nouvelle fréquence de déplacement")
    revenu_mensuel: Optional[float] = Field(None, ge=500, le=50000, description="Nouveau revenu mensuel brut")
    nb_formations_suivies: Optional[int] = Field(None, ge=0, le=10, description="Nouveau nombre de formations suivies")
    distance_domicile_travail: Optional[int] = Field(None, ge=1, le=50, description="Nouvelle distance domicile-travail")
    niveau_hierarchique_poste: Optional[int] = Field(None, ge=1, le=5, description="Nouveau niveau hiérarchique")

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "heures_supplementaires": "Non",
                "revenu_mensuel": 4200.0,
            }
        },
    )


class ShapFactor(BaseModel):
    variable: str
    impact_shap: float
    direction: str


class LeverFactorDetail(BaseModel):
    variable: str
    valeur_actuelle: Any
    impact_shap: float


class PredictionOutput(BaseModel):
    probabilite_depart: float
    decision_binaire: int
    seuil_decision: float
    niveau_risque: str
    top_facteurs_critiques: list[ShapFactor]


class EmployeeScenarioPresetOutput(BaseModel):
    employee_id: int
    probabilite_depart_actuelle: float
    request_body_recommande: dict[str, Any]
    details_leviers_aggravants: list[LeverFactorDetail]


class ScenarioComparisonOutput(BaseModel):
    employee_id: int
    modifications_appliquees: dict
    avant: PredictionOutput
    apres: PredictionOutput
    variation_probabilite: float


class CriticalEmployeeItem(BaseModel):
    employee_id: int
    probabilite_depart: float
    decision_binaire: int
    niveau_risque: str
    leviers_aggravants: list[LeverFactorDetail]