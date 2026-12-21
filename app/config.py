from typing import Literal
from pydantic_settings import BaseSettings, SettingsConfigDict

EnvironmentType = Literal["development", "testing", "production"]

class Settings(BaseSettings):
    """Paramètres de configuration lus depuis le fichier .env ou les variables système."""

    ENVIRONMENT: EnvironmentType = "development"
    APP_NAME: str = "API Prédiction Attrition RH"
    APP_VERSION: str = "1.0.0"

    # Base de données (PostgreSQL en dev/prod, SQLite en testing)
    DATABASE_URL: str = "postgresql://postgres:postgres@localhost:5432/attrition_db"

    # Sécurité & Authentification JWT
    SECRET_KEY: str = "cle_secrete_par_defaut_a_remplacer_en_prod"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60

    # Identifiants du compte RH administrateur
    ADMIN_USERNAME: str = "rh_admin"
    ADMIN_PASSWORD: str = "AttritionRH2026!"

    @property
    def is_development(self) -> bool:
        return self.ENVIRONMENT == "development"

    @property
    def is_testing(self) -> bool:
        return self.ENVIRONMENT == "testing"

    @property
    def is_production(self) -> bool:
        return self.ENVIRONMENT == "production"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

settings = Settings()