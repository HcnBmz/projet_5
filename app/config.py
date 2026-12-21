from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Paramètres de configuration lus depuis le fichier .env ou les variables système."""

    APP_NAME: str = "API Prédiction Attrition RH"
    APP_VERSION: str = "1.0.0"

    # Base de données (sera configurée en détail à l'Étape 4)
    DATABASE_URL: str = "postgresql://postgres:postgres@localhost:5432/attrition_db"

    # Sécurité & Authentification JWT
    SECRET_KEY: str = "cle_secrete_par_defaut_a_remplacer_en_prod"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60

    # Identifiants du compte RH administrateur de démonstration
    ADMIN_USERNAME: str = "rh_admin"
    ADMIN_PASSWORD: str = "AttritionRH2026!"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()