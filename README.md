# API de Prédiction d'Attrition RH & Simulation de Rétention

API REST sécurisée développée avec **FastAPI**, **Scikit-Learn**, **SHAP** et **PostgreSQL**, permettant aux équipes Ressources Humaines d'anticiper les risques de départ des collaborateurs, d'en comprendre les facteurs explicatifs et de simuler l'impact d'actions de rétention.

---

## 1. Architecture du Projet

* **`.github/workflows/ci.yml`** : Pipeline CI/CD GitHub Actions (`pytest` + couverture à 95 %).
* **`app/`** : Cœur de l'application FastAPI :
  * `auth.py` : Authentification JWT OAuth2 et hachage sécurisé `bcrypt`.
  * `config.py` : Gestion centralisée des variables d'environnement (`.env`).
  * `database.py` : Connexion SQLAlchemy à PostgreSQL.
  * `main.py` : Endpoints REST documentés sous Swagger / OpenAPI.
  * `ml_service.py` : Conversion métier, prédiction ML et explicabilité locale SHAP.
  * `models_db.py` : Modèles ORM PostgreSQL (`employees`, `predictions_logs`, `consultations_logs`).
  * `schemas.py` : Validation stricte des entrées et sorties avec Pydantic.
  * `transformers.py` : Encodeur hiérarchique personnalisé (`HierarchicalTargetEncoder`).
* **`data/Z_final.csv`** : Jeu de données RH de référence (1 470 collaborateurs).
* **`models_ml/modele_attrition_rh.joblib`** : Artéfact du modèle ML entraîné et calibré.
* **`scripts/`** : Scripts reproductibles de gestion :
  * `train_model.py` : Entraînement, optimisation des hyperparamètres et export du modèle.
  * `init_db.py` : Création des tables PostgreSQL et chargement initial des données.
* **`tests/`** : Suite de 12 tests unitaires et fonctionnels (`pytest`).
* **`Dockerfile` & `docker-compose.yml`** : Conteneurisation complète (API FastAPI + PostgreSQL) pour démonstration locale ou déploiement Cloud.
* **`.env.example`** : Modèle de configuration des variables d'environnement.
* **`pyproject.toml` & `uv.lock`** : Gestion déterministe des dépendances avec `uv`.

---

## 2. Performances du Modèle & Explicabilité

* **Pipeline ML :** Régression Logistique régularisée précédée d'un encodage cible hiérarchique (`HierarchicalTargetEncoder`) sur 12 variables qualitatives et d'une transformation non linéaire par splines (`SplineTransformer`) sur 16 variables numériques normalisées.
* **Seuil de décision métier :** `0.2016` (optimisé par validation croisée sur le **Score F2**, valorisant 4 fois plus la détection des départs que les faux positifs).
* **Performances sur le jeu de test :**
  * **ROC-AUC :** `0.8308`
  * **PR-AUC :** `0.6341`
  * **Score F2 :** `0.6792`
* **Explicabilité locale (SHAP) :** Calcul instantané des contributions via `shap.LinearExplainer` agrégées par variable métier native. Pour les simulations de scénarios, l'API filtre automatiquement les **7 leviers d'action RH** : `poste`, `heures_supplementaires`, `frequence_deplacement`, `revenu_mensuel`, `nb_formations_suivies`, `distance_domicile_travail`, `niveau_hierarchique_poste`.

---

## 3. Lancement rapide avec Docker Compose (Recommandé)

### Prérequis
* **Docker Desktop** démarré sur votre poste.

### Démarrage en une commande
```powershell
# Construit l'image et démarre PostgreSQL + l'API FastAPI (avec initialisation automatique des tables)
docker compose up --build -d

# Suivre les logs de démarrage
docker compose logs -f api
```

* **Interface interactive Swagger UI :** `http://127.0.0`
* **Identifiants de démonstration (bouton Authorize) :** `rh_admin` / `AttritionRH2026!`
* **Accès pgAdmin 4 au conteneur PostgreSQL :** Hôte `localhost`, Port `5433`, Base `attrition_db`, Utilisateur `postgres`, Mot de passe `postgres_demo_password`.
* **Arrêt des conteneurs :** `docker compose down` (ajouter `-v` pour réinitialiser les volumes de données).

---

## 4. Installation et Lancement en Local sans Docker

### Prérequis
* Python 3.12+ et gestionnaire de paquets `uv`.
* Serveur **PostgreSQL** actif avec une base nommée `attrition_db`.

### Étapes
```powershell
# 1. Installer les dépendances exactes de l'environnement
uv sync

# 2. Dupliquer .env.example vers .env et renseigner votre mot de passe PostgreSQL local
Copy-Item .env.example .env

# 3. Initialiser les tables PostgreSQL et importer les 1 470 collaborateurs
uv run python scripts/init_db.py

# 4. Lancer le serveur FastAPI
uv run uvicorn app.main:app --reload
```

---

## 5. Endpoints de l'API

| Méthode | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Vérification de l'état de santé de l'API (`health_check`). |
| `POST` | `/prediction/simulation` | Simulation libre (*Ad hoc*) à partir de 28 variables métier brutes et calcul des Top N facteurs SHAP. |
| `GET` | `/collaborateur/liste_critique` | Radar RH des collaborateurs présents à risque, affichant uniquement leurs leviers aggravants. |
| `GET` | `/collaborateur/{employee_id}/leviers_critiques` | Prépare le dictionnaire des variables leviers aggravantes d'un collaborateur précis. |
| `POST` | `/collaborateur/{employee_id}/scenario` | Simule l'impact Avant/Après d'une action RH sur les leviers aggravants d'un collaborateur. |
| `GET` | `/predictions/historique` | Journal d'audit des simulations enregistrées dans PostgreSQL (`predictions_logs`). |
| `GET` | `/consultations/historique` | Journal d'audit RGPD des consultations de dossiers (`consultations_logs`). |

---

## 6. Tests Automatisés & Intégration Continue (CI/CD)

La suite de tests couvre **95 % du code applicatif** (12 tests unitaires et fonctionnels isolés en mémoire) et est exécutée automatiquement par **GitHub Actions** (`.github/workflows/ci.yml`) à chaque `push` ou `pull_request` sur `main` et `dev` :

```powershell
uv run pytest -v --cov=app --cov-report=term-missing
```

