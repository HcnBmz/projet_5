# API de Prédiction d'Attrition RH & Simulation de Rétention

API REST sécurisée développée avec **FastAPI**, **Scikit-Learn**, **SHAP** et **PostgreSQL**, permettant aux équipes Ressources Humaines d'anticiper les risques de départ des collaborateurs, d'en comprendre les facteurs explicatifs et de simuler l'impact d'actions de rétention.

---

## 1. Architecture du Projet

* **`.github/workflows/ci_cd.yml`** : Pipeline CI/CD GitHub Actions (`pytest` + couverture à 100 %).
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
* **`tests/`** : Suite de 16 tests unitaires et fonctionnels (`pytest`).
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

* **Interface interactive Swagger UI :** `http://127.0.0.1:8000/docs` 
* **Identifiants de démonstration locale (bouton Authorize) :** `rh_admin` / `AttritionRH2026!` *(strictement réservés à la démonstration Docker locale ; remplacés par des secrets dédiés via GitHub Environments en Test et Production)*.
* **Accès pgAdmin 4 au conteneur PostgreSQL :** Hôte `localhost`, Port `5433`, Base `attrition_db`, Utilisateur `postgres`, Mot de passe `postgres_demo_password`.
* **Arrêt des conteneurs :** `docker compose down` (ajouter `-v` pour réinitialiser les volumes de données).

---

## 4. Installation et Lancement en Local sans Docker

### Prérequis
* Python 3.14+ et gestionnaire de paquets `uv`.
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

La suite de tests couvre **100 % du code applicatif** (16 tests unitaires et fonctionnels isolés en mémoire) et est exécutée automatiquement par **GitHub Actions** (`.github/workflows/ci_cd.yml`) à chaque `push` ou `pull_request` sur `main` et `dev` :

```powershell
uv run pytest -v --cov=app --cov-report=term-missing
```

---

## 7. Schéma Relationnel de la Base de Données (UML)

```mermaid
erDiagram
    EMPLOYEES {
        int id_employee PK "Identifiant unique collaborateur"
        int a_quitte_l_entreprise "Cible historique (0 = présent, 1 = parti)"
        varchar genre "Qualitatif natif"
        varchar statut_marital "Qualitatif natif"
        varchar departement "Qualitatif natif (indexé)"
        varchar poste "Qualitatif natif (levier RH)"
        varchar heures_supplementaires "Qualitatif natif (levier RH)"
        varchar domaine_etude "Qualitatif natif"
        varchar frequence_deplacement "Qualitatif natif (levier RH)"
        float revenu_mensuel "Numérique natif (levier RH)"
        float ratio_fixation_entreprise "Ratio natif [0.0 - 1.0]"
        float ratio_fixation_poste "Ratio natif [0.0 - 1.0]"
        float ratio_stabilite_management "Ratio natif [0.0 - 1.0]"
        float ratio_annees_sans_promotion "Ratio natif [0.0 - 1.0]"
        int age "Numérique natif"
        int nombre_experiences_precedentes "Numérique natif"
        int annees_experience_totale "Numérique natif"
        int satisfaction_employee_environnement "Numérique natif (1-4)"
        int note_evaluation_precedente "Numérique natif (1-4)"
        int niveau_hierarchique_poste "Numérique natif (levier RH, 1-5)"
        int satisfaction_employee_nature_travail "Numérique natif (1-4)"
        int satisfaction_employee_equipe "Numérique natif (1-4)"
        int satisfaction_employee_equilibre_pro_perso "Numérique natif (1-4)"
        int note_evaluation_actuelle "Numérique natif (3-4)"
        int augmentation_salaire_precedente "Numérique natif (%)"
        int nombre_participation_pee "Numérique natif (0-3)"
        int nb_formations_suivies "Numérique natif (levier RH)"
        int distance_domicile_travail "Numérique natif (levier RH, km)"
        int niveau_education "Numérique natif (1-5)"
        int note_evaluation_evol "Numérique natif (-1 à 3)"
        int variables_recod_x5 "5 variables recodées (_recod)"
        float variables_scaled_x16 "16 variables normalisées (_scaled)"
    }

    PREDICTIONS_LOGS {
        int id PK "Auto-incrémenté"
        timestamptz created_at "Horodatage UTC"
        varchar utilisateur "Identifiant RH authentifié"
        varchar endpoint "Route POST appelée"
        int employee_id FK "Nullable (NULL si simulation libre)"
        json inputs_json "Données d'entrée soumises"
        json outputs_json "Probabilité, décision et facteurs SHAP"
    }

    CONSULTATIONS_LOGS {
        int id PK "Auto-incrémenté"
        timestamptz created_at "Horodatage UTC"
        varchar utilisateur "Identifiant RH authentifié"
        varchar endpoint "Route GET appelée"
        int employee_id FK "Collaborateur consulté (ON DELETE SET NULL)"
        json parametres_requete_json "Filtres ou identifiant requis"
        int nb_resultats "Nombre d'éléments retournés"
    }

    EMPLOYEES ||--o{ PREDICTIONS_LOGS : "fait l'objet de (0..N)"
    EMPLOYEES ||--o{ CONSULTATIONS_LOGS : "est consulté dans (0..N)"
```

---

## 8. Sécurité, Authentification et Gestion des Accès

L'accès aux données RH sensibles et aux prédictions du modèle est protégé par plusieurs mécanismes conformes aux bonnes pratiques de sécurité applicative et au RGPD :

* **Authentification OAuth2 & Jetons JWT :** L'ensemble des endpoints métier exige une authentification préalable via la route `POST /auth/token`. Après vérification des identifiants, l'API délivre un jeton **JWT signé (algorithme HS256)** avec une durée de validité limitée (`ACCESS_TOKEN_EXPIRE_MINUTES = 60` par défaut), à transmettre dans l'en-tête HTTP `Authorization: Bearer <token>`.
* **Hachage des mots de passe :** Aucun mot de passe n'est stocké ni comparé en clair en mémoire ; les empreintes sont générées et vérifiées via l'algorithme de hachage cryptographique **`bcrypt`** (`passlib`).
* **Gestion sécurisée des secrets et des environnements :**
  * Les paramètres sensibles (`DATABASE_URL`, `SECRET_KEY`, `ADMIN_PASSWORD`) sont externalisés dans un fichier `.env` strictement exclu du suivi Git via `.gitignore` (seul le gabarit neutre `.env.example` est versionné).
  * Dans le pipeline CI/CD GitHub Actions, les clés sont cloisonnées par environnement (`test` et `production`) via les **GitHub Environments Secrets**.
  * Le comportement de l'API s'adapte à la variable `ENVIRONMENT` : en mode `production`, les interfaces interactives `/docs` et `/redoc` sont automatiquement désactivées pour réduire la surface d'exposition.
  * Les identifiants et mot de passe de démonstration sont strictement réservés à l'environnement de démonstration locale Docker ; en environnements Test et Production, ils sont remplacés par des secrets dédiés injectés via GitHub Environments. 
* **Traçabilité et conformité RGPD :** Chaque consultation de dossier collaborateur et chaque prédiction sont horodatées et associées à l'identifiant de l'utilisateur authentifié dans PostgreSQL (`consultations_logs` et `predictions_logs`).

---

## 9. Processus de Stockage, Gestion des Données et Besoins Analytiques

### Processus de stockage et cycle de vie des données
* **Initialisation idempotente (`scripts/init_db.py`) :** Au démarrage de l'application ou du conteneur Docker, le script vérifie l'état de la base `attrition_db`, crée les tables relationnelles si elles n'existent pas et importe les 1 470 collaborateurs de référence (`data/Z_final.csv`) uniquement si la table `employees` est vide, garantissant l'absence de doublons.
* **Architecture hybride Relationnel / JSON :**
  * La table maîtresse `employees` structure de manière typée et indexée (notamment sur `departement` et `id_employee`) les variables natives et préparées nécessaires aux requêtes filtrées rapides.
  * Les tables d'audit `predictions_logs` et `consultations_logs` utilisent le type **`JSON`** de PostgreSQL pour conserver l'intégralité des requêtes (`inputs_json`, `parametres_requete_json`) et des résultats détaillés (`outputs_json`, contributions SHAP), assurant une traçabilité immuable et évolutive sans modification lourde du schéma.
* **Intégrité référentielle :** Les clés étrangères (`employee_id`) relient les journaux d'audit aux collaborateurs tout en autorisant les simulations libres (*Ad hoc* avec `employee_id = NULL`) et en préservant l'historique d'audit lors de la suppression éventuelle d'un profil (`ON DELETE SET NULL`).

### Exploitation analytique et besoins Tableau de Bord (BI)
Les données centralisées dans PostgreSQL sont structurées pour alimenter directement un outil de Business Intelligence (Power BI, Tableau, Metabase) destiné à la Direction des Ressources Humaines :
* **Cartographie et suivi du risque d'attrition :** Croisement entre `employees` et `predictions_logs` pour suivre le taux de collaborateurs à risque par département, poste, tranche d'âge ou ancienneté, et mesurer l'évolution du risque dans le temps.
* **Analyse macro des leviers de rétention (SHAP) :** Agrégation des facteurs explicatifs enregistrés dans `outputs_json` afin d'identifier les causes structurelles de départ à l'échelle de l'entreprise (ex. impact des heures supplémentaires, de la fréquence des déplacements ou des écarts de rémunération) et orienter les plans d'action RH globaux.
* **Évaluation de l'efficacité des scénarios :** Comparaison des probabilités Avant/Après issues des simulations `/scenario` pour quantifier le gain potentiel de rétention associé à chaque type de mesure (augmentation salariale, formation, mobilité interne).
* **Pilotage de l'usage et audit RGPD :** Exploitation de `consultations_logs` pour mesurer l'adoption de l'outil par les équipes RH (volume d'appels, endpoints les plus sollicités) et assurer le contrôle des accès aux données personnelles.

