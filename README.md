# API de PrÃ©diction d'Attrition RH & Simulation de RÃ©tention

API REST sÃ©curisÃ©e dÃ©veloppÃ©e avec **FastAPI**, **Scikit-Learn**, **SHAP** et **PostgreSQL**, permettant aux Ã©quipes Ressources Humaines d'anticiper les risques de dÃ©part des collaborateurs, d'en comprendre les facteurs explicatifs et de simuler l'impact d'actions de rÃ©tention.

---

## 1. Architecture du Projet

* **`.github/workflows/ci_cd.yml`** : Pipeline CI/CD GitHub Actions (`pytest` + couverture Ã  100 %).
* **`app/`** : CÅ“ur de l'application FastAPI :
  * `auth.py` : Authentification JWT OAuth2 et hachage sÃ©curisÃ© `bcrypt`.
  * `config.py` : Gestion centralisÃ©e des variables d'environnement (`.env`).
  * `database.py` : Connexion SQLAlchemy Ã  PostgreSQL.
  * `main.py` : Endpoints REST documentÃ©s sous Swagger / OpenAPI.
  * `ml_service.py` : Conversion mÃ©tier, prÃ©diction ML et explicabilitÃ© locale SHAP.
  * `models_db.py` : ModÃ¨les ORM PostgreSQL (`employees`, `predictions_logs`, `consultations_logs`).
  * `schemas.py` : Validation stricte des entrÃ©es et sorties avec Pydantic.
  * `transformers.py` : Encodeur hiÃ©rarchique personnalisÃ© (`HierarchicalTargetEncoder`).
* **`data/Z_final.csv`** : Jeu de donnÃ©es RH de rÃ©fÃ©rence (1 470 collaborateurs).
* **`models_ml/modele_attrition_rh.joblib`** : ArtÃ©fact du modÃ¨le ML entraÃ®nÃ© et calibrÃ©.
* **`scripts/`** : Scripts reproductibles de gestion :
  * `train_model.py` : EntraÃ®nement, optimisation des hyperparamÃ¨tres et export du modÃ¨le.
  * `init_db.py` : CrÃ©ation des tables PostgreSQL et chargement initial des donnÃ©es.
* **`tests/`** : Suite de 16 tests unitaires et fonctionnels (`pytest`).
* **`Dockerfile` & `docker-compose.yml`** : Conteneurisation complÃ¨te (API FastAPI + PostgreSQL) pour dÃ©monstration locale ou dÃ©ploiement Cloud.
* **`.env.example`** : ModÃ¨le de configuration des variables d'environnement.
* **`pyproject.toml` & `uv.lock`** : Gestion dÃ©terministe des dÃ©pendances avec `uv`.

---

## 2. Performances du ModÃ¨le & ExplicabilitÃ©

* **Pipeline ML :** RÃ©gression Logistique rÃ©gularisÃ©e prÃ©cÃ©dÃ©e d'un encodage cible hiÃ©rarchique (`HierarchicalTargetEncoder`) sur 12 variables qualitatives et d'une transformation non linÃ©aire par splines (`SplineTransformer`) sur 16 variables numÃ©riques normalisÃ©es.
* **Seuil de dÃ©cision mÃ©tier :** `0.2016` (optimisÃ© par validation croisÃ©e sur le **Score F2**, valorisant 4 fois plus la dÃ©tection des dÃ©parts que les faux positifs).
* **Performances sur le jeu de test :**
  * **ROC-AUC :** `0.8308`
  * **PR-AUC :** `0.6341`
  * **Score F2 :** `0.6792`
* **ExplicabilitÃ© locale (SHAP) :** Calcul instantanÃ© des contributions via `shap.LinearExplainer` agrÃ©gÃ©es par variable mÃ©tier native. Pour les simulations de scÃ©narios, l'API filtre automatiquement les **7 leviers d'action RH** : `poste`, `heures_supplementaires`, `frequence_deplacement`, `revenu_mensuel`, `nb_formations_suivies`, `distance_domicile_travail`, `niveau_hierarchique_poste`.

---

## 3. Lancement rapide avec Docker Compose (RecommandÃ©)

### PrÃ©requis
* **Docker Desktop** dÃ©marrÃ© sur votre poste.

### DÃ©marrage en une commande
```powershell
# Construit l'image et dÃ©marre PostgreSQL + l'API FastAPI (avec initialisation automatique des tables)
docker compose up --build -d

# Suivre les logs de dÃ©marrage
docker compose logs -f api
```

* **Interface interactive Swagger UI :** `http://127.0.0.1:8000/docs` 
* **Identifiants de dÃ©monstration locale (bouton Authorize) :** `rh_admin` / `AttritionRH2026!` *(strictement rÃ©servÃ©s Ã  la dÃ©monstration Docker locale ; remplacÃ©s par des secrets dÃ©diÃ©s via GitHub Environments en Test et Production)*.
* **AccÃ¨s pgAdmin 4 au conteneur PostgreSQL :** HÃ´te `localhost`, Port `5433`, Base `attrition_db`, Utilisateur `postgres`, Mot de passe `postgres_demo_password`.
* **ArrÃªt des conteneurs :** `docker compose down` (ajouter `-v` pour rÃ©initialiser les volumes de donnÃ©es).

---

## 4. Installation et Lancement en Local sans Docker

### PrÃ©requis
* Python 3.14+ et gestionnaire de paquets `uv`.
* Serveur **PostgreSQL** actif avec une base nommÃ©e `attrition_db`.

### Ã‰tapes
```powershell
# 1. Installer les dÃ©pendances exactes de l'environnement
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

| MÃ©thode | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | VÃ©rification de l'Ã©tat de santÃ© de l'API (`health_check`). |
| `POST` | `/prediction/simulation` | Simulation libre (*Ad hoc*) Ã  partir de 28 variables mÃ©tier brutes et calcul des Top N facteurs SHAP. |
| `GET` | `/collaborateur/liste_critique` | Radar RH des collaborateurs prÃ©sents Ã  risque, affichant uniquement leurs leviers aggravants. |
| `GET` | `/collaborateur/{employee_id}/leviers_critiques` | PrÃ©pare le dictionnaire des variables leviers aggravantes d'un collaborateur prÃ©cis. |
| `POST` | `/collaborateur/{employee_id}/scenario` | Simule l'impact Avant/AprÃ¨s d'une action RH sur les leviers aggravants d'un collaborateur. |
| `GET` | `/predictions/historique` | Journal d'audit des simulations enregistrÃ©es dans PostgreSQL (`predictions_logs`). |
| `GET` | `/consultations/historique` | Journal d'audit RGPD des consultations de dossiers (`consultations_logs`). |

---

## 6. Tests AutomatisÃ©s & IntÃ©gration Continue (CI/CD)

La suite de tests couvre **100 % du code applicatif** (16 tests unitaires et fonctionnels isolÃ©s en mÃ©moire) et est exÃ©cutÃ©e automatiquement par **GitHub Actions** (`.github/workflows/ci_cd.yml`) Ã  chaque `push` ou `pull_request` sur `main` et `dev` :

```powershell
uv run pytest -v --cov=app --cov-report=term-missing
```

---

## 7. SchÃ©ma Relationnel de la Base de DonnÃ©es (UML)

```mermaid
erDiagram
    EMPLOYEES {
        int id_employee PK "Identifiant unique collaborateur"
        int a_quitte_l_entreprise "Cible historique (0 = prÃ©sent, 1 = parti)"
        varchar genre "Qualitatif natif"
        varchar statut_marital "Qualitatif natif"
        varchar departement "Qualitatif natif (indexÃ©)"
        varchar poste "Qualitatif natif (levier RH)"
        varchar heures_supplementaires "Qualitatif natif (levier RH)"
        varchar domaine_etude "Qualitatif natif"
        varchar frequence_deplacement "Qualitatif natif (levier RH)"
        float revenu_mensuel "NumÃ©rique natif (levier RH)"
        float ratio_fixation_entreprise "Ratio natif [0.0 - 1.0]"
        float ratio_fixation_poste "Ratio natif [0.0 - 1.0]"
        float ratio_stabilite_management "Ratio natif [0.0 - 1.0]"
        float ratio_annees_sans_promotion "Ratio natif [0.0 - 1.0]"
        int age "NumÃ©rique natif"
        int nombre_experiences_precedentes "NumÃ©rique natif"
        int annees_experience_totale "NumÃ©rique natif"
        int satisfaction_employee_environnement "NumÃ©rique natif (1-4)"
        int note_evaluation_precedente "NumÃ©rique natif (1-4)"
        int niveau_hierarchique_poste "NumÃ©rique natif (levier RH, 1-5)"
        int satisfaction_employee_nature_travail "NumÃ©rique natif (1-4)"
        int satisfaction_employee_equipe "NumÃ©rique natif (1-4)"
        int satisfaction_employee_equilibre_pro_perso "NumÃ©rique natif (1-4)"
        int note_evaluation_actuelle "NumÃ©rique natif (3-4)"
        int augmentation_salaire_precedente "NumÃ©rique natif (%)"
        int nombre_participation_pee "NumÃ©rique natif (0-3)"
        int nb_formations_suivies "NumÃ©rique natif (levier RH)"
        int distance_domicile_travail "NumÃ©rique natif (levier RH, km)"
        int niveau_education "NumÃ©rique natif (1-5)"
        int note_evaluation_evol "NumÃ©rique natif (-1 Ã  3)"
        int variables_recod_x5 "5 variables recodÃ©es (_recod)"
        float variables_scaled_x16 "16 variables normalisÃ©es (_scaled)"
    }

    PREDICTIONS_LOGS {
        int id PK "Auto-incrÃ©mentÃ©"
        timestamptz created_at "Horodatage UTC"
        varchar utilisateur "Identifiant RH authentifiÃ©"
        varchar endpoint "Route POST appelÃ©e"
        int employee_id FK "Nullable (NULL si simulation libre)"
        json inputs_json "DonnÃ©es d'entrÃ©e soumises"
        json outputs_json "ProbabilitÃ©, dÃ©cision et facteurs SHAP"
    }

    CONSULTATIONS_LOGS {
        int id PK "Auto-incrÃ©mentÃ©"
        timestamptz created_at "Horodatage UTC"
        varchar utilisateur "Identifiant RH authentifiÃ©"
        varchar endpoint "Route GET appelÃ©e"
        int employee_id FK "Collaborateur consultÃ© (ON DELETE SET NULL)"
        json parametres_requete_json "Filtres ou identifiant requis"
        int nb_resultats "Nombre d'Ã©lÃ©ments retournÃ©s"
    }

    EMPLOYEES ||--o{ PREDICTIONS_LOGS : "fait l'objet de (0..N)"
    EMPLOYEES ||--o{ CONSULTATIONS_LOGS : "est consultÃ© dans (0..N)"
```

---

## 8. SÃ©curitÃ©, Authentification et Gestion des AccÃ¨s

L'accÃ¨s aux donnÃ©es RH sensibles et aux prÃ©dictions du modÃ¨le est protÃ©gÃ© par plusieurs mÃ©canismes conformes aux bonnes pratiques de sÃ©curitÃ© applicative et au RGPD :

* **Authentification OAuth2 & Jetons JWT :** L'ensemble des endpoints mÃ©tier exige une authentification prÃ©alable via la route `POST /auth/token`. AprÃ¨s vÃ©rification des identifiants, l'API dÃ©livre un jeton **JWT signÃ© (algorithme HS256)** avec une durÃ©e de validitÃ© limitÃ©e (`ACCESS_TOKEN_EXPIRE_MINUTES = 60` par dÃ©faut), Ã  transmettre dans l'en-tÃªte HTTP `Authorization: Bearer <token>`.
* **Hachage des mots de passe :** Aucun mot de passe n'est stockÃ© ni comparÃ© en clair en mÃ©moire ; les empreintes sont gÃ©nÃ©rÃ©es et vÃ©rifiÃ©es via l'algorithme de hachage cryptographique **`bcrypt`** (`passlib`).
* **Gestion sÃ©curisÃ©e des secrets et des environnements :**
  * Les paramÃ¨tres sensibles (`DATABASE_URL`, `SECRET_KEY`, `ADMIN_PASSWORD`) sont externalisÃ©s dans un fichier `.env` strictement exclu du suivi Git via `.gitignore` (seul le gabarit neutre `.env.example` est versionnÃ©).
  * Dans le pipeline CI/CD GitHub Actions, les clÃ©s sont cloisonnÃ©es par environnement (`test` et `production`) via les **GitHub Environments Secrets**.
  * Le comportement de l'API s'adapte Ã  la variable `ENVIRONMENT` : en mode `production`, les interfaces interactives `/docs` et `/redoc` sont automatiquement dÃ©sactivÃ©es pour rÃ©duire la surface d'exposition.
  * Les identifiants et mot de passe de dÃ©monstration sont strictement rÃ©servÃ©s Ã  l'environnement de dÃ©monstration locale Docker ; en environnements Test et Production, ils sont remplacÃ©s par des secrets dÃ©diÃ©s injectÃ©s via GitHub Environments. 
* **TraÃ§abilitÃ© et conformitÃ© RGPD :** Chaque consultation de dossier collaborateur et chaque prÃ©diction sont horodatÃ©es et associÃ©es Ã  l'identifiant de l'utilisateur authentifiÃ© dans PostgreSQL (`consultations_logs` et `predictions_logs`).

---

## 9. Processus de Stockage, Gestion des DonnÃ©es et Besoins Analytiques

### Processus de stockage et cycle de vie des donnÃ©es
* **Initialisation idempotente (`scripts/init_db.py`) :** Au dÃ©marrage de l'application ou du conteneur Docker, le script vÃ©rifie l'Ã©tat de la base `attrition_db`, crÃ©e les tables relationnelles si elles n'existent pas et importe les 1 470 collaborateurs de rÃ©fÃ©rence (`data/Z_final.csv`) uniquement si la table `employees` est vide, garantissant l'absence de doublons.
* **Architecture hybride Relationnel / JSON :**
  * La table maÃ®tresse `employees` structure de maniÃ¨re typÃ©e et indexÃ©e (notamment sur `departement` et `id_employee`) les variables natives et prÃ©parÃ©es nÃ©cessaires aux requÃªtes filtrÃ©es rapides.
  * Les tables d'audit `predictions_logs` et `consultations_logs` utilisent le type **`JSON`** de PostgreSQL pour conserver l'intÃ©gralitÃ© des requÃªtes (`inputs_json`, `parametres_requete_json`) et des rÃ©sultats dÃ©taillÃ©s (`outputs_json`, contributions SHAP), assurant une traÃ§abilitÃ© immuable et Ã©volutive sans modification lourde du schÃ©ma.
* **IntÃ©gritÃ© rÃ©fÃ©rentielle :** Les clÃ©s Ã©trangÃ¨res (`employee_id`) relient les journaux d'audit aux collaborateurs tout en autorisant les simulations libres (*Ad hoc* avec `employee_id = NULL`) et en prÃ©servant l'historique d'audit lors de la suppression Ã©ventuelle d'un profil (`ON DELETE SET NULL`).

### Exploitation analytique et besoins Tableau de Bord (BI)
Les donnÃ©es centralisÃ©es dans PostgreSQL sont structurÃ©es pour alimenter directement un outil de Business Intelligence (Power BI, Tableau, Metabase) destinÃ© Ã  la Direction des Ressources Humaines :
* **Cartographie et suivi du risque d'attrition :** Croisement entre `employees` et `predictions_logs` pour suivre le taux de collaborateurs Ã  risque par dÃ©partement, poste, tranche d'Ã¢ge ou anciennetÃ©, et mesurer l'Ã©volution du risque dans le temps.
* **Analyse macro des leviers de rÃ©tention (SHAP) :** AgrÃ©gation des facteurs explicatifs enregistrÃ©s dans `outputs_json` afin d'identifier les causes structurelles de dÃ©part Ã  l'Ã©chelle de l'entreprise (ex. impact des heures supplÃ©mentaires, de la frÃ©quence des dÃ©placements ou des Ã©carts de rÃ©munÃ©ration) et orienter les plans d'action RH globaux.
* **Ã‰valuation de l'efficacitÃ© des scÃ©narios :** Comparaison des probabilitÃ©s Avant/AprÃ¨s issues des simulations `/scenario` pour quantifier le gain potentiel de rÃ©tention associÃ© Ã  chaque type de mesure (augmentation salariale, formation, mobilitÃ© interne).
* **Pilotage de l'usage et audit RGPD :** Exploitation de `consultations_logs` pour mesurer l'adoption de l'outil par les Ã©quipes RH (volume d'appels, endpoints les plus sollicitÃ©s) et assurer le contrÃ´le des accÃ¨s aux donnÃ©es personnelles.

