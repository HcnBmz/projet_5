import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler

# 1. Liste des 12 variables qualitatives natives (avant encodage)
CAT_FEATURES_NATIVES = [
    "genre",
    "statut_marital",
    "departement",
    "poste",
    "heures_supplementaires",
    "domaine_etude",
    "frequence_deplacement",
    "revenu_mensuel_recod",
    "ratio_fixation_entreprise_recod",
    "ratio_fixation_poste_recod",
    "ratio_stabilite_management_recod",
    "ratio_annees_sans_promotion_recod",
]

# 2. Liste des 16 variables continues déjà standardisées
NUM_FEATURES_SCALED = [
    "age_scaled",
    "nombre_experiences_precedentes_scaled",
    "annees_experience_totale_scaled",
    "satisfaction_employee_environnement_scaled",
    "note_evaluation_precedente_scaled",
    "niveau_hierarchique_poste_scaled",
    "satisfaction_employee_nature_travail_scaled",
    "satisfaction_employee_equipe_scaled",
    "satisfaction_employee_equilibre_pro_perso_scaled",
    "note_evaluation_actuelle_scaled",
    "augmentation_salaire_precedente_scaled",
    "nombre_participation_pee_scaled",
    "nb_formations_suivies_scaled",
    "distance_domicile_travail_scaled",
    "niveau_education_scaled",
    "note_evaluation_evol_scaled",
]

ALL_INPUT_FEATURES = CAT_FEATURES_NATIVES + NUM_FEATURES_SCALED
TARGET = "a_quitte_l_entreprise"


class HierarchicalTargetEncoder(BaseEstimator, TransformerMixin):
    """
    1. Encode chaque modalité par le complément à 1 du taux d'attrition lissé : 1 - mean(y)
    2. Fusionne les modalités par CAH (Ward pondéré par effectifs) avec sélection optimale de K
    3. Applique une standardisation (StandardScaler) sur les variables encodées résultantes
    """

    def __init__(self, smoothing=5.0, max_clusters=4, min_cluster_freq=0.05):
        self.smoothing = smoothing
        self.max_clusters = max_clusters
        self.min_cluster_freq = min_cluster_freq
        self.mappings_ = {}
        self.global_retention_ = None
        self.scaler_ = StandardScaler()
        self.n_clusters_per_col_ = {}

    def fit(self, X, y):
        X_arr = np.asarray(X)
        y_arr = np.asarray(y, dtype=float).ravel()

        self.global_retention_ = 1.0 - np.mean(y_arr)
        total_n = len(y_arr)
        min_count = max(2, int(np.ceil(self.min_cluster_freq * total_n)))

        self.mappings_ = {}
        self.n_clusters_per_col_ = {}
        encoded_train = np.zeros((total_n, X_arr.shape[-1]), dtype=float)

        for col_idx in range(X_arr.shape[-1]):
            col_series = pd.Series(X_arr[:, col_idx]).fillna("MANQUANT").astype(str)
            stats = (
                pd.DataFrame({"mod": col_series.values, "y": y_arr})
                .groupby("mod")["y"]
                .agg(["count", "mean"])
            )

            retention_raw = 1.0 - stats["mean"]
            smoothed_val = (
                stats["count"] * retention_raw
                + self.smoothing * self.global_retention_
            ) / (stats["count"] + self.smoothing)
            stats["encoded"] = smoothed_val

            n_modalities = len(stats)
            if n_modalities <= 2:
                mapping = stats["encoded"].to_dict()
                self.n_clusters_per_col_[col_idx] = n_modalities
            else:
                vals = stats["encoded"].values.reshape(-1, 1)
                counts = stats["count"].values

                n_mod = len(vals)
                dist_list = []
                for i in range(n_mod):
                    for j in range(i + 1, n_mod):
                        weight = np.sqrt(
                            (counts[i] * counts[j]) / (counts[i] + counts[j])
                        )
                        dist_list.append(abs(vals[i, 0] - vals[j, 0]) * weight)

                Z = linkage(np.array(dist_list), method="ward")

                best_k = 2
                best_score = -np.inf
                max_k = min(self.max_clusters, n_mod)

                for k in range(2, max_k + 1):
                    labels = fcluster(Z, t=k, criterion="maxclust")
                    cluster_counts = pd.Series(counts).groupby(labels).sum()
                    if (cluster_counts < min_count).any() and k > 2:
                        continue

                    total_mean = np.average(vals[:, 0], weights=counts)
                    ss_between = sum(
                        counts[labels == c].sum()
                        * (
                            np.average(vals[labels == c, 0], weights=counts[labels == c])
                            - total_mean
                        )
                        ** 2
                        for c in np.unique(labels)
                    )
                    ss_within = sum(
                        sum(
                            counts[labels == c]
                            * (
                                vals[labels == c, 0]
                                - np.average(
                                    vals[labels == c, 0], weights=counts[labels == c]
                                )
                            )
                            ** 2
                        )
                        for c in np.unique(labels)
                    )
                    score = (ss_between / (k - 1)) / (
                        ss_within / max(1, total_n - k) + 1e-9
                    )
                    if score > best_score:
                        best_score = score
                        best_k = k

                final_labels = fcluster(Z, t=best_k, criterion="maxclust")
                stats["cluster"] = final_labels

                cluster_means = {
                    c_id: np.average(grp["encoded"], weights=grp["count"])
                    for c_id, grp in stats.groupby("cluster")
                }

                stats["merged_encoded"] = stats["cluster"].map(cluster_means)
                mapping = stats["merged_encoded"].to_dict()
                self.n_clusters_per_col_[col_idx] = best_k

            self.mappings_[col_idx] = mapping
            encoded_train[:, col_idx] = (
                col_series.map(mapping).fillna(self.global_retention_).values
            )

        self.scaler_.fit(encoded_train)
        return self

    def transform(self, X):
        X_arr = np.asarray(X)
        encoded_out = np.zeros((len(X_arr), X_arr.shape[-1]), dtype=float)

        for col_idx in range(X_arr.shape[-1]):
            col_series = pd.Series(X_arr[:, col_idx]).fillna("MANQUANT").astype(str)
            mapping = self.mappings_[col_idx]
            encoded_out[:, col_idx] = (
                col_series.map(mapping).fillna(self.global_retention_).values
            )

        return self.scaler_.transform(encoded_out)

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            return np.array([f"{c}_merged_scaled" for c in CAT_FEATURES_NATIVES])
        return np.array([f"{c}_merged_scaled" for c in input_features])