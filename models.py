"""Modul Machine Learning (K-Means, Decision Tree, Naive Bayes) untuk PantauBalita.

Aturan ketat anti-kebocoran data:
- Fitur input HANYA: underweight, wasting, severe_wasting, overweight.
- Kolom stunting, tahun, id_wilayah, kabupaten_kota, dan provinsi TIDAK PERNAH masuk sebagai fitur model.
- Pembagian data latih/uji dilakukan berdasarkan tahun: latih 2013-2022, uji 2023-2025.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    silhouette_score,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
import streamlit as st

from data_loader import CATEGORY_ORDER, INDICATOR_SHORT

MODEL_FEATURES = ["underweight", "wasting", "severe_wasting", "overweight"]
MODEL_FEATURES_PCT = [f"{c}_pct" for c in MODEL_FEATURES]
MODEL_FEATURE_NAMES = [INDICATOR_SHORT[c] for c in MODEL_FEATURES]


@st.cache_resource(show_spinner="Melatih model klasifikasi (Decision Tree & Naive Bayes)...")
def train_classification_models(df: pd.DataFrame) -> dict:
    """Melatih DecisionTreeClassifier(max_depth=5, random_state=42) dan GaussianNB pada split tahun."""
    train_df = df[df["tahun"] <= 2022].copy()
    test_df = df[df["tahun"] >= 2023].copy()

    X_train = train_df[MODEL_FEATURES_PCT].to_numpy()
    y_train = train_df["label_stunting"].astype(str).to_numpy()
    X_test = test_df[MODEL_FEATURES_PCT].to_numpy()
    y_test = test_df["label_stunting"].astype(str).to_numpy()

    models = {
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "Naive Bayes": GaussianNB(),
    }

    results = {}
    for name, clf in models.items():
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        acc = float(accuracy_score(y_test, y_pred))
        prec, rec, f1, sup = precision_recall_fscore_support(
            y_test, y_pred, labels=CATEGORY_ORDER, zero_division=0
        )
        macro_f1 = float(np.mean(f1))
        cm = confusion_matrix(y_test, y_pred, labels=CATEGORY_ORDER)

        per_class_df = pd.DataFrame(
            {
                "Kategori": CATEGORY_ORDER,
                "Presisi": prec * 100.0,
                "Recall": rec * 100.0,
                "F1-Score": f1 * 100.0,
                "Jumlah Uji": sup.astype(int),
            }
        )

        results[name] = {
            "estimator": clf,
            "accuracy": acc,
            "macro_f1": macro_f1,
            "per_class": per_class_df,
            "confusion_matrix": cm,
            "y_pred": y_pred,
        }

    dt_clf = results["Decision Tree"]["estimator"]
    importance_df = pd.DataFrame(
        {
            "Fitur": MODEL_FEATURE_NAMES,
            "Pentingnya (%)": dt_clf.feature_importances_ * 100.0,
        }
    ).sort_values("Pentingnya (%)", ascending=True)

    return {
        "train_years": (int(train_df["tahun"].min()), int(train_df["tahun"].max())),
        "test_years": (int(test_df["tahun"].min()), int(test_df["tahun"].max())),
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "models": results,
        "feature_importance": importance_df,
    }


@st.cache_data(show_spinner="Mengevaluasi K-Means untuk k=2 sampai 6...")
def evaluate_kmeans_range(df: pd.DataFrame) -> dict:
    """Menjalankan K-Means untuk k=2..6 pada 4 fitur terstandarisasi dan memilih k terbaik."""
    X_raw = df[MODEL_FEATURES_PCT].to_numpy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    explained_var = pca.explained_variance_ratio_ * 100.0

    metrics = []
    labels_by_k = {}
    for k in range(2, 7):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        lbls = km.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, lbls))
        metrics.append(
            {
                "k": k,
                "inertia": float(km.inertia_),
                "silhouette": sil,
            }
        )
        labels_by_k[k] = lbls

    metrics_df = pd.DataFrame(metrics)
    best_k = int(metrics_df.loc[metrics_df["silhouette"].idxmax(), "k"])

    return {
        "metrics_df": metrics_df,
        "best_k": best_k,
        "labels_by_k": labels_by_k,
        "pca_coords": X_pca,
        "pca_explained_var": explained_var,
    }


def build_cluster_profile(df: pd.DataFrame, cluster_labels: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Menyusun data ber-cluster dan ringkasan profil tiap cluster (stunting hanya untuk interpretasi)."""
    df_c = df.copy()
    # Urutkan label cluster berdasarkan rata-rata underweight+wasting agar penomoran konsisten
    df_c["_raw_cluster"] = cluster_labels
    order = (
        df_c.groupby("_raw_cluster")[["underweight_pct", "wasting_pct"]]
        .mean()
        .sum(axis=1)
        .sort_values()
        .index.tolist()
    )
    remap = {old: idx + 1 for idx, old in enumerate(order)}
    df_c["Cluster"] = df_c["_raw_cluster"].map(lambda c: f"Cluster {remap[c]}")

    agg_cols = MODEL_FEATURES_PCT + ["stunting_pct"]
    profile = (
        df_c.groupby("Cluster", as_index=False)
        .agg(
            Jumlah_Data=("id_wilayah", "count"),
            Underweight_Pct=("underweight_pct", "mean"),
            Wasting_Pct=("wasting_pct", "mean"),
            Severe_Wasting_Pct=("severe_wasting_pct", "mean"),
            Overweight_Pct=("overweight_pct", "mean"),
            Stunting_Interpretasi_Pct=("stunting_pct", "mean"),
        )
        .sort_values("Cluster")
    )

    # Beri deskripsi singkat otomatis berdasarkan karakteristik cluster
    overall_uw = df_c["underweight_pct"].mean()
    overall_st = df_c["stunting_pct"].mean()
    descriptions = []
    for _, row in profile.iterrows():
        if row["Underweight_Pct"] >= overall_uw and row["Stunting_Interpretasi_Pct"] >= overall_st:
            desc = "Beban gizi kurang & kerentanan lebih tinggi"
        elif row["Underweight_Pct"] < overall_uw and row["Overweight_Pct"] >= df_c["overweight_pct"].mean():
            desc = "Gizi kurang lebih rendah, kecenderungan gizi lebih relatif tinggi"
        else:
            desc = "Beban gizi kurang & kerentanan lebih rendah"
        descriptions.append(desc)
    profile["Karakteristik"] = descriptions

    return df_c.drop(columns=["_raw_cluster"]), profile
