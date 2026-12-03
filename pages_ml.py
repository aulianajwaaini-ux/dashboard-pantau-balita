"""Halaman 5: Pengelompokan (K-Means) dan Klasifikasi (Decision Tree & Naive Bayes)."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from charts import apply_clean_layout, render_chart_with_notes, render_insight_banner
from data_loader import CATEGORY_COLORS, CATEGORY_ORDER, NEUTRAL_ACCENT, NEUTRAL_PRIMARY, NEUTRAL_SECONDARY
from models import (
    MODEL_FEATURE_NAMES,
    build_cluster_profile,
    evaluate_kmeans_range,
    train_classification_models,
)

CLUSTER_COLORS = ["#0D9488", "#D97706", "#0284C7", "#7C3AED", "#BE123C", "#475569"]


def _build_elbow_silhouette_fig(metrics_df: pd.DataFrame, best_k: int) -> tuple[go.Figure, str]:
    """Membuat Grafik Garis/Kurva Elbow (Inertia) dan Silhouette Score untuk k=2..6."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Kurva Elbow (Inertia)", "Kurva Silhouette Score"),
    )
    fig.add_trace(
        go.Scatter(
            x=metrics_df["k"],
            y=metrics_df["inertia"],
            mode="lines+markers",
            name="Inertia",
            line=dict(color=NEUTRAL_PRIMARY, width=2.8),
            marker=dict(size=8, color=NEUTRAL_PRIMARY),
            hovertemplate="k = %{x}<br>Inertia: %{y:,.1f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=metrics_df["k"],
            y=metrics_df["silhouette"],
            mode="lines+markers",
            name="Silhouette Score",
            line=dict(color=NEUTRAL_ACCENT, width=2.8),
            marker=dict(
                size=[12 if k == best_k else 8 for k in metrics_df["k"]],
                color=["#DC2626" if k == best_k else NEUTRAL_ACCENT for k in metrics_df["k"]],
            ),
            hovertemplate="k = %{x}<br>Silhouette: %{y:.4f}<extra></extra>",
        ),
        row=1,
        col=2,
    )
    fig.update_xaxes(title_text="Jumlah Cluster (k)", dtick=1, row=1, col=1)
    fig.update_xaxes(title_text="Jumlah Cluster (k)", dtick=1, row=1, col=2)
    fig.update_yaxes(title_text="Inertia (WCSS)", row=1, col=1)
    fig.update_yaxes(title_text="Silhouette Score", row=1, col=2)
    fig.update_layout(
        title="Grafik Kurva: Evaluasi Jumlah Cluster K-Means (k = 2 sampai 6)",
        showlegend=False,
    )
    apply_clean_layout(fig, height=390)

    best_sil = float(metrics_df.loc[metrics_df["k"] == best_k, "silhouette"].iloc[0])
    explain = (
        f"Kurva Elbow memperlihatkan penurunan inertia paling tajam dari k=2 ke k=3, sementara kurva "
        f"Silhouette mencapai puncak tertinggi pada k={best_k} dengan skor {best_sil:.3f}. "
        f"Karena itu k={best_k} dipilih sebagai jumlah cluster paling kohesif secara matematis."
    )
    return fig, explain


def _build_pca_scatter_fig(
    df_clustered: pd.DataFrame, pca_coords: np.ndarray, explained_var: np.ndarray
) -> tuple[go.Figure, str]:
    """Membuat Scatter Plot cluster K-Means pada proyeksi PCA 2 dimensi."""
    plot_df = df_clustered.copy()
    plot_df["PC1"] = pca_coords[:, 0]
    plot_df["PC2"] = pca_coords[:, 1]
    clusters = sorted(plot_df["Cluster"].unique())

    fig = go.Figure()
    for idx, cl in enumerate(clusters):
        sub = plot_df[plot_df["Cluster"] == cl]
        fig.add_trace(
            go.Scatter(
                x=sub["PC1"],
                y=sub["PC2"],
                mode="markers",
                name=cl,
                marker=dict(color=CLUSTER_COLORS[idx % len(CLUSTER_COLORS)], size=6, opacity=0.62),
                customdata=np.stack(
                    [
                        sub["kabupaten_kota"],
                        sub["provinsi"],
                        sub["tahun"].astype(str),
                        sub["underweight_pct"],
                        sub["wasting_pct"],
                        sub["stunting_pct"],
                    ],
                    axis=-1,
                ),
                hovertemplate=(
                    "<b>%{customdata[0]}</b> (%{customdata[1]}, %{customdata[2]})<br>"
                    f"{cl}<br>"
                    "Underweight: %{customdata[3]:.1f}% | Wasting: %{customdata[4]:.1f}%<br>"
                    "Stunting (interpretasi): %{customdata[5]:.1f}%<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title="Scatter Plot (PCA 2 Dimensi): Sebaran Wilayah Hasil Klasterisasi K-Means",
        xaxis_title=f"Komponen Utama 1 ({explained_var[0]:.1f}% varians)",
        yaxis_title=f"Komponen Utama 2 ({explained_var[1]:.1f}% varians)",
    )
    apply_clean_layout(fig, height=430, legend_title="Kelompok Cluster")

    explain = (
        f"Proyeksi PCA 2 dimensi merangkum {explained_var.sum():.1f}% varians dari empat fitur input "
        f"(underweight, wasting, severe wasting, overweight). Pemisahan kelompok terlihat paling jelas "
        f"di sepanjang sumbu Komponen Utama 1 yang merepresentasikan tingkat beban gizi kurang."
    )
    return fig, explain


def _build_cluster_count_bar(profile_df: pd.DataFrame) -> tuple[go.Figure, str]:
    """Membuat Bar Chart jumlah observasi wilayah per cluster."""
    fig = go.Figure(
        go.Bar(
            x=profile_df["Cluster"],
            y=profile_df["Jumlah_Data"],
            marker_color=[CLUSTER_COLORS[i % len(CLUSTER_COLORS)] for i in range(len(profile_df))],
            text=[f"{int(v):,}" for v in profile_df["Jumlah_Data"]],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>Jumlah catatan wilayah: %{y:,}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Bar Chart: Jumlah Catatan Wilayah per Cluster",
        xaxis_title="Cluster",
        yaxis_title="Jumlah Catatan Wilayah",
        yaxis=dict(range=[0, profile_df["Jumlah_Data"].max() * 1.18]),
    )
    apply_clean_layout(fig, height=390)

    top_c = profile_df.sort_values("Jumlah_Data", ascending=False).iloc[0]
    low_c = profile_df.sort_values("Jumlah_Data", ascending=True).iloc[0]
    total = int(profile_df["Jumlah_Data"].sum())
    explain = (
        f"Dari {total:,} catatan wilayah, {top_c['Cluster']} menampung anggota terbanyak "
        f"({int(top_c['Jumlah_Data']):,} atau {top_c['Jumlah_Data']/total*100:.1f}%), sedangkan "
        f"{low_c['Cluster']} memiliki anggota paling sedikit ({int(low_c['Jumlah_Data']):,} atau "
        f"{low_c['Jumlah_Data']/total*100:.1f}%)."
    )
    return fig, explain


def _build_cluster_radar_fig(profile_df: pd.DataFrame) -> tuple[go.Figure, str]:
    """Membuat Radar Chart profil indikator tiap cluster (4 fitur input + stunting untuk interpretasi)."""
    cols = [
        "Underweight_Pct",
        "Wasting_Pct",
        "Severe_Wasting_Pct",
        "Overweight_Pct",
        "Stunting_Interpretasi_Pct",
    ]
    axis_labels = [
        "Underweight (%)",
        "Wasting (%)",
        "Severe Wasting (%)",
        "Overweight (%)",
        "Stunting* (%)",
    ]
    # Normalisasi per indikator (min-max relatif terhadap max profil + sedikit margin) agar skala terbaca di radar
    max_vals = profile_df[cols].max().replace(0, 1.0)

    fig = go.Figure()
    for idx, (_, row) in enumerate(profile_df.iterrows()):
        raw_vals = [float(row[c]) for c in cols]
        norm_vals = [raw_vals[i] / float(max_vals.iloc[i]) * 100.0 for i in range(len(cols))]
        fig.add_trace(
            go.Scatterpolar(
                r=norm_vals + [norm_vals[0]],
                theta=axis_labels + [axis_labels[0]],
                fill="toself",
                opacity=0.45,
                name=row["Cluster"],
                line=dict(color=CLUSTER_COLORS[idx % len(CLUSTER_COLORS)], width=2.2),
                customdata=raw_vals + [raw_vals[0]],
                hovertemplate=(
                    f"<b>{row['Cluster']}</b><br>"
                    "%{theta}: %{customdata:.2f}%<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title="Radar Chart: Profil Rata-rata Indikator per Cluster (Skala Relatif 0–100)",
        polar=dict(radialaxis=dict(visible=True, range=[0, 105], ticksuffix="")),
    )
    apply_clean_layout(fig, height=420, legend_title="Cluster")

    high_st = profile_df.sort_values("Stunting_Interpretasi_Pct", ascending=False).iloc[0]
    low_st = profile_df.sort_values("Stunting_Interpretasi_Pct", ascending=True).iloc[0]
    explain = (
        f"{high_st['Cluster']} memiliki profil kerentanan gizi lebih berat dengan rata-rata underweight "
        f"{high_st['Underweight_Pct']:.1f}% dan rata-rata stunting (untuk interpretasi) "
        f"{high_st['Stunting_Interpretasi_Pct']:.1f}%. Sebaliknya, {low_st['Cluster']} mencatat rata-rata "
        f"underweight {low_st['Underweight_Pct']:.1f}% dan stunting {low_st['Stunting_Interpretasi_Pct']:.1f}%."
    )
    return fig, explain


def _build_model_comparison_bar(clf_res: dict) -> tuple[go.Figure, str]:
    """Membuat Bar Chart perbandingan akurasi, macro-F1, dan F1 per kelas kedua model."""
    dt = clf_res["models"]["Decision Tree"]
    nb = clf_res["models"]["Naive Bayes"]

    metrics_names = ["Akurasi", "Macro-F1"] + [f"F1: {c}" for c in CATEGORY_ORDER]
    dt_vals = [dt["accuracy"] * 100.0, dt["macro_f1"] * 100.0] + dt["per_class"]["F1-Score"].tolist()
    nb_vals = [nb["accuracy"] * 100.0, nb["macro_f1"] * 100.0] + nb["per_class"]["F1-Score"].tolist()

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Decision Tree (max_depth=5)",
            x=metrics_names,
            y=dt_vals,
            marker_color=NEUTRAL_ACCENT,
            text=[f"{v:.1f}%" for v in dt_vals],
            textposition="outside",
            hovertemplate="<b>Decision Tree</b><br>%{x}: %{y:.2f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Naive Bayes (GaussianNB)",
            x=metrics_names,
            y=nb_vals,
            marker_color=NEUTRAL_SECONDARY,
            text=[f"{v:.1f}%" for v in nb_vals],
            textposition="outside",
            hovertemplate="<b>Naive Bayes</b><br>%{x}: %{y:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title="Bar Chart: Perbandingan Performa Decision Tree vs Naive Bayes (Data Uji 2023–2025)",
        xaxis_title="Metrik Evaluasi",
        yaxis_title="Skor (%)",
        barmode="group",
        yaxis=dict(range=[0, 105]),
    )
    apply_clean_layout(fig, height=430, legend_title="Model")

    explain = (
        f"Pada data uji 2023–2025, Decision Tree unggul dengan akurasi {dt['accuracy']*100:.2f}% dan "
        f"macro-F1 {dt['macro_f1']*100:.2f}%, dibandingkan Naive Bayes dengan akurasi {nb['accuracy']*100:.2f}% "
        f"dan macro-F1 {nb['macro_f1']*100:.2f}%. Macro-F1 memastikan performa pada kelas minoritas (Rendah) tetap dinilai seimbang."
    )
    return fig, explain


def _build_confusion_matrix_fig(cm: np.ndarray, model_name: str) -> go.Figure:
    """Membuat Heatmap Confusion Matrix dalam Bahasa Indonesia."""
    row_sums = cm.sum(axis=1, keepdims=True)
    pct = np.where(row_sums > 0, cm / row_sums * 100.0, 0.0)
    text_labels = [
        [f"{cm[i, j]}<br>({pct[i, j]:.1f}%)" for j in range(len(CATEGORY_ORDER))]
        for i in range(len(CATEGORY_ORDER))
    ]
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=CATEGORY_ORDER,
            y=CATEGORY_ORDER,
            colorscale=[[0.0, "#F0FDFA"], [0.5, "#5EEAD4"], [1.0, "#0F766E"]],
            text=text_labels,
            texttemplate="%{text}",
            showscale=False,
            hovertemplate=(
                "Aktual: <b>%{y}</b><br>"
                "Prediksi: <b>%{x}</b><br>"
                "Jumlah: %{z}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title=f"Heatmap Confusion Matrix: {model_name}",
        xaxis_title="Prediksi Model",
        yaxis_title="Kategori Aktual",
        yaxis=dict(autorange="reversed"),
    )
    apply_clean_layout(fig, height=370)
    return fig


def _build_feature_importance_fig(importance_df: pd.DataFrame) -> tuple[go.Figure, str]:
    """Membuat Bar Chart tingkat kepentingan fitur pada Decision Tree."""
    fig = go.Figure(
        go.Bar(
            x=importance_df["Pentingnya (%)"],
            y=importance_df["Fitur"],
            orientation="h",
            marker_color=NEUTRAL_ACCENT,
            text=[f"{v:.1f}%" for v in importance_df["Pentingnya (%)"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Kontribusi Split (Importance): %{x:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title="Bar Chart: Tingkat Kepentingan Fitur (Decision Tree)",
        xaxis_title="Kontribusi Fitur (%)",
        yaxis_title="Fitur Input",
        xaxis=dict(range=[0, max(importance_df["Pentingnya (%)"].max() * 1.18, 10)]),
    )
    apply_clean_layout(fig, height=340)

    top_f = importance_df.iloc[-1]
    second_f = importance_df.iloc[-2]
    explain = (
        f"Fitur paling berpengaruh dalam keputusan Decision Tree adalah {top_f['Fitur']} "
        f"({top_f['Pentingnya (%)']:.1f}%), diikuti oleh {second_f['Fitur']} ({second_f['Pentingnya (%)']:.1f}%). "
        f"Hal ini sejalan dengan korelasi kuat antara underweight dan prevalensi stunting."
    )
    return fig, explain


def _build_decision_tree_diagram(dt_clf, max_depth_show: int = 3) -> tuple[go.Figure, str]:
    """Membuat diagram pohon keputusan Plotly dengan kedalaman visual dibatasi."""
    tree = dt_clf.tree_
    class_names = list(dt_clf.classes_)

    nodes = []
    edges = []

    def traverse(node_id: int, depth: int, x_min: float, x_max: float) -> tuple[float, float]:
        x_pos = (x_min + x_max) / 2.0
        y_pos = -depth
        counts = tree.value[node_id][0]
        total_samples = int(tree.n_node_samples[node_id])
        pred_idx = int(np.argmax(counts))
        pred_class = str(class_names[pred_idx])
        is_leaf = (tree.children_left[node_id] == -1) or (depth >= max_depth_show)

        if not is_leaf and tree.feature[node_id] >= 0:
            feat_name = MODEL_FEATURE_NAMES[tree.feature[node_id]]
            thresh = tree.threshold[node_id]
            label_short = f"{feat_name} ≤ {thresh:.1f}%"
            rule_text = f"Aturan split: {feat_name} ≤ {thresh:.2f}%"
        else:
            label_short = f"{pred_class}"
            rule_text = "Simpul akhir (atau batas kedalaman tampilan)"

        dist_lines = "<br>".join(
            f"  {c}: {int(counts[i] * total_samples) if counts.sum() <= 1.05 else int(counts[i])}"
            for i, c in enumerate(class_names)
        )
        hover = (
            f"<b>Kelas Dominan: {pred_class}</b><br>"
            f"Kedalaman: {depth}<br>"
            f"Jumlah sampel latih: {total_samples:,}<br>"
            f"{rule_text}<br>"
            f"Impurity (Gini): {tree.impurity[node_id]:.3f}<br>"
            f"Distribusi kelas:<br>{dist_lines}"
        )
        nodes.append(
            {
                "id": node_id,
                "x": x_pos,
                "y": y_pos,
                "text": f"{label_short}<br>n={total_samples:,}",
                "color": CATEGORY_COLORS.get(pred_class, NEUTRAL_PRIMARY),
                "hover": hover,
            }
        )

        if not is_leaf:
            mid = (x_min + x_max) / 2.0
            left_id = int(tree.children_left[node_id])
            right_id = int(tree.children_right[node_id])
            lx, ly = traverse(left_id, depth + 1, x_min, mid)
            rx, ry = traverse(right_id, depth + 1, mid, x_max)
            edges.append(((x_pos, y_pos), (lx, ly), "Ya"))
            edges.append(((x_pos, y_pos), (rx, ry), "Tidak"))

        return x_pos, y_pos

    traverse(0, 0, 0.0, 1.0)

    fig = go.Figure()
    for (x0, y0), (x1, y1), branch_lbl in edges:
        fig.add_trace(
            go.Scatter(
                x=[x0, x1],
                y=[y0, y1],
                mode="lines",
                line=dict(color="#94A3B8", width=1.6),
                hoverinfo="none",
                showlegend=False,
            )
        )
        fig.add_annotation(
            x=(x0 + x1) / 2.0,
            y=(y0 + y1) / 2.0,
            text=branch_lbl,
            showarrow=False,
            font=dict(size=10, color="#475569"),
            bgcolor="rgba(255,255,255,0.8)",
        )

    fig.add_trace(
        go.Scatter(
            x=[n["x"] for n in nodes],
            y=[n["y"] for n in nodes],
            mode="markers+text",
            marker=dict(
                size=34,
                color=[n["color"] for n in nodes],
                line=dict(color="#FFFFFF", width=2),
                symbol="square",
            ),
            text=[n["text"] for n in nodes],
            textposition="bottom center",
            textfont=dict(size=10, color="#0F172A"),
            hovertext=[n["hover"] for n in nodes],
            hoverinfo="text",
            showlegend=False,
        )
    )

    fig.update_layout(
        title=f"Diagram Pohon Keputusan Decision Tree (Kedalaman Tampilan Dibatasi: {max_depth_show} dari 5)",
        xaxis=dict(visible=False, range=[-0.05, 1.05]),
        yaxis=dict(visible=False, range=[-max_depth_show - 0.55, 0.45]),
    )
    apply_clean_layout(fig, height=460)

    root_feat = MODEL_FEATURE_NAMES[tree.feature[0]]
    root_thresh = tree.threshold[0]
    explain = (
        f"Akar pohon keputusan dimulai dari pemisahan {root_feat} dengan ambang {root_thresh:.1f}%, "
        f"lalu bercabang bertahap mengikuti kombinasi wasting, severe wasting, dan overweight. "
        f"Kedalaman tampilan dibatasi hingga {max_depth_show} tingkat agar aturan utama tetap mudah dibaca."
    )
    return fig, explain


def render_page_5_ml(df_all: pd.DataFrame) -> None:
    """Halaman 5: Pengelompokan (K-Means) dan Klasifikasi (Decision Tree & Naive Bayes)."""
    clf_res = train_classification_models(df_all)
    km_eval = evaluate_kmeans_range(df_all)

    dt_acc = clf_res["models"]["Decision Tree"]["accuracy"] * 100.0
    dt_f1 = clf_res["models"]["Decision Tree"]["macro_f1"] * 100.0
    nb_acc = clf_res["models"]["Naive Bayes"]["accuracy"] * 100.0
    best_k = km_eval["best_k"]
    best_sil = float(km_eval["metrics_df"].loc[km_eval["metrics_df"]["k"] == best_k, "silhouette"].iloc[0])

    col_h1, col_h2 = st.columns([0.46, 0.54], gap="large")
    with col_h1:
        st.markdown(
            '<div class="subpage-title">Pengelompokan &amp; Klasifikasi</div>'
            '<div class="subpage-caption">Segmentasi K-Means serta perbandingan Decision Tree dan Naive Bayes tanpa kebocoran label</div>',
            unsafe_allow_html=True,
        )
    with col_h2:
        render_insight_banner(
            f"Tanpa memakai kolom stunting sebagai input, Decision Tree mencapai akurasi {dt_acc:.1f}% "
            f"(Macro-F1 {dt_f1:.1f}%), mengungguli Naive Bayes ({nb_acc:.1f}%), sementara K-Means membentuk "
            f"{best_k} cluster optimal (Silhouette {best_sil:.3f})."
        )

    st.warning(
        "**Catatan Anti-Kebocoran Data:** Kolom `stunting` **tidak dipakai** sebagai fitur input model "
        "karena menjadi dasar pembuatan `label_stunting`, untuk mencegah kebocoran data (*data leakage*). "
        "Keempat fitur input model hanyalah `underweight`, `wasting`, `severe_wasting`, dan `overweight`.",
        icon="🛡️",
    )

    tab_km, tab_clf = st.tabs(
        ["Klasterisasi Wilayah (K-Means)", "Klasifikasi Kerawanan (Decision Tree vs Naive Bayes)"]
    )

    with tab_km:
        st.subheader("Evaluasi & Pemilihan Jumlah Cluster (k = 2 hingga 6)")
        fig_es, explain_es = _build_elbow_silhouette_fig(km_eval["metrics_df"], best_k)
        render_chart_with_notes(
            fig_es,
            why_text="Grafik kurva dipakai untuk mengamati titik siku (elbow) pada inertia dan puncak skor silhouette di sepanjang rentang k.",
            explain_text=explain_es,
            key="p5_km_eval",
        )

        selected_k = st.slider(
            "Jumlah Cluster (k) yang Ditampilkan",
            min_value=2,
            max_value=6,
            value=best_k,
            help=f"Nilai bawaan k={best_k} dipilih otomatis berdasarkan Silhouette Score tertinggi.",
            key="p5_k_slider",
        )
        df_clustered, profile_df = build_cluster_profile(df_all, km_eval["labels_by_k"][selected_k])

        c_pca, c_cnt = st.columns([0.6, 0.4])
        with c_pca:
            fig_pca, explain_pca = _build_pca_scatter_fig(
                df_clustered, km_eval["pca_coords"], km_eval["pca_explained_var"]
            )
            render_chart_with_notes(
                fig_pca,
                why_text="Scatter plot PCA 2 dimensi dipakai untuk memproyeksikan 4 fitur input ke bidang datar agar batas dan tumpang-tindih cluster terlihat.",
                explain_text=explain_pca,
                key="p5_km_pca",
            )
        with c_cnt:
            fig_cnt, explain_cnt = _build_cluster_count_bar(profile_df)
            render_chart_with_notes(
                fig_cnt,
                why_text="Bar chart dipakai untuk membandingkan ukuran populasi antar cluster secara langsung.",
                explain_text=explain_cnt,
                key="p5_km_count",
            )

        st.divider()
        st.subheader("Profil Karakteristik Tiap Cluster")
        c_rad, c_prof_tbl = st.columns([0.52, 0.48])
        with c_rad:
            fig_rad, explain_rad = _build_cluster_radar_fig(profile_df)
            render_chart_with_notes(
                fig_rad,
                why_text="Radar chart dipakai untuk membandingkan profil multi-indikator setiap cluster dalam satu bidang radial.",
                explain_text=explain_rad,
                key="p5_km_radar",
            )
        with c_prof_tbl:
            prof_show = profile_df.rename(
                columns={
                    "Jumlah_Data": "Jumlah Data",
                    "Underweight_Pct": "Underweight (%)",
                    "Wasting_Pct": "Wasting (%)",
                    "Severe_Wasting_Pct": "Severe Wasting (%)",
                    "Overweight_Pct": "Overweight (%)",
                    "Stunting_Interpretasi_Pct": "Rata-rata Stunting* (%)",
                }
            )
            for col in [
                "Underweight (%)",
                "Wasting (%)",
                "Severe Wasting (%)",
                "Overweight (%)",
                "Rata-rata Stunting* (%)",
            ]:
                prof_show[col] = prof_show[col].round(2)
            st.dataframe(prof_show, width="stretch", hide_index=True)
            st.caption("*Rata-rata stunting hanya digunakan untuk interpretasi profil cluster, bukan sebagai fitur input K-Means.")

        st.divider()
        st.subheader("Tabel Anggota Cluster")
        f_col1, f_col2 = st.columns([0.4, 0.6])
        with f_col1:
            cl_filter = st.multiselect(
                "Filter Cluster",
                options=sorted(df_clustered["Cluster"].unique()),
                default=sorted(df_clustered["Cluster"].unique()),
                key="p5_cl_filter",
            )
        with f_col2:
            cl_search = st.text_input(
                "Cari Kabupaten/Kota atau Provinsi",
                placeholder="Cari nama wilayah...",
                key="p5_cl_search",
            )
        member_df = df_clustered[df_clustered["Cluster"].isin(cl_filter)] if cl_filter else df_clustered
        if cl_search.strip():
            q = cl_search.strip().lower()
            member_df = member_df[
                member_df["kabupaten_kota"].str.lower().str.contains(q, na=False)
                | member_df["provinsi"].str.lower().str.contains(q, na=False)
            ]
        member_show = member_df[
            [
                "tahun",
                "kabupaten_kota",
                "provinsi",
                "Cluster",
                "underweight_pct",
                "wasting_pct",
                "severe_wasting_pct",
                "overweight_pct",
                "stunting_pct",
                "label_stunting",
            ]
        ].rename(
            columns={
                "tahun": "Tahun",
                "kabupaten_kota": "Kabupaten/Kota",
                "provinsi": "Provinsi",
                "underweight_pct": "Underweight (%)",
                "wasting_pct": "Wasting (%)",
                "severe_wasting_pct": "Severe Wasting (%)",
                "overweight_pct": "Overweight (%)",
                "stunting_pct": "Stunting (%)",
                "label_stunting": "Label WHO",
            }
        )
        for col in [
            "Underweight (%)",
            "Wasting (%)",
            "Severe Wasting (%)",
            "Overweight (%)",
            "Stunting (%)",
        ]:
            member_show[col] = member_show[col].round(2)
        st.dataframe(member_show, width="stretch", hide_index=True)

    with tab_clf:
        st.caption(
            f"Pembagian berbasis waktu (temporal split): **Data Latih {clf_res['train_years'][0]}–{clf_res['train_years'][1]}** "
            f"({clf_res['n_train']:,} baris) | **Data Uji {clf_res['test_years'][0]}–{clf_res['test_years'][1]}** "
            f"({clf_res['n_test']:,} baris). Distribusi kelas tidak seimbang (kelas Rendah sekitar 4%)."
        )

        fig_cmp, explain_cmp = _build_model_comparison_bar(clf_res)
        render_chart_with_notes(
            fig_cmp,
            why_text="Bar chart berkelompok dipakai untuk membandingkan skor akurasi, macro-F1, dan F1 tiap kelas antara dua model secara berdampingan.",
            explain_text=explain_cmp,
            key="p5_clf_cmp",
        )

        st.subheader("Metrik Rinci per Kelas (Presisi, Recall, F1-Score)")
        m_c1, m_c2 = st.columns(2)
        for col_w, model_name in zip([m_c1, m_c2], ["Decision Tree", "Naive Bayes"]):
            m_info = clf_res["models"][model_name]
            with col_w:
                st.markdown(
                    f"**{model_name}** — Akurasi: `{m_info['accuracy']*100:.2f}%` | "
                    f"Macro-F1: `{m_info['macro_f1']*100:.2f}%`"
                )
                df_m = m_info["per_class"].copy()
                for c in ["Presisi", "Recall", "F1-Score"]:
                    df_m[c] = df_m[c].round(2)
                st.dataframe(df_m, width="stretch", hide_index=True)

        st.divider()
        st.subheader("Confusion Matrix (Data Uji 2023–2025)")
        cm_c1, cm_c2 = st.columns(2)
        with cm_c1:
            fig_cm_dt = _build_confusion_matrix_fig(
                clf_res["models"]["Decision Tree"]["confusion_matrix"], "Decision Tree"
            )
            st.plotly_chart(fig_cm_dt, width="stretch", key="p5_cm_dt")
        with cm_c2:
            fig_cm_nb = _build_confusion_matrix_fig(
                clf_res["models"]["Naive Bayes"]["confusion_matrix"], "Naive Bayes"
            )
            st.plotly_chart(fig_cm_nb, width="stretch", key="p5_cm_nb")
        st.caption(
            "**Mengapa grafik ini?** Heatmap confusion matrix memperlihatkan pasangan kelas aktual dan prediksi "
            "sehingga kesalahan antar-kategori yang berdekatan (misal Sedang vs Tinggi) mudah diidentifikasi."
        )

        st.divider()
        st.subheader("Interpretasi Decision Tree")
        fig_fi, explain_fi = _build_feature_importance_fig(clf_res["feature_importance"])
        render_chart_with_notes(
            fig_fi,
            why_text="Bar chart horizontal dipakai untuk mengurutkan besar kontribusi masing-masing fitur input dalam pemisahan kelas.",
            explain_text=explain_fi,
            key="p5_clf_fi",
        )

        depth_vis = st.slider(
            "Kedalaman Maksimum Visualisasi Pohon Keputusan",
            min_value=2,
            max_value=4,
            value=3,
            help="Model dilatih dengan max_depth=5; kedalaman tampilan dibatasi agar cabang pohon terbaca rapi.",
            key="p5_tree_depth",
        )
        fig_tree, explain_tree = _build_decision_tree_diagram(
            clf_res["models"]["Decision Tree"]["estimator"], max_depth_show=depth_vis
        )
        render_chart_with_notes(
            fig_tree,
            why_text="Diagram pohon keputusan dipakai untuk menelusuri aturan logika jika-maka (if-else) yang dipakai model dalam memprediksi kategori kerawanan.",
            explain_text=explain_tree,
            key="p5_clf_tree",
        )
