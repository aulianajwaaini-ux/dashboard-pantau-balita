"""Halaman 6: Tentang dan Batasan Data PantauBalita."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from charts import apply_clean_layout, render_chart_with_notes, render_insight_banner
from data_loader import (
    CATEGORY_COLORS,
    CATEGORY_ORDER,
    INDICATOR_DEFINITIONS,
    INDICATOR_LABELS,
    compute_data_audit,
)


def _build_who_distribution_bar(audit: dict) -> tuple[go.Figure, str]:
    """Membuat Bar Chart distribusi kelas label_stunting untuk menyoroti ketimpangan kelas."""
    counts = [audit["label_counts"].get(c, 0) for c in CATEGORY_ORDER]
    total = sum(counts)
    pcts = [cnt / total * 100.0 if total > 0 else 0.0 for cnt in counts]

    fig = go.Figure(
        go.Bar(
            x=CATEGORY_ORDER,
            y=counts,
            marker_color=[CATEGORY_COLORS[c] for c in CATEGORY_ORDER],
            text=[f"{c:,} ({p:.1f}%)" for c, p in zip(counts, pcts)],
            textposition="outside",
            hovertemplate="<b>Kategori %{x}</b><br>Jumlah baris: %{y:,}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Bar Chart: Distribusi Jumlah Baris per Kategori Kerawanan WHO (2013–2025)",
        xaxis_title="Kategori Kerawanan Stunting (Acuan WHO)",
        yaxis_title="Jumlah Baris Data",
        yaxis=dict(range=[0, max(counts) * 1.18]),
    )
    apply_clean_layout(fig, height=380)

    rendah_cnt = audit["label_counts"].get("Rendah", 0)
    tinggi_cnt = audit["label_counts"].get("Tinggi", 0)
    explain = (
        f"Dari {total:,} total baris data, kelas Tinggi mendominasi dengan {tinggi_cnt:,} baris "
        f"({tinggi_cnt/total*100:.1f}%), sedangkan kelas Rendah hanya mencakup {rendah_cnt:,} baris "
        f"({rendah_cnt/total*100:.1f}%). Ketimpangan kelas inilah yang mendasari penggunaan metrik Macro-F1 selain akurasi."
    )
    return fig, explain


def render_page_6_tentang(df_all: pd.DataFrame) -> None:
    """Halaman 6: Tentang dan Batasan Data."""
    audit = compute_data_audit(df_all)
    rendah_pct = audit["label_counts"].get("Rendah", 0) / audit["n_rows"] * 100.0

    col_h1, col_h2 = st.columns([0.46, 0.54], gap="large")
    with col_h1:
        st.markdown(
            '<div class="subpage-title">Tentang &amp; Batasan Data</div>'
            '<div class="subpage-caption">Cakupan dataset, keterbatasan historis, definisi indikator, dan aturan metodologi</div>',
            unsafe_allow_html=True,
        )
    with col_h2:
        render_insight_banner(
            f"Dataset mencakup {audit['n_rows']:,} observasi dari {audit['n_kabkota']} kabupaten/kota di "
            f"{audit['n_provinsi']} provinsi ({audit['tahun_min']}–{audit['tahun_max']}), dengan kelas "
            f"Rendah hanya {rendah_pct:.1f}% serta absennya 2 provinsi dan adanya nilai identik antar tahun."
        )

    st.subheader("Cakupan Dataset")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Baris Data", f"{audit['n_rows']:,}")
    c2.metric("Kabupaten/Kota", f"{audit['n_kabkota']}")
    c3.metric("Provinsi Tercakup", f"{audit['n_provinsi']} dari 34")
    c4.metric("Rentang Tahun", f"{audit['tahun_min']}–{audit['tahun_max']} (13 th)")

    st.divider()

    col_lim, col_who = st.columns([0.52, 0.48])
    with col_lim:
        st.subheader("Batasan Penting Data (Wajib Diperhatikan)")
        st.markdown(
            f"""
1. **Cakupan Provinsi Tidak Lengkap:** Data provinsi **Nusa Tenggara Timur (NTT)** dan **Kalimantan Barat** tidak tersedia dalam file sumber (`data_stunting_final.xlsx`). Angka agregat nasional pada dashboard mencerminkan 32 provinsi yang tersedia saja, tanpa imputasi atau penambahan data buatan.
2. **Banyak Nilai Identik Antar Tahun:** Terdapat **{audit['identical_all5']:,}** transisi tahunan (dari {audit['total_transitions']:,} pasang tahun berurutan) di mana kelima indikator bernilai persis sama dengan tahun sebelumnya, dan **{audit['identical_stunting']:,}** transisi di mana nilai `stunting` tidak berubah. Oleh karena itu, interpretasi tren antar tahun harus dibaca dengan hati-hati.
3. **Ambang Kategori Kerawanan (Acuan WHO):** Kolom `label_stunting` dikelompokkan berdasarkan prevalensi stunting balita:
   - **Rendah** (hijau): `< 10%`
   - **Sedang** (kuning): `10% – < 20%`
   - **Tinggi** (oranye): `20% – < 30%`
   - **Sangat Tinggi** (merah): `≥ 30%`
4. **Anomali `severe_wasting > wasting`:** Pada **{audit['severe_gt_wasting']} baris**, tercatat nilai `severe_wasting` lebih besar daripada `wasting`. Sesuai prinsip integritas data, nilai asli dipertahankan apa adanya tanpa pengubahan file Excel.
            """
        )

    with col_who:
        st.subheader("Distribusi Kategori Target WHO")
        fig_who, explain_who = _build_who_distribution_bar(audit)
        render_chart_with_notes(
            fig_who,
            why_text="Bar chart dipakai untuk membandingkan frekuensi absolut dan persentase tiap kategori target guna menunjukkan ketidakseimbangan kelas.",
            explain_text=explain_who,
            key="p6_who_dist",
        )

    st.divider()

    st.subheader("Definisi Lima Indikator Gizi Balita")
    def_rows = [
        {"Indikator": INDICATOR_LABELS[k], "Penjelasan Singkat": INDICATOR_DEFINITIONS[k]}
        for k in ["stunting", "underweight", "wasting", "severe_wasting", "overweight"]
    ]
    st.dataframe(pd.DataFrame(def_rows), width="stretch", hide_index=True)

    st.divider()

    st.subheader("Ringkasan Pemilihan Grafik & Metodologi Pemodelan")
    st.markdown(
        """
- **Pemilihan Visualisasi:** Setiap grafik dipilih sesuai tugas analisisnya—*Bar chart* untuk perbandingan peringkat dan metrik, *Pie/Donut chart* untuk komposisi bagian-dari-keseluruhan, *Histogram + Kurva KDE* untuk distribusi kontinu, *Box plot* untuk sebaran kuartil dan pencilan antarwilayah, *Grafik garis* untuk deret waktu dan evaluasi kurva K-Means, *Heatmap* untuk pola matriks dua dimensi dan korelasi, serta *Scatter plot* untuk relasi dua variabel dan proyeksi PCA.
- **Aturan Anti-Kebocoran Data:** Kolom `stunting`, `tahun`, `id_wilayah`, `kabupaten_kota`, dan `provinsi` dikeluarkan dari fitur model. Hanya `underweight`, `wasting`, `severe_wasting`, dan `overweight` yang dipakai untuk melatih K-Means, Decision Tree (`max_depth=5`), dan Naive Bayes (`GaussianNB`) dengan pembagian data latih 2013–2022 dan data uji 2023–2025.
        """
    )
