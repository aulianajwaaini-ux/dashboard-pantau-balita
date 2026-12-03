"""Halaman 1 sampai 4: Eksplorasi dan Visualisasi Data PantauBalita."""

import pandas as pd
import streamlit as st

from charts import (
    build_category_pie_chart,
    build_compact_stunting_trend_chart,
    build_correlation_heatmap,
    build_extreme_regions_bar,
    build_indicator_scatter,
    build_optional_choropleth,
    build_province_boxplot,
    build_province_ranking_bar,
    build_province_year_heatmap,
    build_stunting_histogram_kde,
    build_top_bottom_10_chart,
    build_trend_line_chart,
    render_chart_with_notes,
    render_insight_banner,
)
from data_loader import (
    GEOJSON_PATH,
    INDICATOR_COLS,
    INDICATOR_LABELS,
    INDICATOR_SHORT,
)


KPI_STYLES = {
    "stunting": {
        "title": "Rata-rata Stunting",
        "accent": "#2563EB",
        "icon_bg": "#EFF6FF",
        "svg": (
            '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#2563EB" '
            'stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">'
            '<path d="M21.3 15.3a2.4 2.4 0 0 1 0 3.4l-2.6 2.6a2.4 2.4 0 0 1-3.4 0L2.7 8.7a2.41 2.41 0 0 1 0-3.4l2.6-2.6a2.41 2.41 0 0 1 3.4 0Z"/>'
            '<path d="m14.5 12.5 2-2"/><path d="m11.5 9.5 2-2"/><path d="m8.5 6.5 2-2"/><path d="m17.5 15.5 2-2"/>'
            '</svg>'
        ),
    },
    "underweight": {
        "title": "Rata-rata Underweight",
        "accent": "#16A34A",
        "icon_bg": "#F0FDF4",
        "svg": (
            '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#16A34A" '
            'stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">'
            '<path d="m16 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z"/>'
            '<path d="m2 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z"/>'
            '<path d="M7 21h10"/><path d="M12 3v18"/><path d="M3 7h2c2 0 5-1 7-2 2 1 5 2 7 2h2"/>'
            '</svg>'
        ),
    },
    "wasting": {
        "title": "Rata-rata Wasting",
        "accent": "#F59E0B",
        "icon_bg": "#FFFBEB",
        "svg": (
            '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#F59E0B" '
            'stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">'
            '<path d="M22 12h-2.48a2 2 0 0 0-1.93 1.46l-2.35 8.36a.25.25 0 0 1-.48 0L9.24 2.18a.25.25 0 0 0-.48 0l-2.35 8.36A2 2 0 0 1 4.49 12H2"/>'
            '</svg>'
        ),
    },
    "overweight": {
        "title": "Rata-rata Overweight",
        "accent": "#7C3AED",
        "icon_bg": "#F5F3FF",
        "svg": (
            '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#7C3AED" '
            'stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">'
            '<circle cx="12" cy="8" r="5"/><path d="M20 21a8 8 0 0 0-16 0"/>'
            '</svg>'
        ),
    },
}


def _render_kpi_card(ind: str, val: float, diff: float | None, prev_year: int) -> None:
    """Merender kartu KPI berlatar putih dengan garis atas berwarna, ikon kanan, dan lencana perubahan."""
    cfg = KPI_STYLES[ind]
    if diff is None:
        badge_cls = "kpi-delta-neutral"
        badge_txt = "Tidak ada tahun pembanding"
    elif diff < 0:
        badge_cls = "kpi-delta-good"
        badge_txt = f"▼ {diff:+.2f} poin % vs {prev_year}"
    elif diff > 0:
        badge_cls = "kpi-delta-warn"
        badge_txt = f"▲ {diff:+.2f} poin % vs {prev_year}"
    else:
        badge_cls = "kpi-delta-neutral"
        badge_txt = f"● 0.00 poin % vs {prev_year}"

    st.markdown(
        f"""
        <div class="kpi-card" style="border-top: 4px solid {cfg['accent']};">
            <div class="kpi-top">
                <div class="kpi-title">{cfg['title']}</div>
                <div class="kpi-icon-box" style="background-color: {cfg['icon_bg']};">
                    {cfg['svg']}
                </div>
            </div>
            <div class="kpi-value">{val:.2f}%</div>
            <span class="kpi-delta-badge {badge_cls}">{badge_txt}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_province_rank_card(df_year: pd.DataFrame, focus_year: int) -> None:
    """Merender kartu putih Perbandingan Rata-rata Stunting per Provinsi (Tertinggi vs Terendah)."""
    prov_agg = (
        df_year.groupby("provinsi", as_index=False)["stunting_pct"]
        .mean()
        .sort_values("stunting_pct", ascending=False)
    )
    n_show = min(6, len(prov_agg))
    highest = prov_agg.head(n_show)
    lowest = prov_agg.tail(n_show).sort_values("stunting_pct", ascending=True)

    high_items = "".join(
        f'<div class="rank-item">'
        f'  <div class="rank-left"><span class="rank-badge-high">{idx + 1}</span>'
        f'  <span class="rank-prov" title="{r["provinsi"]}">{r["provinsi"]}</span></div>'
        f'  <span class="rank-val-high">{r["stunting_pct"]:.1f}%</span>'
        f"</div>"
        for idx, (_, r) in enumerate(highest.iterrows())
    )
    low_items = "".join(
        f'<div class="rank-item">'
        f'  <div class="rank-left"><span class="rank-badge-low">{idx + 1}</span>'
        f'  <span class="rank-prov" title="{r["provinsi"]}">{r["provinsi"]}</span></div>'
        f'  <span class="rank-val-low">{r["stunting_pct"]:.1f}%</span>'
        f"</div>"
        for idx, (_, r) in enumerate(lowest.iterrows())
    )

    st.markdown(
        f"""
        <div class="rank-card">
            <div class="rank-card-title">Perbandingan Rata-rata Stunting per Provinsi ({focus_year})</div>
            <div class="rank-grid">
                <div>
                    <div class="rank-col-header-high">Tertinggi</div>
                    {high_items}
                </div>
                <div>
                    <div class="rank-col-header-low">Terendah</div>
                    {low_items}
                </div>
            </div>
            <div class="rank-footer">
                Sumber: <code>data_stunting_final.xlsx</code> (sheet <code>data</code>) • Rata-rata kabupaten/kota per provinsi pada tahun {focus_year}. NTT &amp; Kalimantan Barat tidak tersedia.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_1_ringkasan(df_all: pd.DataFrame, df_filtered: pd.DataFrame) -> None:
    """Halaman 1: Ringkasan Nasional."""
    available_years = sorted(df_filtered["tahun"].unique())
    if not available_years:
        st.warning("Tidak ada data pada kombinasi filter yang dipilih.")
        return

    # 3. Header Sub-Halaman & Kotak Insight (2 Kolom)
    col_hdr_left, col_hdr_right = st.columns([0.46, 0.54], gap="large")
    with col_hdr_left:
        st.markdown(
            '<div class="subpage-title">Ringkasan Nasional Status Gizi Balita</div>'
            '<div class="subpage-caption">Pantauan indikator gizi utama, komposisi kerawanan, dan ketimpangan wilayah</div>',
            unsafe_allow_html=True,
        )
        focus_year = available_years[-1]
        if len(available_years) > 1:
            focus_year = st.selectbox(
                "Tahun Fokus Ringkasan",
                options=available_years,
                index=len(available_years) - 1,
                help="Menampilkan ringkasan KPI, selisih terhadap tahun sebelumnya, komposisi kategori, dan peringkat provinsi pada tahun terpilih.",
            )
        else:
            st.caption(f"Tahun Fokus Ringkasan: **{focus_year}**")

    df_year = df_filtered[df_filtered["tahun"] == focus_year]
    prev_year = focus_year - 1
    provs_active = df_filtered["provinsi"].unique().tolist()
    df_prev = df_all[(df_all["tahun"] == prev_year) & (df_all["provinsi"].isin(provs_active))]

    prov_means = df_year.groupby("provinsi")["stunting_pct"].mean().sort_values(ascending=False)
    top_prov = prov_means.index[0]
    top_prov_val = prov_means.iloc[0]
    nat_mean = df_year["stunting_pct"].mean()

    with col_hdr_right:
        render_insight_banner(
            f"Pada {focus_year}, rata-rata stunting pada wilayah terpilih adalah {nat_mean:.1f}%, "
            f"dengan nilai tertinggi di provinsi {top_prov} (rata-rata {top_prov_val:.1f}%)."
        )

    # 4. 4 Kartu KPI dengan Garis Atas Berwarna & Ikon Kanan
    kpi_cols = st.columns(4, gap="medium")
    for col_widget, ind in zip(kpi_cols, ["stunting", "underweight", "wasting", "overweight"]):
        val = float(df_year[f"{ind}_pct"].mean())
        diff = float(val - df_prev[f"{ind}_pct"].mean()) if not df_prev.empty else None
        with col_widget:
            _render_kpi_card(ind, val, diff, prev_year)

    st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)

    # 5. Bagian Bawah 2 Kolom (Grafik Tren & Peringkat Provinsi)
    col_bot_left, col_bot_right = st.columns([0.52, 0.48], gap="large")
    with col_bot_left:
        if df_filtered["tahun"].nunique() >= 2:
            fig_trend, explain_trend = build_compact_stunting_trend_chart(df_filtered)
            render_chart_with_notes(
                fig_trend,
                why_text="Grafik garis dipakai karena data berurutan menurut waktu sehingga arah penurunan atau kenaikan stunting terbaca jelas.",
                explain_text=explain_trend,
                key="p1_compact_trend",
            )
        else:
            st.info("Pilih minimal 2 tahun pada filter global untuk menampilkan grafik garis tren 2013–2025.")

    with col_bot_right:
        _render_province_rank_card(df_year, focus_year)

    st.divider()

    # Komposisi Kerawanan (Pie/Donut) & Kabupaten/Kota Tertinggi-Terendah
    col_left, col_right = st.columns([0.46, 0.54], gap="large")

    with col_left:
        if "p1_is_donut" not in st.session_state:
            st.session_state["p1_is_donut"] = False
        btn_label = (
            "Beralih ke Pie Chart Biasa"
            if st.session_state["p1_is_donut"]
            else "Beralih ke Donut Chart"
        )
        if st.button(btn_label, key="toggle_pie_donut"):
            st.session_state["p1_is_donut"] = not st.session_state["p1_is_donut"]
            st.rerun()

        fig_pie, explain_pie = build_category_pie_chart(
            df_year,
            is_donut=st.session_state["p1_is_donut"],
            title_suffix=f" ({focus_year})",
        )
        render_chart_with_notes(
            fig_pie,
            why_text="Pie/Donut chart dipakai untuk memperlihatkan proporsi bagian terhadap keseluruhan kategori kerawanan wilayah.",
            explain_text=explain_pie,
            key="p1_pie",
        )

    with col_right:
        highest_row = df_year.sort_values("stunting_pct", ascending=False).iloc[0]
        lowest_row = df_year.sort_values("stunting_pct", ascending=True).iloc[0]
        c_hi, c_lo = st.columns(2)
        c_hi.metric(
            f"🔺 Kab/Kota Tertinggi ({focus_year})",
            f"{highest_row['kabupaten_kota']}",
            f"{highest_row['stunting_pct']:.1f}% • {highest_row['provinsi']}",
            delta_color="off",
        )
        c_lo.metric(
            f"🟢 Kab/Kota Terendah ({focus_year})",
            f"{lowest_row['kabupaten_kota']}",
            f"{lowest_row['stunting_pct']:.1f}% • {lowest_row['provinsi']}",
            delta_color="off",
        )

        fig_ext, explain_ext = build_extreme_regions_bar(df_year, focus_year, top_n=5)
        render_chart_with_notes(
            fig_ext,
            why_text="Bar chart horizontal dipakai agar perbedaan nilai dan nama kabupaten/kota yang panjang mudah dibandingkan secara langsung.",
            explain_text=explain_ext,
            key="p1_extremes",
        )


def render_page_2_tren(df_filtered: pd.DataFrame) -> None:
    """Halaman 2: Tren Antar Tahun."""
    if df_filtered["tahun"].nunique() < 2:
        st.markdown('<div class="subpage-title">Tren Antar Tahun (2013–2025)</div>', unsafe_allow_html=True)
        st.warning("Pilih minimal 2 tahun pada filter sidebar untuk melihat grafik tren antar tahun.")
        return

    col_h1, col_h2 = st.columns([0.46, 0.54], gap="large")
    with col_h1:
        st.markdown(
            '<div class="subpage-title">Tren Antar Tahun (2013–2025)</div>'
            '<div class="subpage-caption">Perkembangan indikator gizi balita secara nasional maupun lintas provinsi</div>',
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns([0.58, 0.42])
        with c1:
            indicator = st.selectbox(
                "Pilih Indikator Gizi",
                options=INDICATOR_COLS,
                format_func=lambda x: INDICATOR_LABELS[x],
                key="p2_indicator",
            )
        with c2:
            mode = st.radio(
                "Cakupan Garis Tren",
                options=["Nasional", "Per Provinsi"],
                horizontal=True,
                key="p2_mode",
            )

    col_pct = f"{indicator}_pct"
    yearly_mean = df_filtered.groupby("tahun")[col_pct].mean().sort_index()
    first_yr, last_yr = int(yearly_mean.index[0]), int(yearly_mean.index[-1])
    diff_yr = yearly_mean.iloc[-1] - yearly_mean.iloc[0]
    arah = "turun" if diff_yr < 0 else ("naik" if diff_yr > 0 else "tidak berubah")

    with col_h2:
        render_insight_banner(
            f"Sepanjang {first_yr}–{last_yr}, rata-rata {INDICATOR_SHORT[indicator]} pada wilayah terfilter "
            f"{arah} {abs(diff_yr):.1f} poin persen (dari {yearly_mean.iloc[0]:.1f}% menjadi {yearly_mean.iloc[-1]:.1f}%)."
        )

    fig_line, explain_line = build_trend_line_chart(
        df_filtered,
        indicator=indicator,
        mode=mode,
        selected_provinces=sorted(df_filtered["provinsi"].unique()),
    )
    render_chart_with_notes(
        fig_line,
        why_text="Grafik garis/kurva dipakai karena data berurutan menurut waktu (deret waktu 2013–2025) sehingga arah dan laju perubahan terlihat jelas.",
        explain_text=explain_line,
        key="p2_line",
    )

    st.divider()

    fig_hm, explain_hm = build_province_year_heatmap(df_filtered, indicator=indicator)
    render_chart_with_notes(
        fig_hm,
        why_text="Heatmap dipakai untuk memadatkan perbandingan banyak provinsi sekaligus lintas tahun menggunakan gradasi warna.",
        explain_text=explain_hm,
        key="p2_heatmap",
    )


def render_page_3_wilayah(df_filtered: pd.DataFrame) -> None:
    """Halaman 3: Perbandingan Wilayah."""
    if df_filtered.empty:
        st.markdown('<div class="subpage-title">Perbandingan Wilayah</div>', unsafe_allow_html=True)
        st.warning("Tidak ada data untuk filter yang dipilih.")
        return

    prov_stats = (
        df_filtered.groupby("provinsi")["stunting_pct"]
        .agg(["mean", "median"])
        .sort_values("mean", ascending=False)
    )
    top_prov = prov_stats.index[0]
    low_prov = prov_stats.index[-1]

    col_h1, col_h2 = st.columns([0.46, 0.54], gap="large")
    with col_h1:
        st.markdown(
            '<div class="subpage-title">Perbandingan Wilayah</div>'
            '<div class="subpage-caption">Peringkat provinsi, sebaran antarkabupaten/kota, dan tabel data lengkap</div>',
            unsafe_allow_html=True,
        )
        indicator_rank = st.selectbox(
            "Indikator untuk Peringkat Provinsi",
            options=INDICATOR_COLS,
            format_func=lambda x: INDICATOR_LABELS[x],
            key="p3_indicator",
        )
    with col_h2:
        render_insight_banner(
            f"Pada periode terfilter, provinsi dengan rata-rata stunting tertinggi adalah {top_prov} "
            f"({prov_stats.loc[top_prov, 'mean']:.1f}%), sedangkan terendah adalah {low_prov} "
            f"({prov_stats.loc[low_prov, 'mean']:.1f}%)."
        )

    fig_prov_bar, explain_prov_bar = build_province_ranking_bar(df_filtered, indicator=indicator_rank)
    render_chart_with_notes(
        fig_prov_bar,
        why_text="Bar chart horizontal dipakai untuk membandingkan besaran rata-rata antarprovinsi secara terurut dari tertinggi ke terendah.",
        explain_text=explain_prov_bar,
        key="p3_prov_bar",
    )

    st.divider()

    fig_box, explain_box = build_province_boxplot(df_filtered)
    render_chart_with_notes(
        fig_box,
        why_text="Box plot dipakai untuk memperlihatkan sebaran, median, rentang antarkuartil (IQR), serta pencilan kabupaten/kota di tiap provinsi.",
        explain_text=explain_box,
        key="p3_boxplot",
    )

    st.divider()

    col_top, col_bot = st.columns(2)
    with col_top:
        fig_top10, explain_top10 = build_top_bottom_10_chart(df_filtered, mode="Tertinggi")
        render_chart_with_notes(
            fig_top10,
            why_text="Bar chart dipakai untuk memeringkat 10 kabupaten/kota dengan beban stunting rata-rata tertinggi secara presisi.",
            explain_text=explain_top10,
            key="p3_top10",
        )
    with col_bot:
        fig_bot10, explain_bot10 = build_top_bottom_10_chart(df_filtered, mode="Terendah")
        render_chart_with_notes(
            fig_bot10,
            why_text="Bar chart dipakai untuk membandingkan 10 kabupaten/kota dengan prevalensi stunting rata-rata terendah.",
            explain_text=explain_bot10,
            key="p3_bot10",
        )

    # Peta choropleth opsional hanya jika file data/provinsi.geojson tersedia
    choropleth_res = build_optional_choropleth(df_filtered, GEOJSON_PATH)
    if choropleth_res is not None:
        st.divider()
        fig_map, explain_map = choropleth_res
        render_chart_with_notes(
            fig_map,
            why_text="Peta choropleth dipakai untuk memvisualisasikan pola spasial prevalensi stunting antarprovinsi.",
            explain_text=explain_map,
            key="p3_map",
        )

    st.divider()
    st.subheader("Tabel Data Wilayah (Dapat Dicari & Diurutkan)")
    c_search, c_sort, c_order = st.columns([0.5, 0.3, 0.2])
    with c_search:
        query = st.text_input(
            "Cari Kabupaten/Kota atau Provinsi",
            placeholder="Ketik nama kabupaten/kota atau provinsi...",
            key="p3_search",
        )
    with c_sort:
        sort_col = st.selectbox(
            "Urutkan berdasarkan",
            options=["stunting_pct", "underweight_pct", "wasting_pct", "severe_wasting_pct", "overweight_pct", "tahun"],
            format_func=lambda c: "Tahun" if c == "tahun" else INDICATOR_SHORT[c.replace("_pct", "")],
            key="p3_sort_col",
        )
    with c_order:
        ascending = st.radio("Arah", options=["Menurun", "Menaik"], horizontal=True, key="p3_sort_dir") == "Menaik"

    table_df = df_filtered.copy()
    if query.strip():
        q = query.strip().lower()
        table_df = table_df[
            table_df["kabupaten_kota"].str.lower().str.contains(q, na=False)
            | table_df["provinsi"].str.lower().str.contains(q, na=False)
        ]

    table_df = table_df.sort_values(sort_col, ascending=ascending)
    display_cols = [
        "tahun",
        "kabupaten_kota",
        "provinsi",
        "stunting_pct",
        "underweight_pct",
        "wasting_pct",
        "severe_wasting_pct",
        "overweight_pct",
        "label_stunting",
    ]
    rename_map = {
        "tahun": "Tahun",
        "kabupaten_kota": "Kabupaten/Kota",
        "provinsi": "Provinsi",
        "stunting_pct": "Stunting (%)",
        "underweight_pct": "Underweight (%)",
        "wasting_pct": "Wasting (%)",
        "severe_wasting_pct": "Severe Wasting (%)",
        "overweight_pct": "Overweight (%)",
        "label_stunting": "Kategori Stunting",
    }
    show_df = table_df[display_cols].rename(columns=rename_map)
    for col in [
        "Stunting (%)",
        "Underweight (%)",
        "Wasting (%)",
        "Severe Wasting (%)",
        "Overweight (%)",
    ]:
        show_df[col] = show_df[col].round(2)

    st.caption(f"Menampilkan {len(show_df):,} baris data sesuai pencarian dan filter.")
    st.dataframe(show_df, width="stretch", hide_index=True)


def render_page_4_hubungan(df_filtered: pd.DataFrame) -> None:
    """Halaman 4: Hubungan Antar Indikator."""
    if df_filtered.empty:
        st.markdown('<div class="subpage-title">Hubungan Antar Indikator</div>', unsafe_allow_html=True)
        st.warning("Tidak ada data untuk filter yang dipilih.")
        return

    other_cols = ["underweight", "wasting", "severe_wasting", "overweight"]
    corrs = {c: df_filtered["stunting_pct"].corr(df_filtered[f"{c}_pct"]) for c in other_cols}
    best_ind = max(corrs, key=lambda k: abs(corrs[k]))

    col_h1, col_h2 = st.columns([0.46, 0.54], gap="large")
    with col_h1:
        st.markdown(
            '<div class="subpage-title">Hubungan Antar Indikator</div>'
            '<div class="subpage-caption">Distribusi prevalensi stunting, pola sebar antarindikator, dan korelasi</div>',
            unsafe_allow_html=True,
        )
    with col_h2:
        render_insight_banner(
            f"Pada data terfilter, indikator yang paling berkorelasi dengan stunting adalah "
            f"{INDICATOR_SHORT[best_ind]} (r = {corrs[best_ind]:.2f}), sedangkan rata-rata stunting keseluruhan "
            f"berada di angka {df_filtered['stunting_pct'].mean():.1f}%."
        )

    fig_hist, explain_hist = build_stunting_histogram_kde(df_filtered)
    render_chart_with_notes(
        fig_hist,
        why_text="Histogram dengan kurva density (KDE) dipakai untuk melihat bentuk sebaran frekuensi nilai stunting kontinu beserta konsentrasi nilainya.",
        explain_text=explain_hist,
        key="p4_hist",
    )

    st.divider()

    col_scatter_ctrl1, col_scatter_ctrl2 = st.columns(2)
    with col_scatter_ctrl1:
        x_ind = st.selectbox(
            "Pilih Indikator Sumbu X",
            options=INDICATOR_COLS,
            index=1,  # default underweight
            format_func=lambda x: INDICATOR_LABELS[x],
            key="p4_scatter_x",
        )
    with col_scatter_ctrl2:
        y_ind = st.selectbox(
            "Pilih Indikator Sumbu Y",
            options=INDICATOR_COLS,
            index=0,  # default stunting
            format_func=lambda x: INDICATOR_LABELS[x],
            key="p4_scatter_y",
        )

    fig_scatter, explain_scatter = build_indicator_scatter(df_filtered, x_col=x_ind, y_col=y_ind)
    render_chart_with_notes(
        fig_scatter,
        why_text="Scatter plot dipakai untuk mengamati pola hubungan antara dua indikator numerik sekaligus membedakan kelompok kategori lewat warna.",
        explain_text=explain_scatter,
        key="p4_scatter",
    )

    st.divider()

    fig_corr, explain_corr = build_correlation_heatmap(df_filtered)
    render_chart_with_notes(
        fig_corr,
        why_text="Heatmap korelasi dipakai untuk merangkum kekuatan dan arah hubungan berpasangan antar lima indikator dalam satu matriks.",
        explain_text=explain_corr,
        key="p4_corr",
    )
