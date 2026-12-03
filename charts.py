"""Komponen grafik Plotly dan pembantu tampilan visual untuk PantauBalita."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy.stats import gaussian_kde
import streamlit as st

from data_loader import (
    CATEGORY_COLORS,
    CATEGORY_ORDER,
    INDICATOR_LABELS,
    INDICATOR_SHORT,
    NEUTRAL_ACCENT,
    NEUTRAL_MUTED,
    NEUTRAL_PRIMARY,
    NEUTRAL_SECONDARY,
    classify_who_stunting,
)


def apply_clean_layout(fig: go.Figure, height: int = 430, legend_title: str = "") -> go.Figure:
    """Menerapkan tata letak Plotly yang bersih, konsisten, dan selaras dengan tema kesehatan."""
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=height,
        margin=dict(l=40, r=25, t=58, b=45),
        font=dict(family="Inter, Segoe UI, sans-serif", size=12, color="#1E293B"),
        title=dict(font=dict(size=15, color="#0F172A"), x=0.0, xanchor="left"),
        legend=dict(
            title_text=legend_title,
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
        ),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#0D9488", font_size=12, font_color="#0F172A"),
    )
    fig.update_xaxes(gridcolor="#F1F5F9", zerolinecolor="#E2E8F0")
    fig.update_yaxes(gridcolor="#F1F5F9", zerolinecolor="#E2E8F0")
    return fig


def render_insight_banner(text: str) -> None:
    """Menampilkan kotak kartu putih berbingkai halus dengan ikon pin biru bulat untuk Insight Utama."""
    pin_svg = (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" '
        'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 17v5"/><path d="M9 10.76a2 2 0 0 1-1.11 1.79l-1.78.9A2 2 0 0 0 5 15.24V16a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1v-.76a2 2 0 0 0-1.11-1.79l-1.78-.9A2 2 0 0 1 15 10.76V7a1 1 0 0 1 1-1 2 2 0 0 0 0-4H8a2 2 0 0 0 0 4 1 1 0 0 1 1 1z"/>'
        '</svg>'
    )
    st.markdown(
        f"""
        <div class="insight-card">
            <div class="insight-pin-circle">{pin_svg}</div>
            <div class="insight-content">
                <div class="insight-label">Insight Utama</div>
                <div class="insight-text">{text}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_chart_with_notes(
    fig: go.Figure,
    why_text: str,
    explain_text: str,
    key: str,
    use_container_width: bool = True,
) -> None:
    """Merender grafik Plotly beserta keterangan 'Mengapa grafik ini?' dan tombol 'Jelaskan grafik ini'."""
    st.plotly_chart(fig, width="stretch" if use_container_width else "content", key=f"chart_{key}")
    col_why, col_btn = st.columns([0.78, 0.22])
    with col_why:
        st.caption(f"**Mengapa grafik ini?** {why_text}")
    with col_btn:
        clicked = st.button("Jelaskan grafik ini", key=f"btn_{key}", width="stretch")
    if clicked:
        st.session_state[f"explain_open_{key}"] = not st.session_state.get(
            f"explain_open_{key}", False
        )
    if st.session_state.get(f"explain_open_{key}", False):
        st.success(f"**Ringkasan Grafik:** {explain_text}")


def build_category_pie_chart(
    df: pd.DataFrame, is_donut: bool = False, title_suffix: str = ""
) -> tuple[go.Figure, str]:
    """Membuat Pie Chart (atau Donut Chart) komposisi jumlah wilayah per kategori kerawanan."""
    counts = (
        df["label_stunting"]
        .value_counts()
        .reindex(CATEGORY_ORDER, fill_value=0)
        .reset_index()
    )
    counts.columns = ["Kategori", "Jumlah"]
    total = int(counts["Jumlah"].sum())
    counts["Persen"] = np.where(total > 0, counts["Jumlah"] / total * 100.0, 0.0)

    chart_type_name = "Donut Chart" if is_donut else "Pie Chart"
    fig = go.Figure(
        data=[
            go.Pie(
                labels=counts["Kategori"],
                values=counts["Jumlah"],
                hole=0.48 if is_donut else 0.0,
                sort=False,
                direction="clockwise",
                marker=dict(
                    colors=[CATEGORY_COLORS[c] for c in counts["Kategori"]],
                    line=dict(color="#FFFFFF", width=1.5),
                ),
                textinfo="label+percent",
                hovertemplate=(
                    "<b>Kategori %{label}</b><br>"
                    "Jumlah data wilayah: %{value:,}<br>"
                    "Proporsi: %{percent}<extra></extra>"
                ),
            )
        ]
    )
    title = f"{chart_type_name}: Komposisi Wilayah per Kategori Kerawanan Stunting{title_suffix}"
    fig.update_layout(title=title)
    apply_clean_layout(fig, height=400, legend_title="Kategori WHO")

    top_row = counts.sort_values("Jumlah", ascending=False).iloc[0]
    low_row = counts.sort_values("Jumlah", ascending=True).iloc[0]
    explain = (
        f"Dari total {total:,} catatan wilayah yang tampil, kategori terbanyak adalah "
        f"{top_row['Kategori']} sebanyak {int(top_row['Jumlah']):,} ({top_row['Persen']:.1f}%). "
        f"Sebaliknya, kategori paling sedikit adalah {low_row['Kategori']} sebanyak "
        f"{int(low_row['Jumlah']):,} ({low_row['Persen']:.1f}%), menegaskan ketimpangan beban kerawanan antarwilayah."
    )
    return fig, explain


def build_extreme_regions_bar(df_year: pd.DataFrame, year: int, top_n: int = 5) -> tuple[go.Figure, str]:
    """Membuat Bar Chart perbandingan kabupaten/kota tertinggi dan terendah pada tahun terpilih."""
    ordered = df_year.sort_values("stunting_pct", ascending=False)
    highest = ordered.head(top_n).copy()
    lowest = ordered.tail(top_n).sort_values("stunting_pct", ascending=True).copy()
    combined = pd.concat([highest, lowest], ignore_index=True)
    combined["wilayah_label"] = combined["kabupaten_kota"] + " (" + combined["provinsi"] + ")"
    combined = combined.sort_values("stunting_pct", ascending=True)

    fig = go.Figure(
        go.Bar(
            x=combined["stunting_pct"],
            y=combined["wilayah_label"],
            orientation="h",
            marker_color=[
                CATEGORY_COLORS[str(cat)] for cat in combined["label_stunting"]
            ],
            text=[f"{v:.1f}%" for v in combined["stunting_pct"]],
            textposition="outside",
            customdata=np.stack(
                [combined["provinsi"], combined["label_stunting"].astype(str)], axis=-1
            ),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Stunting: %{x:.2f}%<br>"
                "Kategori: %{customdata[1]}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title=f"Bar Chart: {top_n} Kabupaten/Kota Tertinggi vs Terendah Stunting ({year})",
        xaxis_title="Prevalensi Stunting (%)",
        yaxis_title="Kabupaten/Kota (Provinsi)",
        xaxis=dict(range=[0, max(combined["stunting_pct"].max() * 1.16, 10)]),
    )
    apply_clean_layout(fig, height=420)

    max_r = highest.iloc[0]
    min_r = lowest.iloc[0]
    explain = (
        f"Pada tahun {year}, prevalensi stunting tertinggi tercatat di {max_r['kabupaten_kota']} "
        f"({max_r['provinsi']}) sebesar {max_r['stunting_pct']:.1f}% (kategori {max_r['label_stunting']}). "
        f"Nilai terendah tercatat di {min_r['kabupaten_kota']} ({min_r['provinsi']}) sebesar "
        f"{min_r['stunting_pct']:.1f}% (kategori {min_r['label_stunting']}), terpaut "
        f"{max_r['stunting_pct'] - min_r['stunting_pct']:.1f} poin persen."
    )
    return fig, explain


def build_trend_line_chart(
    df: pd.DataFrame, indicator: str, mode: str = "Nasional", selected_provinces: list[str] | None = None
) -> tuple[go.Figure, str]:
    """Membuat Grafik Garis/Kurva tren indikator 2013-2025 secara nasional atau per provinsi."""
    col_pct = f"{indicator}_pct"
    label = INDICATOR_LABELS[indicator]
    fig = go.Figure()

    if mode == "Nasional":
        agg = (
            df.groupby("tahun", as_index=False)[col_pct]
            .mean()
            .sort_values("tahun")
        )
        fig.add_trace(
            go.Scatter(
                x=agg["tahun"],
                y=agg[col_pct],
                mode="lines+markers",
                name="Rata-rata Wilayah Terfilter",
                line=dict(color=NEUTRAL_ACCENT, width=3),
                marker=dict(size=7, color="#115E59"),
                hovertemplate="Tahun %{x}<br>Rata-rata " + INDICATOR_SHORT[indicator] + ": %{y:.2f}%<extra></extra>",
            )
        )
        start_row, end_row = agg.iloc[0], agg.iloc[-1]
        diff = end_row[col_pct] - start_row[col_pct]
        arah = "meningkat" if diff > 0 else ("menurun" if diff < 0 else "stabil")
        explain = (
            f"Secara agregat wilayah terfilter, rata-rata {INDICATOR_SHORT[indicator]} bergerak dari "
            f"{start_row[col_pct]:.1f}% pada {int(start_row['tahun'])} menjadi {end_row[col_pct]:.1f}% pada "
            f"{int(end_row['tahun'])} ({arah} {abs(diff):.1f} poin persen). "
            f"Puncak tertinggi terjadi pada {int(agg.loc[agg[col_pct].idxmax(), 'tahun'])} "
            f"({agg[col_pct].max():.1f}%)."
        )
    else:
        provs = selected_provinces or sorted(df["provinsi"].unique())
        # Jika terlalu banyak provinsi (>8), tampilkan Top 5 tertinggi + rata-rata agar tidak spaghetti
        prov_means = df.groupby("provinsi")[col_pct].mean().sort_values(ascending=False)
        if len(provs) > 8:
            provs_to_plot = prov_means.head(6).index.tolist()
            subtitle_note = " (6 Provinsi Rata-rata Tertinggi)"
        else:
            provs_to_plot = [p for p in prov_means.index if p in provs]
            subtitle_note = ""

        agg = (
            df[df["provinsi"].isin(provs_to_plot)]
            .groupby(["tahun", "provinsi"], as_index=False)[col_pct]
            .mean()
            .sort_values("tahun")
        )
        palette = ["#0D9488", "#0284C7", "#D97706", "#DC2626", "#475569", "#7C3AED", "#0F766E", "#BE123C"]
        for idx, prov in enumerate(provs_to_plot):
            sub = agg[agg["provinsi"] == prov]
            fig.add_trace(
                go.Scatter(
                    x=sub["tahun"],
                    y=sub[col_pct],
                    mode="lines+markers",
                    name=prov,
                    line=dict(width=2.2, color=palette[idx % len(palette)]),
                    marker=dict(size=5),
                    hovertemplate=(
                        f"<b>{prov}</b><br>"
                        "Tahun: %{x}<br>"
                        f"Rata-rata {INDICATOR_SHORT[indicator]}: " + "%{y:.2f}%<extra></extra>"
                    ),
                )
            )
        nat_agg = df.groupby("tahun", as_index=False)[col_pct].mean().sort_values("tahun")
        fig.add_trace(
            go.Scatter(
                x=nat_agg["tahun"],
                y=nat_agg[col_pct],
                mode="lines",
                name="Rata-rata Keseluruhan",
                line=dict(width=2.5, color="#0F172A", dash="dash"),
                hovertemplate="<b>Rata-rata Keseluruhan</b><br>Tahun: %{x}<br>Nilai: %{y:.2f}%<extra></extra>",
            )
        )
        top_p = prov_means.index[0]
        low_p = prov_means.index[-1]
        explain = (
            f"Grafik menampilkan perkembangan {INDICATOR_SHORT[indicator]} antarprovinsi{subtitle_note} "
            f"dibandingkan rata-rata keseluruhan (garis putus-putus). Rata-rata tertinggi sepanjang periode "
            f"ditempati {top_p} ({prov_means.iloc[0]:.1f}%), sedangkan terendah berada di {low_p} "
            f"({prov_means.iloc[-1]:.1f}%)."
        )

    fig.update_layout(
        title=f"Grafik Garis/Kurva: Tren {label} ({df['tahun'].min()}–{df['tahun'].max()})",
        xaxis_title="Tahun",
        yaxis_title=f"Rata-rata {INDICATOR_SHORT[indicator]} (%)",
        xaxis=dict(dtick=1),
    )
    apply_clean_layout(fig, height=430, legend_title="Cakupan" if mode != "Nasional" else "")
    return fig, explain


def build_province_year_heatmap(df: pd.DataFrame, indicator: str) -> tuple[go.Figure, str]:
    """Membuat Heatmap rata-rata indikator per Provinsi x Tahun."""
    col_pct = f"{indicator}_pct"
    pivot = (
        df.pivot_table(index="provinsi", columns="tahun", values=col_pct, aggfunc="mean")
        .sort_index(ascending=True)
    )
    # Urutkan provinsi berdasarkan rata-rata tertinggi di atas
    row_order = pivot.mean(axis=1).sort_values(ascending=True).index
    pivot = pivot.loc[row_order]

    colorscale = (
        [[0.0, "#DCFCE7"], [0.35, "#FEF08A"], [0.65, "#FDBA74"], [1.0, "#DC2626"]]
        if indicator == "stunting"
        else [[0.0, "#F0FDFA"], [0.5, "#5EEAD4"], [1.0, "#0F766E"]]
    )
    fig = go.Figure(
        data=go.Heatmap(
            z=pivot.values,
            x=[str(c) for c in pivot.columns],
            y=pivot.index.tolist(),
            colorscale=colorscale,
            colorbar=dict(title=f"{INDICATOR_SHORT[indicator]} (%)"),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Tahun: %{x}<br>"
                f"Rata-rata {INDICATOR_SHORT[indicator]}: " + "%{z:.2f}%<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title=f"Heatmap: Sebaran {INDICATOR_LABELS[indicator]} per Provinsi × Tahun",
        xaxis_title="Tahun",
        yaxis_title="Provinsi",
    )
    height = max(420, min(850, 22 * len(pivot.index) + 120))
    apply_clean_layout(fig, height=height)

    stacked = pivot.stack()
    max_idx = stacked.idxmax()
    min_idx = stacked.idxmin()
    explain = (
        f"Peta panas merangkum {len(pivot.index)} provinsi sepanjang {len(pivot.columns)} tahun sekaligus. "
        f"Sel tergelap (tertinggi) muncul di {max_idx[0]} pada {max_idx[1]} ({stacked.max():.1f}%), "
        f"sedangkan sel terendah ada di {min_idx[0]} pada {min_idx[1]} ({stacked.min():.1f}%)."
    )
    return fig, explain


def build_province_ranking_bar(df: pd.DataFrame, indicator: str = "stunting") -> tuple[go.Figure, str]:
    """Membuat Bar Chart peringkat rata-rata provinsi."""
    col_pct = f"{indicator}_pct"
    agg = (
        df.groupby("provinsi", as_index=False)[col_pct]
        .mean()
        .sort_values(col_pct, ascending=True)
    )
    if indicator == "stunting":
        colors = [CATEGORY_COLORS[classify_who_stunting(v)] for v in agg[col_pct]]
        categories = [classify_who_stunting(v) for v in agg[col_pct]]
    else:
        colors = [NEUTRAL_ACCENT] * len(agg)
        categories = ["-"] * len(agg)

    fig = go.Figure(
        go.Bar(
            x=agg[col_pct],
            y=agg["provinsi"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:.1f}%" for v in agg[col_pct]],
            textposition="outside",
            customdata=categories,
            hovertemplate=(
                "<b>%{y}</b><br>"
                f"Rata-rata {INDICATOR_SHORT[indicator]}: " + "%{x:.2f}%<br>"
                + ("Kategori rata-rata WHO: %{customdata}<extra></extra>" if indicator == "stunting" else "<extra></extra>")
            ),
        )
    )
    fig.update_layout(
        title=f"Bar Chart: Peringkat Provinsi Berdasarkan Rata-rata {INDICATOR_SHORT[indicator]}",
        xaxis_title=f"Rata-rata {INDICATOR_SHORT[indicator]} (%)",
        yaxis_title="Provinsi",
        xaxis=dict(range=[0, max(agg[col_pct].max() * 1.14, 10)]),
    )
    height = max(440, min(820, 22 * len(agg) + 120))
    apply_clean_layout(fig, height=height)

    top_row = agg.iloc[-1]
    bot_row = agg.iloc[0]
    explain = (
        f"Dari {len(agg)} provinsi terpilih, rata-rata {INDICATOR_SHORT[indicator]} tertinggi berada di "
        f"{top_row['provinsi']} ({top_row[col_pct]:.1f}%) dan terendah di {bot_row['provinsi']} "
        f"({bot_row[col_pct]:.1f}%). Selisih antarprovinsi tertinggi dan terendah mencapai "
        f"{top_row[col_pct] - bot_row[col_pct]:.1f} poin persen."
    )
    return fig, explain


def build_province_boxplot(df: pd.DataFrame) -> tuple[go.Figure, str]:
    """Membuat Box Plot sebaran stunting antar kabupaten/kota per provinsi."""
    order = (
        df.groupby("provinsi")["stunting_pct"]
        .median()
        .sort_values(ascending=False)
        .index.tolist()
    )
    fig = go.Figure()
    for prov in order:
        sub = df[df["provinsi"] == prov]
        med = sub["stunting_pct"].median()
        color = CATEGORY_COLORS[classify_who_stunting(med)]
        fig.add_trace(
            go.Box(
                y=sub["stunting_pct"],
                name=prov,
                marker_color=color,
                boxmean=True,
                hovertemplate=(
                    f"<b>{prov}</b><br>"
                    "Stunting: %{y:.2f}%<extra></extra>"
                ),
            )
        )
    fig.update_layout(
        title="Box Plot: Sebaran Prevalensi Stunting Kabupaten/Kota per Provinsi",
        xaxis_title="Provinsi (diurutkan dari median tertinggi)",
        yaxis_title="Prevalensi Stunting (%)",
        showlegend=False,
        xaxis=dict(tickangle=-40),
    )
    apply_clean_layout(fig, height=480)

    iqr_stats = df.groupby("provinsi")["stunting_pct"].agg(
        median="median",
        q1=lambda s: s.quantile(0.25),
        q3=lambda s: s.quantile(0.75),
    )
    iqr_stats["iqr"] = iqr_stats["q3"] - iqr_stats["q1"]
    widest = iqr_stats["iqr"].idxmax()
    highest_med = iqr_stats["median"].idxmax()
    explain = (
        f"Box plot menunjukkan variasi antarkabupaten/kota di dalam tiap provinsi. "
        f"Median tertinggi dimiliki {highest_med} ({iqr_stats.loc[highest_med, 'median']:.1f}%), "
        f"sedangkan ketimpangan internal paling lebar (rentang antarkuartil/IQR terbesar) terjadi di "
        f"{widest} sebesar {iqr_stats.loc[widest, 'iqr']:.1f} poin persen."
    )
    return fig, explain


def build_top_bottom_10_chart(df: pd.DataFrame, mode: str = "Tertinggi") -> tuple[go.Figure, str]:
    """Membuat Bar Chart Top 10 kabupaten/kota tertinggi atau terendah berdasarkan rata-rata stunting."""
    agg = (
        df.groupby(["kabupaten_kota", "provinsi"], as_index=False)["stunting_pct"]
        .mean()
    )
    if mode == "Tertinggi":
        sub = agg.sort_values("stunting_pct", ascending=False).head(10).sort_values("stunting_pct", ascending=True)
    else:
        sub = agg.sort_values("stunting_pct", ascending=True).head(10).sort_values("stunting_pct", ascending=False)

    sub["label"] = sub["kabupaten_kota"] + " (" + sub["provinsi"] + ")"
    colors = [CATEGORY_COLORS[classify_who_stunting(v)] for v in sub["stunting_pct"]]

    fig = go.Figure(
        go.Bar(
            x=sub["stunting_pct"],
            y=sub["label"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:.1f}%" for v in sub["stunting_pct"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Rata-rata Stunting: %{x:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"Bar Chart: 10 Kabupaten/Kota dengan Rata-rata Stunting {mode}",
        xaxis_title="Rata-rata Stunting (%)",
        yaxis_title="Kabupaten/Kota",
        xaxis=dict(range=[0, max(sub["stunting_pct"].max() * 1.15, 10)]),
    )
    apply_clean_layout(fig, height=400)

    focus_row = sub.iloc[-1] if mode == "Tertinggi" else sub.iloc[-1]
    extreme = sub.sort_values("stunting_pct", ascending=(mode != "Tertinggi")).iloc[0]
    explain = (
        f"Pada kelompok 10 kabupaten/kota {mode.lower()}, peringkat pertama adalah "
        f"{extreme['kabupaten_kota']} ({extreme['provinsi']}) dengan rata-rata stunting "
        f"{extreme['stunting_pct']:.1f}%. Rentang nilai dalam 10 besar ini berkisar antara "
        f"{sub['stunting_pct'].min():.1f}% hingga {sub['stunting_pct'].max():.1f}%."
    )
    return fig, explain


def build_optional_choropleth(df: pd.DataFrame, geojson_path: Path) -> tuple[go.Figure, str] | None:
    """Membuat peta choropleth provinsi jika file GeoJSON tersedia di data/provinsi.geojson."""
    if not geojson_path.exists():
        return None
    with open(geojson_path, "r", encoding="utf-8") as f:
        geojson = json.load(f)

    # Deteksi otomatis properti nama provinsi di GeoJSON
    sample_props = geojson["features"][0].get("properties", {}) if geojson.get("features") else {}
    prop_key = None
    for candidate in ["PROVINSI", "provinsi", "Propinsi", "NAME_1", "name", "NAMOBJ"]:
        if candidate in sample_props:
            prop_key = candidate
            break
    if prop_key is None and sample_props:
        prop_key = next(iter(sample_props.keys()))
    if prop_key is None:
        return None

    agg = df.groupby("provinsi", as_index=False)["stunting_pct"].mean()
    fig = px.choropleth(
        agg,
        geojson=geojson,
        locations="provinsi",
        featureidkey=f"properties.{prop_key}",
        color="stunting_pct",
        color_continuous_scale=["#2E8B57", "#EAB308", "#F97316", "#DC2626"],
        labels={"stunting_pct": "Rata-rata Stunting (%)", "provinsi": "Provinsi"},
        title="Peta Choropleth: Rata-rata Prevalensi Stunting per Provinsi (%)",
    )
    fig.update_geos(fitbounds="locations", visible=False)
    apply_clean_layout(fig, height=460)
    top_p = agg.sort_values("stunting_pct", ascending=False).iloc[0]
    explain = (
        f"Peta choropleth memvisualisasikan sebaran geografis rata-rata stunting per provinsi; "
        f"warna lebih merah menunjukkan rata-rata lebih tinggi (tertinggi: {top_p['provinsi']} {top_p['stunting_pct']:.1f}%)."
    )
    return fig, explain


def build_stunting_histogram_kde(df: pd.DataFrame) -> tuple[go.Figure, str]:
    """Membuat Histogram sebaran nilai stunting dengan kurva density (KDE) di atasnya."""
    vals = df["stunting_pct"].dropna().to_numpy()
    fig = go.Figure()

    fig.add_trace(
        go.Histogram(
            x=vals,
            nbinsx=30,
            histnorm="probability density",
            name="Histogram Stunting",
            marker=dict(color="#5EEAD4", line=dict(color="#0F766E", width=0.8)),
            opacity=0.78,
            hovertemplate="Rentang Stunting: %{x:.1f}%<br>Kepadatan: %{y:.4f}<extra></extra>",
        )
    )

    if len(vals) > 5 and np.std(vals) > 0:
        kde = gaussian_kde(vals)
        x_grid = np.linspace(vals.min(), vals.max(), 200)
        y_kde = kde(x_grid)
        fig.add_trace(
            go.Scatter(
                x=x_grid,
                y=y_kde,
                mode="lines",
                name="Kurva Density (KDE)",
                line=dict(color="#0F766E", width=2.8),
                hovertemplate="Stunting: %{x:.1f}%<br>Estimasi Density: %{y:.4f}<extra></extra>",
            )
        )

    # Garis vertikal batas WHO untuk konteks visual
    for thresh, lbl, col in [
        (10, "Batas Sedang (10%)", CATEGORY_COLORS["Sedang"]),
        (20, "Batas Tinggi (20%)", CATEGORY_COLORS["Tinggi"]),
        (30, "Batas Sangat Tinggi (30%)", CATEGORY_COLORS["Sangat Tinggi"]),
    ]:
        fig.add_vline(
            x=thresh,
            line_dash="dot",
            line_color=col,
            annotation_text=lbl,
            annotation_position="top",
            annotation_font_size=10,
        )

    fig.update_layout(
        title="Histogram & Kurva Density (KDE): Sebaran Nilai Prevalensi Stunting (%)",
        xaxis_title="Prevalensi Stunting (%)",
        yaxis_title="Kepadatan Probabilitas (Density)",
        bargap=0.04,
    )
    apply_clean_layout(fig, height=430, legend_title="Lapisan")

    mean_v = float(np.mean(vals))
    med_v = float(np.median(vals))
    skew_desc = "condong ke kanan (ekor tinggi)" if mean_v > med_v + 0.3 else "relatif simetris"
    explain = (
        f"Sebaran nilai stunting memiliki rata-rata {mean_v:.1f}% dan median {med_v:.1f}% "
        f"(rentang {vals.min():.1f}%–{vals.max():.1f}%), dengan pola distribusi {skew_desc}. "
        f"Mayoritas observasi terkonsentrasi pada rentang 15%–30% (kategori Sedang hingga Tinggi)."
    )
    return fig, explain


def build_indicator_scatter(df: pd.DataFrame, x_col: str, y_col: str) -> tuple[go.Figure, str]:
    """Membuat Scatter Plot dua indikator pilihan dengan warna per kategori kerawanan."""
    x_pct = f"{x_col}_pct"
    y_pct = f"{y_col}_pct"
    fig = go.Figure()

    for cat in CATEGORY_ORDER:
        sub = df[df["label_stunting"] == cat]
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=sub[x_pct],
                y=sub[y_pct],
                mode="markers",
                name=cat,
                marker=dict(color=CATEGORY_COLORS[cat], size=6, opacity=0.65),
                customdata=np.stack(
                    [sub["kabupaten_kota"], sub["provinsi"], sub["tahun"].astype(str), sub["stunting_pct"]],
                    axis=-1,
                ),
                hovertemplate=(
                    "<b>%{customdata[0]}</b> (%{customdata[1]}, %{customdata[2]})<br>"
                    f"{INDICATOR_SHORT[x_col]}: " + "%{x:.1f}%<br>"
                    f"{INDICATOR_SHORT[y_col]}: " + "%{y:.1f}%<br>"
                    "Stunting: %{customdata[3]:.1f}% (Kategori " + cat + ")<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title=f"Scatter Plot: Hubungan {INDICATOR_SHORT[x_col]} vs {INDICATOR_SHORT[y_col]} per Kategori Kerawanan",
        xaxis_title=f"{INDICATOR_LABELS[x_col]} (%)",
        yaxis_title=f"{INDICATOR_LABELS[y_col]} (%)",
    )
    apply_clean_layout(fig, height=440, legend_title="Kategori Stunting")

    corr = df[x_pct].corr(df[y_pct])
    arah = "positif" if corr > 0.1 else ("negatif" if corr < -0.1 else "sangat lemah/mendekati nol")
    kuat = "kuat" if abs(corr) >= 0.6 else ("sedang" if abs(corr) >= 0.3 else "lemah")
    explain = (
        f"Hubungan antara {INDICATOR_SHORT[x_col]} dan {INDICATOR_SHORT[y_col]} pada data terfilter "
        f"memiliki korelasi Pearson r = {corr:.2f} (hubungan {arah} dengan kekuatan {kuat}). "
        f"Titik berwarna merah (Sangat Tinggi) cenderung mengelompok pada nilai indikator kerentanan gizi yang lebih tinggi."
    )
    return fig, explain


def build_correlation_heatmap(df: pd.DataFrame) -> tuple[go.Figure, str]:
    """Membuat Heatmap matriks korelasi Pearson lima indikator gizi balita."""
    cols_pct = [f"{c}_pct" for c in ["stunting", "underweight", "wasting", "severe_wasting", "overweight"]]
    names = [INDICATOR_SHORT[c.replace("_pct", "")] for c in cols_pct]
    corr = df[cols_pct].corr()
    corr.index = names
    corr.columns = names

    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=names,
            y=names,
            zmin=-1,
            zmax=1,
            colorscale=[[0.0, "#0D9488"], [0.5, "#F8FAFC"], [1.0, "#DC2626"]],
            text=np.round(corr.values, 2),
            texttemplate="%{text:.2f}",
            hovertemplate="Pasangan: %{y} × %{x}<br>Korelasi Pearson (r): %{z:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Heatmap Korelasi: Hubungan Linear Lima Indikator Gizi Balita",
        xaxis_title="Indikator",
        yaxis_title="Indikator",
    )
    apply_clean_layout(fig, height=420)

    stunt_corrs = corr["Stunting"].drop("Stunting")
    strongest_ind = stunt_corrs.abs().idxmax()
    strongest_val = stunt_corrs[strongest_ind]
    weakest_ind = stunt_corrs.abs().idxmin()
    weakest_val = stunt_corrs[weakest_ind]
    explain = (
        f"Di antara empat indikator lain, korelasi paling kuat terhadap Stunting dimiliki oleh "
        f"{strongest_ind} (r = {strongest_val:.2f}), sedangkan korelasi paling lemah adalah "
        f"{weakest_ind} (r = {weakest_val:.2f}). Hal ini membantu memahami indikator mana yang paling "
        f"beriringan dengan tingkat stunting di lapangan."
    )
    return fig, explain


def build_compact_stunting_trend_chart(df: pd.DataFrame) -> tuple[go.Figure, str]:
    """Membuat Grafik Garis Halus tren rata-rata stunting (2013-2025) berwarna hijau tua dengan label angka di tiap titik."""
    agg = (
        df.groupby("tahun", as_index=False)["stunting_pct"]
        .mean()
        .sort_values("tahun")
    )
    y_min = max(0.0, float(agg["stunting_pct"].min()) - 2.5)
    y_max = float(agg["stunting_pct"].max()) + 3.0

    fig = go.Figure(
        go.Scatter(
            x=agg["tahun"],
            y=agg["stunting_pct"],
            mode="lines+markers+text",
            name="Rata-rata Stunting",
            line=dict(color="#146C53", width=3.2, shape="spline", smoothing=0.65),
            marker=dict(size=8, color="#0D5C46", line=dict(color="#FFFFFF", width=1.8)),
            fill="tozeroy",
            fillcolor="rgba(20, 108, 83, 0.08)",
            text=[f"{v:.1f}%" for v in agg["stunting_pct"]],
            textposition="top center",
            textfont=dict(size=10, color="#0F5132"),
            hovertemplate="<b>Tahun %{x}</b><br>Rata-rata Stunting: %{y:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"Grafik Garis: Tren Rata-rata Stunting ({int(agg['tahun'].min())}–{int(agg['tahun'].max())})",
        xaxis_title="Tahun",
        yaxis_title="Rata-rata Stunting (%)",
        xaxis=dict(dtick=1),
        yaxis=dict(range=[y_min, y_max]),
        showlegend=False,
    )
    apply_clean_layout(fig, height=390)

    start_row, end_row = agg.iloc[0], agg.iloc[-1]
    diff = end_row["stunting_pct"] - start_row["stunting_pct"]
    arah = "meningkat" if diff > 0 else ("menurun" if diff < 0 else "stabil")
    explain = (
        f"Rata-rata stunting pada wilayah terpilih bergerak dari {start_row['stunting_pct']:.1f}% "
        f"pada {int(start_row['tahun'])} menjadi {end_row['stunting_pct']:.1f}% pada {int(end_row['tahun'])} "
        f"({arah} {abs(diff):.1f} poin persen), dengan puncak tertinggi pada "
        f"{int(agg.loc[agg['stunting_pct'].idxmax(), 'tahun'])} ({agg['stunting_pct'].max():.1f}%)."
    )
    return fig, explain
