"""PantauBalita - Dashboard Interaktif Visualisasi Data Stunting Balita Indonesia."""

import streamlit as st

from chatbot import render_sobat_pantau_sidebar
from data_loader import filter_data, load_data
from pages_about import render_page_6_tentang
from pages_eda import (
    render_page_1_ringkasan,
    render_page_2_tren,
    render_page_3_wilayah,
    render_page_4_hubungan,
)
from pages_ml import render_page_5_ml

st.set_page_config(
    page_title="PantauBalita — Tumbuh Sehat Tanpa Stunting",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAV_PAGES = [
    ("🏠", "Ringkasan Nasional"),
    ("📈", "Tren Antar Tahun"),
    ("🗺️", "Perbandingan Wilayah"),
    ("🔗", "Hubungan Antar Indikator"),
    ("🤖", "Pengelompokan & Klasifikasi"),
    ("ℹ️", "Tentang & Batasan Data"),
]

SIDEBAR_GROWTH_SVG = """
<div class="sidebar-svg-card">
    <svg viewBox="0 0 240 110" width="100%" height="96" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Ilustrasi anak dan pengukur tinggi badan">
        <defs>
            <linearGradient id="sbBg" x1="0%" y1="0%" x2="100%" y2="100%">
                <stop offset="0%" stop-color="#D1FAE5"/>
                <stop offset="100%" stop-color="#E0F2FE"/>
            </linearGradient>
        </defs>
        <rect x="2" y="2" width="236" height="106" rx="12" fill="url(#sbBg)"/>
        <!-- Stadiometer / Pengukur Tinggi -->
        <rect x="174" y="14" width="14" height="84" rx="4" fill="#146C53"/>
        <line x1="174" y1="24" x2="182" y2="24" stroke="#FFFFFF" stroke-width="1.8"/>
        <line x1="174" y1="36" x2="180" y2="36" stroke="#FFFFFF" stroke-width="1.5"/>
        <line x1="174" y1="48" x2="182" y2="48" stroke="#FFFFFF" stroke-width="1.8"/>
        <line x1="174" y1="60" x2="180" y2="60" stroke="#FFFFFF" stroke-width="1.5"/>
        <line x1="174" y1="72" x2="182" y2="72" stroke="#FFFFFF" stroke-width="1.8"/>
        <line x1="174" y1="84" x2="180" y2="84" stroke="#FFFFFF" stroke-width="1.5"/>
        <rect x="148" y="34" width="32" height="5" rx="2" fill="#F59E0B"/>
        <!-- Anak lebih tinggi -->
        <circle cx="122" cy="40" r="11" fill="#FDBA74"/>
        <path d="M111 38 C111 28, 133 28, 133 38" fill="#0F172A"/>
        <circle cx="118.5" cy="40" r="1.3" fill="#0F172A"/>
        <circle cx="125.5" cy="40" r="1.3" fill="#0F172A"/>
        <path d="M119 44 Q122 47 125 44" stroke="#9A3412" stroke-width="1.4" fill="none" stroke-linecap="round"/>
        <rect x="110" y="53" width="24" height="28" rx="9" fill="#0D9488"/>
        <rect x="113" y="80" width="7" height="17" rx="3" fill="#1E293B"/>
        <rect x="124" y="80" width="7" height="17" rx="3" fill="#1E293B"/>
        <!-- Anak lebih kecil -->
        <circle cx="72" cy="54" r="9.5" fill="#FED7AA"/>
        <path d="M62.5 52 C63 43, 81 43, 81.5 52" fill="#334155"/>
        <circle cx="69" cy="54" r="1.2" fill="#0F172A"/>
        <circle cx="75" cy="54" r="1.2" fill="#0F172A"/>
        <path d="M69.5 57.5 Q72 60 74.5 57.5" stroke="#9A3412" stroke-width="1.3" fill="none" stroke-linecap="round"/>
        <rect x="62" y="65" width="20" height="21" rx="8" fill="#2563EB"/>
        <rect x="64.5" y="85" width="6" height="12" rx="2.5" fill="#334155"/>
        <rect x="73.5" y="85" width="6" height="12" rx="2.5" fill="#334155"/>
        <!-- Garis ukur & aksen daun -->
        <circle cx="32" cy="26" r="10" fill="#FFFFFF" opacity="0.7"/>
        <path d="M27 26 L31 30 L38 22" stroke="#146C53" stroke-width="2.4" fill="none" stroke-linecap="round" stroke-linejoin="round"/>
        <rect x="20" y="96" width="182" height="4" rx="2" fill="#99F6E4"/>
    </svg>
</div>
"""

HERO_BANNER_SVG = """
<svg viewBox="0 0 210 135" width="195" height="126" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Ilustrasi pemantauan pertumbuhan anak">
    <rect x="10" y="8" width="190" height="118" rx="18" fill="rgba(255,255,255,0.10)" stroke="rgba(255,255,255,0.22)"/>
    <!-- Pengukur Tinggi Badan -->
    <rect x="150" y="18" width="14" height="96" rx="4" fill="#FFFFFF" opacity="0.92"/>
    <line x1="150" y1="30" x2="158" y2="30" stroke="#0D5C46" stroke-width="2"/>
    <line x1="150" y1="44" x2="156" y2="44" stroke="#0D5C46" stroke-width="1.6"/>
    <line x1="150" y1="58" x2="158" y2="58" stroke="#0D5C46" stroke-width="2"/>
    <line x1="150" y1="72" x2="156" y2="72" stroke="#0D5C46" stroke-width="1.6"/>
    <line x1="150" y1="86" x2="158" y2="86" stroke="#0D5C46" stroke-width="2"/>
    <line x1="150" y1="100" x2="156" y2="100" stroke="#0D5C46" stroke-width="1.6"/>
    <rect x="118" y="39" width="38" height="6" rx="3" fill="#FBBF24"/>
    <!-- Anak Tersenyum -->
    <circle cx="96" cy="46" r="13" fill="#FDE68A"/>
    <path d="M83 43 C84 31, 108 31, 109 43" fill="#0F172A"/>
    <circle cx="92" cy="46" r="1.5" fill="#0F172A"/>
    <circle cx="100" cy="46" r="1.5" fill="#0F172A"/>
    <path d="M92.5 51 Q96 54.5 99.5 51" stroke="#9A3412" stroke-width="1.6" fill="none" stroke-linecap="round"/>
    <rect x="81" y="61" width="30" height="33" rx="11" fill="#34D399"/>
    <rect x="85" y="92" width="8" height="22" rx="4" fill="#E2E8F0"/>
    <rect x="99" y="92" width="8" height="22" rx="4" fill="#E2E8F0"/>
    <!-- Kurva Pertumbuhan Sehat -->
    <path d="M24 94 L42 78 L56 84 L72 62" stroke="#A7F3D0" stroke-width="3" fill="none" stroke-linecap="round" stroke-linejoin="round"/>
    <circle cx="42" cy="78" r="3.5" fill="#FFFFFF"/>
    <circle cx="56" cy="84" r="3.5" fill="#FFFFFF"/>
    <circle cx="72" cy="62" r="4" fill="#FBBF24"/>
    <line x1="22" y1="114" x2="176" y2="114" stroke="rgba(255,255,255,0.45)" stroke-width="2.5" stroke-linecap="round"/>
</svg>
"""


def inject_custom_css() -> None:
    """Menyuntikkan CSS kustom tata letak dashboard kesehatan modern."""
    st.markdown(
        """
        <style>
        /* Latar belakang utama bersih lembut */
        .stApp {
            background: linear-gradient(180deg, #F4F7F6 0%, #F8FAFC 100%);
            color: #0F172A;
        }
        header[data-testid="stHeader"] {
            background: transparent !important;
        }
        .main .block-container {
            padding-top: 1.1rem;
            padding-bottom: 2.5rem;
            max-width: 1400px;
        }

        /* Sidebar Hijau Mint Lembut (#EDF7F5) */
        section[data-testid="stSidebar"] {
            background-color: #EDF7F5;
            border-right: 1px solid #D1EAE4;
        }
        .sidebar-svg-card {
            background-color: #FFFFFF;
            border: 1px solid #CBE7DF;
            border-radius: 14px;
            padding: 8px;
            margin-bottom: 0.75rem;
            box-shadow: 0 2px 10px rgba(15, 81, 50, 0.06);
        }
        .sidebar-brand-title {
            font-size: 1.5rem;
            font-weight: 800;
            color: #0F5132;
            margin: 0 0 2px 0;
            letter-spacing: -0.02em;
        }
        .sidebar-brand-sub {
            font-size: 0.83rem;
            color: #3D5A52;
            line-height: 1.4;
            margin: 0 0 0.75rem 0;
        }
        .sidebar-section-label {
            font-size: 0.75rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #146C53;
            margin: 0.35rem 0 0.45rem 0;
        }
        .sidebar-footer-note {
            margin-top: 1rem;
            padding: 10px 12px;
            background-color: #E2F2EE;
            border: 1px solid #C5E4DC;
            border-radius: 10px;
            font-size: 0.76rem;
            color: #1F4E42;
            line-height: 1.45;
        }

        /* Tombol navigasi pil / persegi panjang membulat di sidebar */
        section[data-testid="stSidebar"] .stButton > button {
            width: 100%;
            border-radius: 10px !important;
            padding: 0.55rem 0.85rem !important;
            margin-bottom: 2px;
            font-size: 0.9rem !important;
            font-weight: 600 !important;
            display: flex !important;
            justify-content: flex-start !important;
            align-items: center !important;
            text-align: left !important;
            transition: all 0.15s ease !important;
        }
        section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
            background-color: #146C53 !important;
            border: 1px solid #146C53 !important;
            color: #FFFFFF !important;
            box-shadow: 0 3px 10px rgba(20, 108, 83, 0.24) !important;
        }
        section[data-testid="stSidebar"] .stButton > button[kind="primary"] p {
            color: #FFFFFF !important;
        }
        section[data-testid="stSidebar"] .stButton > button[kind="secondary"] {
            background-color: rgba(255, 255, 255, 0.78) !important;
            border: 1px solid #D5EAE3 !important;
            color: #334155 !important;
        }
        section[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
            background-color: #FFFFFF !important;
            border-color: #146C53 !important;
            color: #0F5132 !important;
        }

        /* Dropdown filter global & expander Sobat Pantau di sidebar */
        section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
            background-color: #FFFFFF !important;
            border: 1px solid #CBE7DF !important;
            border-radius: 10px !important;
        }
        section[data-testid="stSidebar"] span[data-baseweb="tag"] {
            background-color: #D1FAE5 !important;
            color: #0F5132 !important;
            border-radius: 6px !important;
        }
        section[data-testid="stSidebar"] div[data-testid="stExpander"] {
            background-color: #FFFFFF;
            border: 1px solid #CBE7DF;
            border-radius: 12px;
            box-shadow: 0 2px 8px rgba(15, 81, 50, 0.06);
        }

        /* Hero Banner Hijau Tua Gradasi */
        .hero-banner {
            background: linear-gradient(90deg, #0D5C46 0%, #157F62 100%);
            border-radius: 16px;
            padding: 22px 28px;
            margin-bottom: 1.25rem;
            box-shadow: 0 10px 28px rgba(13, 92, 70, 0.18);
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 20px;
            color: #FFFFFF;
        }
        .hero-left {
            flex: 1;
            min-width: 0;
        }
        .hero-title {
            font-size: 1.72rem;
            font-weight: 800;
            color: #FFFFFF;
            margin: 0 0 6px 0;
            letter-spacing: -0.02em;
        }
        .hero-subtitle {
            font-size: 0.95rem;
            color: #D1FAE5;
            margin: 0 0 14px 0;
            line-height: 1.5;
            max-width: 720px;
        }
        .hero-pills {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
        }
        .hero-pill {
            background-color: rgba(255, 255, 255, 0.12);
            border: 1px solid rgba(255, 255, 255, 0.32);
            border-radius: 999px;
            padding: 5px 13px;
            font-size: 0.81rem;
            font-weight: 600;
            color: #FFFFFF;
            white-space: nowrap;
        }
        .hero-right {
            flex-shrink: 0;
            display: flex;
            align-items: center;
        }
        @media (max-width: 820px) {
            .hero-right { display: none; }
        }

        /* Header Sub-Halaman & Kotak Insight Utama */
        .subpage-title {
            font-size: 1.5rem;
            font-weight: 800;
            color: #0F172A;
            margin: 0 0 4px 0;
            letter-spacing: -0.015em;
        }
        .subpage-caption {
            font-size: 0.88rem;
            color: #475569;
            margin: 0 0 8px 0;
        }
        .insight-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 14px 18px;
            box-shadow: 0 3px 12px rgba(15, 23, 42, 0.05);
            display: flex;
            align-items: flex-start;
            gap: 13px;
            margin-bottom: 0.85rem;
        }
        .insight-pin-circle {
            width: 34px;
            height: 34px;
            border-radius: 50%;
            background-color: #2563EB;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
            margin-top: 2px;
            box-shadow: 0 3px 8px rgba(37, 99, 235, 0.28);
        }
        .insight-label {
            font-size: 0.78rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #2563EB;
            margin-bottom: 3px;
        }
        .insight-text {
            font-size: 0.92rem;
            color: #1E293B;
            line-height: 1.48;
            font-weight: 500;
        }

        /* 4 Kartu KPI dengan Garis Atas Berwarna & Ikon Kanan */
        .kpi-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 16px 18px;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
            height: 100%;
        }
        .kpi-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 20px rgba(15, 23, 42, 0.09);
        }
        .kpi-top {
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            gap: 10px;
            margin-bottom: 8px;
        }
        .kpi-title {
            font-size: 0.86rem;
            font-weight: 700;
            color: #475569;
            margin: 0;
        }
        .kpi-icon-box {
            width: 36px;
            height: 36px;
            border-radius: 10px;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }
        .kpi-value {
            font-size: 1.85rem;
            font-weight: 800;
            color: #0F172A;
            line-height: 1.15;
            margin-bottom: 10px;
        }
        .kpi-delta-badge {
            display: inline-block;
            border-radius: 999px;
            padding: 3px 10px;
            font-size: 0.77rem;
            font-weight: 600;
        }
        .kpi-delta-good {
            background-color: #DCFCE7;
            color: #166534;
        }
        .kpi-delta-warn {
            background-color: #FEE2E2;
            color: #991B1B;
        }
        .kpi-delta-neutral {
            background-color: #F1F5F9;
            color: #475569;
        }

        /* Kartu Putih untuk Grafik & Daftar Peringkat */
        div[data-testid="stPlotlyChart"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 12px 14px 6px 14px;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
        }
        div[data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 4px solid #146C53;
            border-radius: 12px;
            padding: 14px 18px;
            box-shadow: 0 3px 12px rgba(15, 23, 42, 0.05);
        }
        div[data-testid="stDataFrame"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 6px;
            box-shadow: 0 3px 12px rgba(15, 23, 42, 0.04);
        }

        /* Kartu Daftar Peringkat Provinsi */
        .rank-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 18px 20px;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
        }
        .rank-card-title {
            font-size: 1.02rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0 0 12px 0;
        }
        .rank-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 16px;
        }
        @media (max-width: 768px) {
            .rank-grid { grid-template-columns: 1fr; }
        }
        .rank-col-header-high {
            font-size: 0.82rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #E11D48;
            border-bottom: 2px solid #FFE4E6;
            padding-bottom: 6px;
            margin-bottom: 8px;
        }
        .rank-col-header-low {
            font-size: 0.82rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #16A34A;
            border-bottom: 2px solid #DCFCE7;
            padding-bottom: 6px;
            margin-bottom: 8px;
        }
        .rank-item {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 7px 6px;
            border-bottom: 1px dashed #F1F5F9;
            font-size: 0.86rem;
        }
        .rank-left {
            display: flex;
            align-items: center;
            gap: 8px;
            min-width: 0;
        }
        .rank-badge-high {
            width: 22px;
            height: 22px;
            border-radius: 6px;
            background-color: #FFF1F2;
            color: #E11D48;
            font-weight: 700;
            font-size: 0.76rem;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }
        .rank-badge-low {
            width: 22px;
            height: 22px;
            border-radius: 6px;
            background-color: #F0FDF4;
            color: #16A34A;
            font-weight: 700;
            font-size: 0.76rem;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }
        .rank-prov {
            color: #1E293B;
            font-weight: 600;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
        }
        .rank-val-high {
            color: #E11D48;
            font-weight: 700;
            flex-shrink: 0;
        }
        .rank-val-low {
            color: #16A34A;
            font-weight: 700;
            flex-shrink: 0;
        }
        .rank-footer {
            margin-top: 12px;
            padding-top: 10px;
            border-top: 1px solid #F1F5F9;
            font-size: 0.77rem;
            color: #64748B;
        }

        /* Tombol konten utama & tab aktif */
        .main .stButton > button {
            border-radius: 9px;
            border: 1px solid #CBE7DF;
            background-color: #FFFFFF;
            color: #146C53 !important;
            font-weight: 600;
        }
        .main .stButton > button:hover {
            background-color: #146C53;
            border-color: #146C53;
            color: #FFFFFF !important;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            color: #146C53 !important;
            border-bottom-color: #146C53 !important;
            font-weight: 700;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero_banner(df_filtered, eff_years: list[int], eff_provinces: list[str]) -> None:
    """Merender Hero Banner gradasi hijau tua dengan 4 lencana dan ilustrasi SVG anak."""
    n_obs = len(df_filtered)
    n_prov = df_filtered["provinsi"].nunique()
    n_years = df_filtered["tahun"].nunique()
    yr_range = (
        f"{min(eff_years)}–{max(eff_years)}"
        if len(eff_years) > 1
        else f"{eff_years[0]}"
    )

    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-left">
                <div class="hero-title">PantauBalita — Tumbuh Sehat Tanpa Stunting</div>
                <div class="hero-subtitle">
                    Dashboard interaktif visualisasi data gizi dan prevalensi stunting balita Indonesia untuk memantau tren, membandingkan ketimpangan antarwilayah, serta mendukung pemodelan berbasis data.
                </div>
                <div class="hero-pills">
                    <span class="hero-pill">📊 {n_obs:,} Pengamatan Aktif</span>
                    <span class="hero-pill">🗺️ {n_prov} Provinsi</span>
                    <span class="hero-pill">📅 {n_years} Tahun ({yr_range})</span>
                    <span class="hero-pill">🏥 Standar Kategori WHO</span>
                </div>
            </div>
            <div class="hero-right">
                {HERO_BANNER_SVG}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    inject_custom_css()
    df_all = load_data()

    if "current_page" not in st.session_state:
        st.session_state["current_page"] = NAV_PAGES[0][1]

    # 1. Sidebar Hijau Mint Lembut
    with st.sidebar:
        st.markdown(SIDEBAR_GROWTH_SVG, unsafe_allow_html=True)
        st.markdown('<div class="sidebar-brand-title">PantauBalita</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="sidebar-brand-sub">Visualisasi Data Gizi &amp; Stunting Balita Indonesia (2013–2025)</div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="sidebar-section-label">Navigasi Halaman</div>', unsafe_allow_html=True)
        for idx, (icon, label) in enumerate(NAV_PAGES):
            is_active = st.session_state["current_page"] == label
            if st.button(
                f"{icon}  {label}",
                key=f"nav_btn_{idx}",
                type="primary" if is_active else "secondary",
                width="stretch",
            ):
                st.session_state["current_page"] = label
                st.rerun()

        st.divider()
        st.markdown('<div class="sidebar-section-label">Filter Global</div>', unsafe_allow_html=True)

        all_years = sorted(df_all["tahun"].unique().tolist())
        selected_years = st.multiselect(
            "Tahun",
            options=all_years,
            default=all_years,
            help="Pilih satu atau beberapa tahun. Kosongkan untuk menampilkan semua tahun.",
        )

        all_provinces = sorted(df_all["provinsi"].unique().tolist())
        selected_provinces = st.multiselect(
            "Provinsi",
            options=all_provinces,
            default=[],
            placeholder="Semua provinsi (32 provinsi)",
            help="Kosongkan untuk menampilkan seluruh 32 provinsi, atau pilih provinsi tertentu.",
        )

        eff_years = selected_years if selected_years else all_years
        eff_provinces = selected_provinces if selected_provinces else all_provinces
        df_filtered = filter_data(df_all, eff_years, eff_provinces)

    render_sobat_pantau_sidebar(df_all, df_filtered)

    st.sidebar.markdown(
        f"""
        <div class="sidebar-footer-note">
            <b>Pembaruan &amp; Cakupan Data</b><br>
            Sumber: <code>data_stunting_final.xlsx</code> (sheet <code>data</code>)<br>
            Data aktif: <b>{len(df_filtered):,}</b> baris • <b>{df_filtered['id_wilayah'].nunique()}</b> kab/kota • <b>{df_filtered['provinsi'].nunique()}</b> provinsi.<br>
            Catatan: NTT &amp; Kalimantan Barat tidak tersedia di sumber.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 2. Hero Banner Utama
    render_hero_banner(df_filtered, eff_years, eff_provinces)

    active_page = st.session_state["current_page"]
    if active_page == NAV_PAGES[0][1]:
        render_page_1_ringkasan(df_all, df_filtered)
    elif active_page == NAV_PAGES[1][1]:
        render_page_2_tren(df_filtered)
    elif active_page == NAV_PAGES[2][1]:
        render_page_3_wilayah(df_filtered)
    elif active_page == NAV_PAGES[3][1]:
        render_page_4_hubungan(df_filtered)
    elif active_page == NAV_PAGES[4][1]:
        render_page_5_ml(df_all)
    else:
        render_page_6_tentang(df_all)


if __name__ == "__main__":
    main()
