"""Modul pemuatan, prapemrosesan tampilan, dan pemfilteran data PantauBalita."""

from pathlib import Path
import pandas as pd
import streamlit as st

DATA_PATH = Path(__file__).resolve().parent / "data_stunting_final.xlsx"
GEOJSON_PATH = Path(__file__).resolve().parent / "data" / "provinsi.geojson"

INDICATOR_COLS = [
    "stunting",
    "underweight",
    "wasting",
    "severe_wasting",
    "overweight",
]

INDICATOR_LABELS = {
    "stunting": "Stunting (Pendek)",
    "underweight": "Underweight (Berat Kurang)",
    "wasting": "Wasting (Kurus)",
    "severe_wasting": "Severe Wasting (Sangat Kurus)",
    "overweight": "Overweight (Gizi Lebih)",
}

INDICATOR_SHORT = {
    "stunting": "Stunting",
    "underweight": "Underweight",
    "wasting": "Wasting",
    "severe_wasting": "Severe Wasting",
    "overweight": "Overweight",
}

INDICATOR_DEFINITIONS = {
    "stunting": (
        "Stunting (balita pendek) adalah kondisi gagal tumbuh akibat kekurangan gizi kronis "
        "dan infeksi berulang dalam jangka panjang, ditandai tinggi/panjang badan menurut umur "
        "di bawah -2 SD standar WHO."
    ),
    "underweight": (
        "Underweight (berat badan kurang) menggambarkan kekurangan gizi secara umum (akut maupun kronis) "
        "berdasarkan indeks berat badan menurut umur di bawah -2 SD standar WHO."
    ),
    "wasting": (
        "Wasting (gizi kurang/kurus) menunjukkan kekurangan gizi akut akibat asupan tidak memadai "
        "atau sakit mendadak, berdasarkan berat badan menurut tinggi/panjang badan di bawah -2 SD."
    ),
    "severe_wasting": (
        "Severe wasting (gizi buruk/sangat kurus) merupakan bentuk kekurangan gizi akut berat "
        "dengan berat badan menurut tinggi/panjang badan di bawah -3 SD standar WHO."
    ),
    "overweight": (
        "Overweight (gizi lebih/berat badan berlebih) adalah kondisi kelebihan berat badan menurut "
        "tinggi/panjang badan di atas +2 SD standar WHO yang meningkatkan risiko obesitas."
    ),
}

CATEGORY_ORDER = ["Rendah", "Sedang", "Tinggi", "Sangat Tinggi"]

CATEGORY_COLORS = {
    "Rendah": "#2E8B57",
    "Sedang": "#EAB308",
    "Tinggi": "#F97316",
    "Sangat Tinggi": "#DC2626",
}

NEUTRAL_PRIMARY = "#0F172A"
NEUTRAL_SECONDARY = "#64748B"
NEUTRAL_ACCENT = "#0D9488"
NEUTRAL_TEAL_DARK = "#115E59"
NEUTRAL_TEAL_LIGHT = "#99F6E4"
NEUTRAL_MUTED = "#94A3B8"


@st.cache_data(show_spinner="Memuat data stunting balita...")
def load_data(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Memuat sheet 'data' dari Excel tanpa mengubah isi data asli."""
    df = pd.read_excel(path, sheet_name="data")
    df["tahun"] = df["tahun"].astype(int)
    df["id_wilayah"] = df["id_wilayah"].astype(int)
    df["label_stunting"] = pd.Categorical(
        df["label_stunting"], categories=CATEGORY_ORDER, ordered=True
    )
    for col in INDICATOR_COLS:
        df[f"{col}_pct"] = df[col] * 100.0
    return df


@st.cache_data
def compute_data_audit(df: pd.DataFrame) -> dict:
    """Menghitung statistik cakupan dan batasan data secara otomatis dari dataset."""
    df_sorted = df.sort_values(["id_wilayah", "tahun"])
    identical_all5 = int(
        (df_sorted.groupby("id_wilayah")[INDICATOR_COLS].diff() == 0).all(axis=1).sum()
    )
    identical_stunting = int(
        (df_sorted.groupby("id_wilayah")["stunting"].diff() == 0).sum()
    )
    total_transitions = int(len(df_sorted) - df_sorted["id_wilayah"].nunique())
    severe_gt_wasting = int((df["severe_wasting"] > df["wasting"]).sum())

    return {
        "n_rows": int(len(df)),
        "n_kabkota": int(df["id_wilayah"].nunique()),
        "n_provinsi": int(df["provinsi"].nunique()),
        "tahun_min": int(df["tahun"].min()),
        "tahun_max": int(df["tahun"].max()),
        "identical_all5": identical_all5,
        "identical_stunting": identical_stunting,
        "total_transitions": total_transitions,
        "severe_gt_wasting": severe_gt_wasting,
        "missing_provinces": ["Nusa Tenggara Timur", "Kalimantan Barat"],
        "label_counts": df["label_stunting"].value_counts().reindex(CATEGORY_ORDER, fill_value=0).to_dict(),
    }


def filter_data(
    df: pd.DataFrame,
    selected_years: list[int] | None = None,
    selected_provinces: list[str] | None = None,
) -> pd.DataFrame:
    """Memfilter dataframe berdasarkan daftar tahun dan provinsi terpilih."""
    mask = pd.Series(True, index=df.index)
    if selected_years:
        mask &= df["tahun"].isin(selected_years)
    if selected_provinces:
        mask &= df["provinsi"].isin(selected_provinces)
    return df.loc[mask].copy()


def classify_who_stunting(pct_value: float) -> str:
    """Mengembalikan kategori kerawanan WHO berdasarkan nilai persentase stunting."""
    if pct_value < 10.0:
        return "Rendah"
    if pct_value < 20.0:
        return "Sedang"
    if pct_value < 30.0:
        return "Tinggi"
    return "Sangat Tinggi"


def fmt_pct(value: float, decimals: int = 1) -> str:
    """Memformat angka persen dengan tanda koma desimal atau titik standar yang rapi."""
    return f"{value:.{decimals}f}%"
