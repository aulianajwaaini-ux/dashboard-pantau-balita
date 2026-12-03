"""Modul Chatbot 'Sobat Pantau - Asisten Penjelas Data' berbasis aturan & template.

Dirancang modular melalui antarmuka BaseSobatResponder agar mudah diganti
dengan backend LLM berbasis API di masa depan tanpa mengubah antarmuka Streamlit.
"""

from abc import ABC, abstractmethod
import re
import pandas as pd
import streamlit as st

from data_loader import CATEGORY_ORDER, INDICATOR_DEFINITIONS
from models import build_cluster_profile, evaluate_kmeans_range, train_classification_models

GREETING_TEXT = (
    "Halo, saya Sobat Pantau. Tanyakan apa saja tentang data stunting balita di dashboard ini."
)
DISCLAIMER_TEXT = (
    "Sobat Pantau hanya menjelaskan data dan memberi edukasi umum, bukan diagnosis atau saran medis."
)


class BaseSobatResponder(ABC):
    """Antarmuka dasar responder chatbot agar dapat diganti ke backend LLM API."""

    @abstractmethod
    def reply(self, question: str, df_all: pd.DataFrame, df_filtered: pd.DataFrame) -> str:
        """Menghasilkan jawaban berbasis pertanyaan dan konteks data dashboard."""


class TemplateSobatResponder(BaseSobatResponder):
    """Implementasi responder tanpa API key menggunakan template dan data/model dashboard."""

    @staticmethod
    def _extract_year(text: str, valid_years: list[int]) -> int | None:
        matches = re.findall(r"\b(20\d{2})\b", text)
        for m in matches:
            yr = int(m)
            if yr in valid_years:
                return yr
        return None

    @staticmethod
    def _extract_any_year(text: str) -> int | None:
        matches = re.findall(r"\b((?:19|20)\d{2})\b", text)
        return int(matches[0]) if matches else None

    @staticmethod
    def _match_province(text: str, provinces: list[str]) -> str | None:
        q = text.lower()
        aliases = {
            "diy": "DI Yogyakarta",
            "yogya": "DI Yogyakarta",
            "yogyakarta": "DI Yogyakarta",
            "jakarta": "DKI Jakarta",
            "dki": "DKI Jakarta",
            "ntb": "Nusa Tenggara Barat",
            "babel": "Kepulauan Bangka Belitung",
            "bangka belitung": "Kepulauan Bangka Belitung",
            "kepri": "Kepulauan Riau",
            "sumut": "Sumatera Utara",
            "sumbar": "Sumatera Barat",
            "sumsel": "Sumatera Selatan",
            "jabar": "Jawa Barat",
            "jateng": "Jawa Tengah",
            "jatim": "Jawa Timur",
            "kalsel": "Kalimantan Selatan",
            "kalteng": "Kalimantan Tengah",
            "kaltim": "Kalimantan Timur",
            "kaltara": "Kalimantan Utara",
            "sulsel": "Sulawesi Selatan",
            "sulteng": "Sulawesi Tengah",
            "sulut": "Sulawesi Utara",
            "sulbar": "Sulawesi Barat",
            "sultra": "Sulawesi Tenggara",
            "malut": "Maluku Utara",
        }
        for prov in sorted(provinces, key=len, reverse=True):
            if prov.lower() in q:
                return prov
        for alias, target in aliases.items():
            if re.search(rf"\b{re.escape(alias)}\b", q) and target in provinces:
                return target
        return None

    def reply(self, question: str, df_all: pd.DataFrame, df_filtered: pd.DataFrame) -> str:
        q = question.strip().lower()
        if not q:
            return "Silakan ketik pertanyaan Anda seputar data stunting atau hasil model di dashboard ini."

        # 1. Cek permintaan medis / diagnosis (tolak dengan sopan sesuai batasan)
        if any(
            kw in q
            for kw in ["diagnosis", "diagnosa", "obat", "resep", "dokter", "terapi", "anak saya", "mengobati"]
        ):
            return (
                "Maaf, saya tidak dapat memberikan diagnosis atau saran medis. "
                f"{DISCLAIMER_TEXT} Untuk pemeriksaan kondisi balita secara langsung, silakan konsultasikan ke fasilitas kesehatan atau tenaga medis."
            )

        # 2. Cek provinsi yang memang tidak ada di dataset (NTT & Kalimantan Barat)
        if any(
            kw in q
            for kw in ["ntt", "nusa tenggara timur", "kalimantan barat", "kalbar"]
        ):
            return (
                "Data untuk provinsi Nusa Tenggara Timur (NTT) dan Kalimantan Barat tidak tersedia dalam "
                "file sumber `data_stunting_final.xlsx`. Dataset hanya mencakup 32 provinsi."
            )

        # 3. Cek tahun di luar cakupan 2013-2025
        valid_years = sorted(df_all["tahun"].unique().tolist())
        any_yr = self._extract_any_year(q)
        if any_yr is not None and any_yr not in valid_years:
            return (
                f"Data untuk tahun {any_yr} tidak tersedia. Dashboard ini hanya mencakup tahun "
                f"{valid_years[0]} hingga {valid_years[-1]}."
            )

        # 4. Definisi singkat indikator
        if any(kw in q for kw in ["definisi", "arti ", "apa itu", "pengertian", "maksud"]):
            if "severe wasting" in q or "severe_wasting" in q or "sangat kurus" in q:
                return INDICATOR_DEFINITIONS["severe_wasting"]
            if "wasting" in q or "kurus" in q:
                return INDICATOR_DEFINITIONS["wasting"]
            if "underweight" in q or "berat kurang" in q:
                return INDICATOR_DEFINITIONS["underweight"]
            if "overweight" in q or "gizi lebih" in q:
                return INDICATOR_DEFINITIONS["overweight"]
            if "stunting" in q or "pendek" in q:
                return INDICATOR_DEFINITIONS["stunting"]

        # 5. Pertanyaan arti/profil cluster
        if any(kw in q for kw in ["cluster", "klaster", "k-means", "kmeans"]):
            km_eval = evaluate_kmeans_range(df_all)
            best_k = km_eval["best_k"]
            best_sil = float(
                km_eval["metrics_df"].loc[km_eval["metrics_df"]["k"] == best_k, "silhouette"].iloc[0]
            )
            _, profile_df = build_cluster_profile(df_all, km_eval["labels_by_k"][best_k])
            lines = [
                f"K-Means dijalankan pada 4 fitur (underweight, wasting, severe wasting, overweight) dan memilih **k = {best_k}** (Silhouette tertinggi = {best_sil:.3f}):"
            ]
            for _, r in profile_df.iterrows():
                lines.append(
                    f"- **{r['Cluster']}** ({int(r['Jumlah_Data']):,} data): {r['Karakteristik']}. "
                    f"Rata-rata underweight {r['Underweight_Pct']:.1f}%, wasting {r['Wasting_Pct']:.1f}%, "
                    f"overweight {r['Overweight_Pct']:.1f}%, dan rata-rata stunting (interpretasi) {r['Stunting_Interpretasi_Pct']:.1f}%."
                )
            return "\n".join(lines)

        # 6. Indikator paling berpengaruh
        if any(
            kw in q
            for kw in ["berpengaruh", "penting", "pengaruh", "faktor utama", "feature importance", "fitur"]
        ):
            clf_res = train_classification_models(df_all)
            fi = clf_res["feature_importance"].sort_values("Pentingnya (%)", ascending=False)
            top1 = fi.iloc[0]
            top2 = fi.iloc[1]
            corr_uw = df_all["stunting_pct"].corr(df_all["underweight_pct"])
            return (
                f"Berdasarkan Feature Importance Decision Tree (tanpa memasukkan kolom stunting), "
                f"indikator paling berpengaruh untuk memprediksi kategori kerawanan adalah **{top1['Fitur']}** "
                f"({top1['Pentingnya (%)']:.1f}%), diikuti **{top2['Fitur']}** ({top2['Pentingnya (%)']:.1f}%). "
                f"Secara korelasi linear terhadap stunting, underweight juga paling kuat (r = {corr_uw:.2f})."
            )

        # 7. Perbandingan akurasi & performa kedua model
        if any(
            kw in q
            for kw in ["akurasi", "model", "decision tree", "naive bayes", "macro", "f1", "klasifikasi"]
        ):
            clf_res = train_classification_models(df_all)
            dt = clf_res["models"]["Decision Tree"]
            nb = clf_res["models"]["Naive Bayes"]
            return (
                f"Evaluasi pada data uji 2023–2025 (latih 2013–2022) menunjukkan:\n"
                f"- **Decision Tree (max_depth=5)**: Akurasi **{dt['accuracy']*100:.2f}%**, Macro-F1 **{dt['macro_f1']*100:.2f}%**.\n"
                f"- **Naive Bayes (GaussianNB)**: Akurasi **{nb['accuracy']*100:.2f}%**, Macro-F1 **{nb['macro_f1']*100:.2f}%**.\n"
                f"Decision Tree unggul di kedua metrik dan lebih seimbang pada kelas minoritas (Rendah ~4%)."
            )

        # 8. Jumlah wilayah per kategori kerawanan (gunakan word boundary agar 'terendah' tidak cocok ke 'rendah')
        if any(
            re.search(rf"\b{kw}\b", q)
            for kw in ["kategori", "kerawanan", "komposisi", "proporsi", "rendah", "sedang", "sangat tinggi"]
        ) and not any(kw in q for kw in ["tertinggi", "terendah", "paling tinggi", "paling rendah"]):
            yr = self._extract_year(q, valid_years)
            sub = df_all[df_all["tahun"] == yr] if yr is not None else df_filtered
            scope_lbl = f"tahun {yr}" if yr is not None else "data terfilter saat ini"
            counts = sub["label_stunting"].value_counts().reindex(CATEGORY_ORDER, fill_value=0)
            total = int(counts.sum())
            if total == 0:
                return "Tidak ada data pada filter yang dipilih."
            parts = [
                f"- **{cat}**: {int(counts[cat]):,} baris ({counts[cat]/total*100:.1f}%)"
                for cat in CATEGORY_ORDER
            ]
            return f"Komposisi jumlah wilayah per kategori kerawanan pada {scope_lbl} (total {total:,}):\n" + "\n".join(parts)

        # 9. Tren suatu provinsi (atau tren nasional)
        prov_match = self._match_province(q, sorted(df_all["provinsi"].unique().tolist()))
        if "tren" in q or "perkembangan" in q or "naik" in q or "turun" in q or prov_match is not None:
            if prov_match is not None:
                sub = df_all[df_all["provinsi"] == prov_match]
                agg = sub.groupby("tahun")["stunting_pct"].mean().sort_index()
                first_y, last_y = int(agg.index[0]), int(agg.index[-1])
                diff = agg.iloc[-1] - agg.iloc[0]
                arah = "menurun" if diff < 0 else ("meningkat" if diff > 0 else "tetap")
                return (
                    f"Tren rata-rata stunting di **{prov_match}** ({first_y}–{last_y}): "
                    f"bergerak dari **{agg.iloc[0]:.1f}%** pada {first_y} menjadi **{agg.iloc[-1]:.1f}%** "
                    f"pada {last_y} ({arah} {abs(diff):.1f} poin persen). "
                    f"Puncak tertinggi tercatat pada {int(agg.idxmax())} ({agg.max():.1f}%) dan terendah pada "
                    f"{int(agg.idxmin())} ({agg.min():.1f}%)."
                )
            elif "tren" in q or "perkembangan" in q:
                agg = df_filtered.groupby("tahun")["stunting_pct"].mean().sort_index()
                if len(agg) < 2:
                    return "Pilih minimal 2 tahun pada filter agar tren antar tahun dapat dihitung."
                first_y, last_y = int(agg.index[0]), int(agg.index[-1])
                diff = agg.iloc[-1] - agg.iloc[0]
                arah = "menurun" if diff < 0 else ("meningkat" if diff > 0 else "stabil")
                return (
                    f"Tren rata-rata stunting pada cakupan data terfilter ({first_y}–{last_y}) "
                    f"{arah} {abs(diff):.1f} poin persen, dari **{agg.iloc[0]:.1f}%** menjadi **{agg.iloc[-1]:.1f}%**."
                )

        # 10. Provinsi atau kabupaten/kota tertinggi / terendah pada tahun tertentu
        if any(kw in q for kw in ["tertinggi", "terbesar", "paling tinggi", "terendah", "terkecil", "paling rendah"]):
            yr = self._extract_year(q, valid_years)
            if yr is None:
                yr = max(df_filtered["tahun"].unique()) if not df_filtered.empty else valid_years[-1]
            sub = df_all[df_all["tahun"] == yr]
            is_low = any(kw in q for kw in ["terendah", "terkecil", "paling rendah"])

            if "kabupaten" in q or "kota" in q or "kab" in q:
                row = sub.sort_values("stunting_pct", ascending=is_low).iloc[0]
                arah_lbl = "terendah" if is_low else "tertinggi"
                return (
                    f"Pada tahun **{yr}**, kabupaten/kota dengan stunting {arah_lbl} adalah "
                    f"**{row['kabupaten_kota']}** ({row['provinsi']}) sebesar **{row['stunting_pct']:.1f}%** "
                    f"(kategori **{row['label_stunting']}**)."
                )
            else:
                prov_agg = sub.groupby("provinsi")["stunting_pct"].mean().sort_values(ascending=is_low)
                top_p = prov_agg.index[0]
                top_v = prov_agg.iloc[0]
                kab_row = sub.sort_values("stunting_pct", ascending=is_low).iloc[0]
                arah_lbl = "terendah" if is_low else "tertinggi"
                return (
                    f"Pada tahun **{yr}**:\n"
                    f"- **Provinsi** rata-rata stunting {arah_lbl}: **{top_p}** (**{top_v:.1f}%**).\n"
                    f"- **Kabupaten/Kota** stunting {arah_lbl}: **{kab_row['kabupaten_kota']}** "
                    f"({kab_row['provinsi']}) sebesar **{kab_row['stunting_pct']:.1f}%**."
                )

        # 11. Fallback jujur jika pertanyaan di luar cakupan
        return (
            "Maaf, informasi tersebut tidak tersedia atau di luar cakupan data dashboard ini. "
            "Anda dapat menanyakan: provinsi/kabupaten tertinggi atau terendah pada tahun 2013–2025, "
            "tren suatu provinsi, jumlah wilayah per kategori kerawanan, arti tiap cluster K-Means, "
            "perbandingan akurasi Decision Tree vs Naive Bayes, indikator paling berpengaruh, atau definisi "
            "stunting, underweight, wasting, severe wasting, dan overweight."
        )


def get_chatbot_responder() -> BaseSobatResponder:
    """Factory responder chatbot (mudah diganti ke API LLM di masa depan)."""
    return TemplateSobatResponder()


def render_sobat_pantau_sidebar(df_all: pd.DataFrame, df_filtered: pd.DataFrame) -> None:
    """Merender panel obrolan Sobat Pantau di sidebar yang tersedia di seluruh halaman."""
    responder = get_chatbot_responder()

    if "sobat_history" not in st.session_state:
        st.session_state["sobat_history"] = [
            {"role": "assistant", "content": GREETING_TEXT}
        ]

    with st.sidebar.expander("💬 Sobat Pantau - Asisten Penjelas Data", expanded=False):
        st.caption(DISCLAIMER_TEXT)

        # Tombol pertanyaan cepat
        quick_questions = [
            "Provinsi tertinggi 2024?",
            "Perbandingan akurasi model?",
            "Arti tiap cluster?",
        ]
        q_cols = st.columns(len(quick_questions))
        for idx, qq in enumerate(quick_questions):
            if q_cols[idx].button(qq, key=f"sobat_quick_{idx}", width="stretch"):
                ans = responder.reply(qq, df_all, df_filtered)
                st.session_state["sobat_history"].append({"role": "user", "content": qq})
                st.session_state["sobat_history"].append({"role": "assistant", "content": ans})

        with st.form("sobat_pantau_form", clear_on_submit=True):
            user_q = st.text_input(
                "Tanyakan tentang data atau model",
                placeholder="Contoh: Tren Jawa Barat? / Definisi wasting?",
                label_visibility="collapsed",
            )
            c_send, c_reset = st.columns([0.65, 0.35])
            submitted = c_send.form_submit_button("Kirim", width="stretch")
            cleared = c_reset.form_submit_button("Reset", width="stretch")

        if cleared:
            st.session_state["sobat_history"] = [
                {"role": "assistant", "content": GREETING_TEXT}
            ]
            st.rerun()

        if submitted and user_q.strip():
            ans = responder.reply(user_q.strip(), df_all, df_filtered)
            st.session_state["sobat_history"].append({"role": "user", "content": user_q.strip()})
            st.session_state["sobat_history"].append({"role": "assistant", "content": ans})

        # Tampilkan riwayat terbaru di bagian atas agar langsung terlihat tanpa perlu scroll panjang
        history = st.session_state["sobat_history"]
        for msg in reversed(history[-6:]):
            if msg["role"] == "user":
                st.markdown(f"**Anda:** {msg['content']}")
            else:
                st.info(msg["content"])
