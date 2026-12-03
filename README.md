# PantauBalita — Dashboard Visualisasi Data Stunting Balita Indonesia

Dashboard interaktif berbasis Python, Streamlit, Plotly, dan scikit-learn untuk mata kuliah **Visualisasi Data**, menggunakan dataset `data_stunting_final.xlsx` (sheet `data`).

## Fitur Utama
1. **Ringkasan Nasional:** Kartu KPI (stunting, underweight, wasting, overweight) beserta selisih terhadap tahun sebelumnya, Pie/Donut chart komposisi kategori kerawanan WHO, dan perbandingan kabupaten/kota tertinggi vs terendah.
2. **Tren Antar Tahun (2013–2025):** Grafik garis/kurva indikator secara nasional maupun per provinsi serta heatmap Provinsi × Tahun.
3. **Perbandingan Wilayah:** Bar chart peringkat provinsi, box plot sebaran kabupaten/kota per provinsi, bar chart 10 kabupaten/kota tertinggi & terendah, peta choropleth opsional (jika `data/provinsi.geojson` tersedia), serta tabel interaktif yang dapat dicari dan diurutkan.
4. **Hubungan Antar Indikator:** Histogram dengan kurva density (KDE) untuk sebaran stunting, scatter plot dua indikator pilihan berwarna per kategori kerawanan, dan heatmap korelasi lima indikator.
5. **Pengelompokan & Klasifikasi:**
   - **K-Means:** Evaluasi kurva Elbow dan Silhouette (`k = 2..6`), scatter plot PCA 2D, bar chart ukuran cluster, radar chart profil cluster, dan tabel anggota cluster.
   - **Klasifikasi (Decision Tree & Naive Bayes):** Pembagian waktu (latih 2013–2022, uji 2023–2025) tanpa kolom `stunting` sebagai fitur (mencegah kebocoran label), lengkap dengan akurasi, presisi, recall, F1 per kelas, macro-F1, confusion matrix, feature importance, dan visualisasi pohon keputusan.
6. **Tentang & Batasan Data:** Dokumentasi cakupan data (478 kabupaten/kota, 32 provinsi, 2013–2025; NTT dan Kalimantan Barat tidak tersedia), catatan nilai identik antar tahun, ambang WHO, serta definisi indikator.
7. **Sobat Pantau - Asisten Penjelas Data:** Panel obrolan berbasis template & kata kunci (tanpa API key) di sidebar serta tombol **"Jelaskan grafik ini"** pada setiap grafik utama.

## Struktur File
- `app.py` — Titik masuk aplikasi Streamlit, navigasi 6 halaman, dan filter global sidebar.
- `data_loader.py` — Pemuatan data Excel (`@st.cache_data`), pemfilteran, audit batasan data, dan palet warna semantik.
- `charts.py` — Pembuat grafik Plotly, keterangan **"Mengapa grafik ini?"**, dan tombol **"Jelaskan grafik ini"**.
- `pages_eda.py` — Halaman 1 sampai 4 (eksplorasi & visualisasi data).
- `models.py` — Pelatihan model ML (`@st.cache_resource` / `@st.cache_data`) dengan aturan anti-kebocoran data.
- `pages_ml.py` — Halaman 5 (K-Means, Decision Tree, dan Naive Bayes).
- `pages_about.py` — Halaman 6 (Tentang dan Batasan Data).
- `chatbot.py` — Modul asisten modular **Sobat Pantau**.
- `requirements.txt` — Daftar dependensi Python.

## Cara Menjalankan
Pastikan file `data_stunting_final.xlsx` berada di folder yang sama dengan `app.py`, lalu jalankan:

```bash
pip install -r requirements.txt
streamlit run app.py
# atau jika perintah streamlit belum terdaftar di PATH:
python -m streamlit run app.py
```
