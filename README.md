# TerraFlare (v13.1) — Sistem Peringatan Dini & Pemetaan Risiko Karhutla

**TerraFlare v13.1** adalah sistem peringatan dini kebakaran hutan dan lahan (karhutla) berbasis *Geospatial Machine Learning* yang memprediksi risiko kemunculan titik api **14 hari ke depan** secara *native* pada **level Kecamatan (GADM 4.1 ADM3)** di 5 provinsi prioritas Sumatera dan Kalimantan.

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://terraflare.streamlit.app)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-LightGBM-CatBoost-D9381E)
![GEE](https://img.shields.io/badge/Google%20Earth%20Engine-Multi--Satelit-4285F4)

---

## Ringkasan Proyek

Pendekatan prediksi karhutla berbasis grid `5,5 km` cenderung menghasilkan *false alarm* tinggi dan menumpuk kuota patroli pada sedikit klaster besar. **TerraFlare v13.1** memformulasi ulang target secara *native* ke **797 Kecamatan** di **Riau, Jambi, Sumatera Selatan, Kalimantan Barat, dan Kalimantan Tengah** (248.664 baris panel kausal `2020–2025`).

Sistem ini dirancang sebagai **lapisan kecerdasan prediktif 14 hari di hulu** yang melengkapi sistem pemantauan *real-time* nasional seperti **SiPongi+**—membantu tim lapangan memprioritaskan patroli pencegahan dan pembasahan lahan gambut sebelum api membesar.

---

## Fitur Utama Aplikasi

* **Peta Poligon Interaktif (Folium GIS):** Visualisasi risiko berbasis batas poligon resmi **GADM 4.1 ADM3** dengan sinkronisasi instan antara tampilan **Zona Kecamatan** dan agregasi **Zona Kabupaten/Kota**.
* **Tingkat Risiko Terkalibrasi:** Klasifikasi probabilitas 14 hari ke depan menjadi 4 tingkat: **Kritis (`≥50%`)**, **Tinggi (`40%–50%`)**, **Waspada (`30%–40%`)**, dan **Aman (`<30%`)**.
* **Preset Ambang Operasional & Guardrail Fisik:** Pilihan mode *Seimbang (`≥30%`)*, *Presisi Tinggi (`≥40%`)*, *Fokus Inti (`≥50%`)*, *Sapuan Luas (`≥20%`)*, atau *Kustom*, dilengkapi **Guardrail Fisik** otomatis yang menyaring *false alarm* pada hujan lebat (`>80 mm/pekan`) dan dominasi air/permukiman (`>60%`) saat tidak ada titik api aktif (`lag0 = 0`).
* **Evaluasi *Backtest* & Simulasi *Trade-Off* Otomatis:** Verifikasi langsung terhadap data aktual NASA FIRMS (via GEE atau unggah CSV) dengan metrik *Precision*, *Recall*, *F1*, *Capture Titik Api*, serta kurva *trade-off* ambang probabilitas (`10%–70%`).
* **Ekspor Laporan Lapangan:** Unduh daftar prioritas kecamatan siaga dalam format **`.CSV`** maupun **`.KML`** (siap dibuka di Google Earth Pro/Web).

---

## Arsitektur & Alur Kerja End-to-End (v13.1)

```mermaid
flowchart LR
    subgraph S1["1. Akuisisi Data & Spasial"]
        direction TB
        A1["Data Multi-Satelit (GEE)<br/>FIRMS · CHIRPS · ERA5-Land<br/>MODIS NDMI · WorldCover · Hansen · SRTM"]
        A2["Pemetaan Spasial ADM3<br/>Grid 0,05° → 797 Kecamatan<br/>(GADM 4.1 · 5 Provinsi)"]
        A3["Agregasi Panel Kausal<br/>248.664 baris (2020–2025)<br/>Fitur strictly s.d. t-1"]
        A1 --> A2 --> A3
    end

    subgraph S2["2. Rekayasa 94 Fitur (v13.1)"]
        direction TB
        B1["Anomali & Klimatologi (+24 Baru)<br/>vpd_anom_z · rain_4w_anom_ratio<br/>hist_rate_same_season · season_x_vpd"]
        B2["Histori Api & Burn-Out<br/>lag0..3 · sum4..26 · EWMA<br/>weeks_since · consec_active_weeks"]
        B3["Propagasi Spasial & Angin<br/>Tetangga Ring-1 & Ring-2<br/>Upwind Fire · Konteks Kabupaten"]
        B4["Formulasi Target 14 Hari<br/>Klasifikasi: y_14d ≥ 1<br/>Regresi: log1p(firms_14d)"]
        B1 --> B2 --> B3 --> B4
    end

    subgraph S3["3. Training & Ensemble (Kaggle GPU)"]
        direction TB
        C1["5-Fold Yearly OOF (2020–2024)<br/>Recency Decay Weight (2024: 1,25×)<br/>11 Safe Monotone Constraints"]
        C2["Multi-Task Ensemble (3 Model)<br/>XGBoost (Cls+Reg) · LightGBM (Cls+Reg)<br/>CatBoost (Cls) + Meta-Blender"]
        C3["Kalibrasi Beta & Test 2025<br/>PR-AUC: 0,450 · ROC-AUC: 0,853<br/>Best F1: 47,8%"]
        C4["Artefak Bundel v13.1<br/>25 Model Fold + Metadata JSON<br/>climatology_kec_v13_1.parquet"]
        C1 --> C2 --> C3 --> C4
    end

    subgraph S4["4. Deployment TerraFlare"]
        direction TB
        D1["Inferensi Real-Time<br/>Streamlit Cloud + GEE<br/>NASA FIRMS Live + Klimatologi"]
        D2["Filter Anti-False-Alarm<br/>Guardrail Fisik (Hujan & Non-Veg)<br/>Preset Ambang (≥30% Optimal F1)"]
        D3["Dashboard & Output Lapangan<br/>Peta Poligon Kec ↔ Kab · Evaluasi Hit/Miss<br/>Kurva Trade-off · Ekspor CSV & KML"]
        D1 --> D2 --> D3
    end

    S1 --> S2 --> S3 --> S4
```

### Detail Teknis Model
* **Sumber Data Satelit:** NASA FIRMS (1 km, `2016–2025`), CHIRPS (curah hujan 1w–13w & hari kering), ERA5-Land (VPD, Tmax, kelembapan tanah, vektor angin `u10`/`v10`), MODIS NDMI (kelembapan vegetasi bebas awan), ESA WorldCover v200, Hansen GFC (`v1.12`), dan SRTM.
* **94 Fitur Kausal (`t-1`):** 70 fitur dasar Kecamatan + 24 fitur baru v13.1 (anomali cuaca lokal, klimatologi musiman `±3` pekan lalu dengan `season_x_vpd` sebagai kontributor *Feature Gain* #1, propagasi tetangga Ring-1/Ring-2, *Upwind Fire Exposure*, dan konteks Kabupaten).
* **Multi-Task Ensemble (25 Model Fold):** 5-Fold *Yearly Out-of-Fold* (`2020–2024`) menggabungkan `XGBoost` (Cls+Reg), `LightGBM` (Cls+Reg, *native categorical* `prov_id` & `kab_id`), dan `CatBoost` (Cls) menggunakan **Meta-Blender Logistik Non-Negatif** (`lgb_cls 0,49` · `cat_cls 0,43` · `xgb_cls 0,16` · `xgb_reg 0,05`) + **Beta Calibration** pada OOF `2022–2024`.

---

## Hasil Evaluasi

### 1. Benchmark Temporal Out-of-Sample (Seluruh Tahun 2025 · 797 Kecamatan)

| Metrik | Baseline v13 (Single XGB) | TerraFlare v13.1 (Deployed Ensemble) |
| :--- | :---: | :---: |
| **PR-AUC** | 0,426 | **0,450** *(LGBM tunggal: 0,452)* |
| **ROC-AUC** | — | **0,853** |
| **Best F1 Kecamatan** | — | **47,8%** *(ambang optimal ~30%)* |
| **Presisi pada Ambang ≥50%** | — | **≥ 60,5%** |

### 2. Contoh Uji Operasional (Provinsi Riau)
* **Periode 14–27 Agustus 2026 (14 Hari, Ambang 30%):** Precision Kecamatan **`67,3%`** (`35/52`), Recall Kecamatan **`77,8%`** (`35/45`), F1 **`72,2%`** *(optimal `72,7%` di ambang `35%`)*, dan **Capture Titik Api `91,4%`** (`1.003 / 1.097` deteksi FIRMS).
* **Periode 17–30 Agustus 2024 (14 Hari):** Recall Kecamatan **`80,0%`** (`12/15`), Precision Kabupaten/Kota **`75,0%`** (`6/8`), dan **Capture Titik Api `92,4%`** (`279 / 302` deteksi FIRMS).

---

## Struktur Repositori

```text
TerraFlare/
├── app.py                                       # Aplikasi utama Streamlit (peta, inferensi, backtest, ekspor)
├── requirements.txt                             # Daftar dependensi Python
├── TerraFlare_v13_1_End_to_End_Pipeline.ipynb   # Notebook training end-to-end (GEE -> 94 fitur -> 25 model fold)
├── artifacts_v13_1/                             # Bundel model final v13.1
│   ├── xgb_cls_fold0..4.json                    # 5-Fold XGBoost Classifier
│   ├── xgb_reg_fold0..4.json                    # 5-Fold XGBoost Regressor
│   ├── lgb_cls_fold0..4.txt                     # 5-Fold LightGBM Classifier
│   ├── lgb_reg_fold0..4.txt                     # 5-Fold LightGBM Regressor
│   ├── cat_cls_fold0..4.cbm                     # 5-Fold CatBoost Classifier
│   ├── metadata_v13_1_kec.json                  # Urutan fitur, bobot meta-blender, parameter Beta Calibration
│   ├── climatology_kec_v13_1.parquet            # Referensi klimatologi lokal per kecamatan (<200 KB)
│   └── *.csv                                    # Tabel feature importance, benchmark, & simulasi false alarm
├── data/
│   └── gadm41_IDN_3.json.zip                    # Batas poligon Kecamatan GADM 4.1 (disarankan disimpan lokal)
└── .streamlit/
    ├── config.toml                              # Konfigurasi tema UI
    └── secrets.toml                             # Kredensial GEE Service Account & NASA FIRMS (jangan di-commit!)
```

---

## Instalasi & Menjalankan Lokal

### 1. Clone Repositori & Instal Dependensi
```bash
git clone [https://github.com/notlnss/TerraFlare.git](https://github.com/notlnss/TerraFlare.git)
cd TerraFlare
pip install -r requirements.txt
```

### 2. Konfigurasi Kredensial (`.streamlit/secrets.toml`)
Buat file `.streamlit/secrets.toml` (atau masukkan di menu **Settings → Secrets** pada Streamlit Cloud):

```toml
NASA_FIRMS_KEY = "YOUR_NASA_FIRMS_MAP_KEY"

[gee_service_account]
type = "service_account"
project_id = "your-gcp-project-id"
private_key_id = "..."
private_key = "-----BEGIN PRIVATE KEY-----\n...\n-----END PRIVATE KEY-----\n"
client_email = "your-sa@your-gcp-project-id.iam.gserviceaccount.com"
client_id = "..."
auth_uri = "[https://accounts.google.com/o/oauth2/auth](https://accounts.google.com/o/oauth2/auth)"
token_uri = "[https://oauth2.googleapis.com/token](https://oauth2.googleapis.com/token)"
```

> **Catatan Poligon GADM 4.1:** Sangat disarankan menyimpan file `gadm41_IDN_3.json.zip` di folder `data/` agar aplikasi tetap berjalan cepat dan tidak terganggu jika server eksternal `geodata.ucdavis.edu` sedang *timeout*.

### 3. Jalankan Aplikasi
```bash
streamlit run app.py
```

---

## Limitasi Sistem

* **Cakupan Wilayah:** Model dilatih khusus pada 5 provinsi Sumatera & Kalimantan (797 Kecamatan) dan belum mencakup wilayah Indonesia bagian timur.
* **Faktor Antropogenik:** Sumber pemicu berbasis aktivitas manusia (pembukaan lahan mendadak atau faktor sosial-ekonomi) tidak terpantau langsung oleh satelit cuaca, sehingga tetap berpotensi menimbulkan *false negative* atau *false alarm* lokal.
* **Latensi Data Satelit:** Produk CHIRPS dan ERA5-Land di GEE memiliki jeda rilis beberapa hari; aplikasi mengatasinya dengan menggeser jendela pengamatan secara kausal ke tanggal rilis terbaru agar tidak menghasilkan curah hujan `0 mm` palsu.
* **Peran Operasional:** TerraFlare adalah sistem pendukung keputusan (*decision support*) untuk prioritas patroli pencegahan, bukan pengganti verifikasi lapangan (*groundcheck*) resmi.

---
 
