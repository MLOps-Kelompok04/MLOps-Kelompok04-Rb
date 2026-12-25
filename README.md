# Prediksi Harga Rumah DKI Jakarta dengan Implementasi MLOps

[![CI](https://github.com/MLOps-Kelompok04/MLOps-Kelompok04-Rb/actions/workflows/ci.yml/badge.svg)](https://github.com/MLOps-Kelompok04/MLOps-Kelompok04-Rb/actions/workflows/ci.yml)

Project Akhir Machine Learning Operations (MLOps), Program Studi Sains Data, Institut Teknologi Sumatera. Kelompok 04.

## 1. Deskripsi Masalah

Calon pembeli, penjual, dan agen properti sering mengalami kesulitan dalam menentukan harga wajar sebuah rumah. Model machine learning dikembangkan untuk memberikan estimasi harga rumah berdasarkan karakteristik properti, seperti luas tanah, luas bangunan, jumlah kamar tidur, jumlah kamar mandi, carport, kecamatan, dan kota.

Sistem ini ditujukan bagi agen properti maupun platform listing properti yang membutuhkan estimasi harga awal sebagai bahan pertimbangan.

## 2. Dataset

Dataset yang digunakan adalah Jakarta House Price Dataset dari Kaggle.

- **Nama berkas:** `jakarta_house.csv`
- **Jumlah data:** 10.000 baris
- **Jumlah kolom:** 9 kolom
- **Sumber:** [Jakarta House Price Dataset – Kaggle](https://www.kaggle.com/datasets/abiyyurasyiq/jakarta-house-price-dataset)
- **Lisensi:** MIT License

Atribut dataset:

| Kolom | Keterangan |
|---|---|
| `price` | Harga rumah |
| `district` | Kecamatan |
| `city` | Kota |
| `bed_rooms` | Jumlah kamar tidur |
| `bath_rooms` | Jumlah kamar mandi |
| `carport` | Jumlah carport |
| `land_area` | Luas tanah |
| `building_area` | Luas bangunan |

Data mentah tidak disimpan langsung di GitHub, tetapi dikelola menggunakan Data Version Control (DVC). Informasi pengelolaan dataset dapat dilihat pada `data/README.md`.

## 3. Arsitektur Pipeline MLOps

Pipeline proyek mengintegrasikan pengelolaan data, eksperimen machine learning, model registry, serving, monitoring, dan retraining.

```mermaid
flowchart LR
    A[Dataset Rumah Jakarta] --> B[DVC]
    B --> C[Data Validation dan Preprocessing]
    C --> D[Training dan Hyperparameter Tuning]
    D --> E[MLflow Tracking]
    E --> F[MLflow Model Registry]
    F --> G[FastAPI Serving]
    G --> H[Docker Compose]
    H --> I[Monitoring Evidently]
    I --> J[Retraining]
    J --> D
```

## 4. Cara Menjalankan Project

### 4.1 Persiapan

Pastikan perangkat telah memiliki:
- Git
- Python
- Docker Desktop
- Docker Compose

Clone repository:

```bash
git clone https://github.com/MLOps-Kelompok04/MLOps-Kelompok04-Rb.git
cd MLOps-Kelompok04-Rb
```

Install dependencies:

```bash
pip install -r requirements.txt
pip install dvc-gdrive
```

### 4.2 Mengambil Dataset

Ambil dataset yang telah dilacak menggunakan DVC:

```bash
dvc pull
```

Jalankan pipeline data:

```bash
dvc repro
```

### 4.3 Menjalankan MLflow

Jalankan layanan MLflow:

```bash
docker compose up -d mlflow
```

MLflow dapat diakses melalui:

http://localhost:5000

### 4.4 Training dan Registrasi Model

Jalankan proses training:

```bash
python -m src.models.train --skip-tuning --tracking-uri http://localhost:5000
```

Model terbaik dicatat pada MLflow. Setelah itu daftarkan model ke Model Registry dengan nama `harga-rumah` serta alias `champion`:

```bash
python -m src.models.register
```

### 4.5 Retraining dan Promosi Model

Retraining melatih model v2 dengan hiperparameter v1 pada data latih ditambah sebagian batch data baru, lalu mendaftarkannya sebagai `challenger`. Skrip promosi membandingkan v2 dengan v1 dan memindahkan alias `champion` ke v2 hanya jika kriteria terpenuhi:

```bash
python -m src.models.retrain
python -m src.models.promote
```

Kriteria promosi (ditetapkan sebelum eksperimen):
- MAE v2 pada data baru turun minimal 5% dibanding v1.
- MAE v2 pada test set lama tidak memburuk lebih dari 3%.

Keputusan dan perbandingan lengkap tersimpan di `reports/v1_vs_v2.md` dan `reports/promotion_log.jsonl`. Informasi model ada di [MODEL_CARD.md](MODEL_CARD.md).

### 4.6 Menjalankan Serving API

Jalankan layanan API:

```bash
docker compose up -d --build api
```

Endpoint API:

| Endpoint | Metode | Keterangan |
|---|---|---|
| `/health` | GET | Memeriksa status API dan model |
| `/predict` | POST | Melakukan prediksi harga rumah |
| `/docs` | GET | Dokumentasi interaktif API |

Akses dokumentasi API:

http://localhost:8000/docs

Untuk menghentikan layanan:

```bash
docker compose down
```

**Catatan:** Pengambilan data DVC membutuhkan konfigurasi akses remote Google Drive. Urutan training dan serving juga mengharuskan model sudah tersedia di MLflow Registry dengan alias `champion`.

## 5. MLflow Tracking dan Model Registry

MLflow digunakan untuk mencatat eksperimen machine learning, menyimpan parameter, metrik, dan artefak model, serta mengelola model melalui Model Registry.

Model yang digunakan oleh layanan API diambil melalui:

```text
models:/harga-rumah@champion
```

Informasi eksperimen dan model dapat dilihat melalui MLflow UI:

http://localhost:5000

### Bukti eksperimen dan Model Registry

Eksperimen `harga-rumah-jakarta` memuat 25 run: 7 model dasar, 1 run induk Optuna dengan 15 trial bersarang, model terbaik `tuned_rf`, dan `retrain_v2`. Setiap run mencatat parameter, metrik (train, validasi, test), tag `data_hash` dan `git_commit`, serta artefak (`residuals.png`, `pred_vs_actual.png`, `feature_importance.png`).

**Daftar run eksperimen**

![Daftar run MLflow](docs/mlflow_runs.png)

**Detail run retraining `retrain_v2`**

![Detail retrain_v2](docs/mlflow_retrain_v2.png)

**Model Registry `harga-rumah`**: v2 memegang alias `champion`, v1 tanpa alias.

![Model Registry harga-rumah](docs/mlflow_registry.png)

**Perbandingan v1 (`tuned_rf`) dan v2 (`retrain_v2`)**

![Perbandingan v1 dan v2](docs/mlflow_compare.png)

Kolom kiri adalah `retrain_v2` (v2) dan kolom kanan adalah `tuned_rf` (v1).

Tag `new_batch_hash`, `new_batch_rows_used` (902), dan `parent_version` (1) hanya ada pada v2 sebagai bukti retraining.

![Tag v1 dan v2](docs/mlflow_tags.png)

## 6. Hasil Eksperimen Model

### 6.1 Pemilihan model v1

Model dibandingkan dengan **MAE validasi** (data test tidak dipakai untuk memilih model).

| Model | MAE validasi (Rp miliar) |
|---|---:|
| Baseline median | 5,766 |
| Ridge tanpa log target | 4,066 |
| Ridge dengan log target | 2,312 |
| RandomForest kecil | 2,022 |
| XGBoost kecil | 2,079 |
| RandomForest besar | 1,981 |
| XGBoost besar | 1,983 |
| **RandomForest + Optuna (v1, `tuned_rf`)** | **1,977** |

MAE test v1 adalah Rp2,211 miliar, sekitar 36,8% dari baseline (Rp6,000 miliar), sehingga memenuhi syarat masuk registry (<= 85% dari baseline).

### 6.2 Perbandingan v1 dan v2

v2 dilatih ulang dengan hiperparameter v1 pada data train ditambah separuh batch baru (902 baris). Separuh lainnya (903 baris) disisihkan sebagai uji agar perbandingan adil. Batch baru adalah simulasi drift, bukan data nyata bulan berikutnya.

**Test set lama**

| Metrik | v1 | v2 |
|---|---:|---:|
| MAE (Rp miliar) | 2,211 | 2,160 |
| MdAPE (%) | 16,5 | 16,3 |
| RMSE (Rp miliar) | 5,341 | 5,142 |
| R² | 0,794 | 0,809 |

**Batch baru (holdout)**

### 6.1 Evaluasi pada Data Test Lama

| Metrik | v1 (Champion) | v2 (Challenger) |
|---|---:|---:|
| MAE (Rp miliar) | 2,211 | 2,160 |
| MdAPE (%) | 16,5 | 16,3 |
| RMSE (Rp miliar) | 5,341 | 5,142 |
| R² | 0,794 | 0,809 |

### 6.2 Evaluasi pada Batch Data Baru

| Metrik | v1 (Champion) | v2 (Challenger) |
|---|---:|---:|
| MAE (Rp miliar) | 4,618 | 4,172 |
| MdAPE (%) | 24,2 | 21,9 |
| RMSE (Rp miliar) | 9,759 | 9,015 |
| R² | 0,725 | 0,765 |

MAE pada data baru turun 9,7% (syarat >= 5%) dan MAE pada test lama membaik 2,3% (batas memburuk <= 3%), sehingga **v2 dipromosikan menjadi champion**. Durasi retraining 7,7 detik.

Keterangan metrik:
- MAE mengukur rata-rata kesalahan absolut prediksi.
- MdAPE mengukur median persentase kesalahan absolut.
- RMSE memberikan penalti lebih besar terhadap kesalahan prediksi yang besar.
- R² mengukur proporsi variasi target yang dapat dijelaskan model.

## 7. Pembagian Tugas

| Nama Anggota | NIM | Fokus Tugas | Branch |
|---|---|---|---|
| Refa Destiny Pranata | 123450016 | Data, DVC, validasi, split, simulasi batch baru | `123450016` |
| Aditya Taufiqurohman | 123450032 | Eksperimen, Optuna, MLflow, registry, retraining, promosi | `123450032` |
| Dharu Cahyoaji | 123450023 | FastAPI, Docker, Compose, logging request | `123450023` |
| Ridho Benedictus Togi Manik | 123450060 | CI/CD, test suite, monitoring Evidently, trigger | `123450060` |

Seluruh anggota berkontribusi dalam penyusunan dokumentasi, slide presentasi, dan proses review Pull Request.

## 8. Sumber Kode, Tutorial, dan AI Assistant

Pengembangan proyek mengacu pada dokumentasi resmi dan sumber berikut:

- [MLflow Documentation](https://mlflow.org/docs/latest/index.html)
- [DVC Documentation](https://dvc.org/doc)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Docker Documentation](https://docs.docker.com/)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [Evidently Documentation](https://docs.evidentlyai.com/)

**Penggunaan AI Assistant:** Claude (Anthropic) digunakan sebagai asisten untuk bagian eksperimen, registry, retraining, dan promosi model (Aditya Taufiqurohman): membantu menyusun kerangka kode `train.py`, `register.py`, `retrain.py`, `promote.py`, menjelaskan konsep, membantu debugging, dan menyusun draf dokumentasi. Seluruh kode dijalankan, diuji, dan diperiksa oleh anggota kelompok, dan hasil angka diambil dari run MLflow aktual.

## 9. CI/CD, Pengujian, dan Monitoring

Repository menggunakan GitHub Actions untuk menjalankan pemeriksaan otomatis terhadap kode dan proses pembangunan Docker image.

Pemeriksaan CI meliputi:
- Linting menggunakan Ruff (`ruff check .`).
- Pengujian unit, model, monitoring, dan API melalui `pytest`.
- Docker image build (`docker build`).

Monitoring data drift dan kinerja model menggunakan Evidently (`src/monitoring/drift_report.py` dan `src/monitoring/check_trigger.py`):
- **Fitur utama yang dipantau:** `land_area`, `building_area`, `district`.
- **Aturan pemicu retraining:** mencetak `RETRAIN` bila `PSI > 0,2` pada fitur utama atau `MAE` batch baru naik `> 10%` dibanding `MAE` validasi `v1`; jika tidak, mencetak `OK`.
- **Keluaran:** laporan HTML Evidently disimpan di `reports/drift_report.html` dan ringkasan metrik (`MAE`, `MdAPE`, `RMSE`, `R²`, serta `PSI`) di `reports/drift_summary.json`.

Status CI dapat dilihat melalui:

[GitHub Actions – CI Workflow](https://github.com/MLOps-Kelompok04/MLOps-Kelompok04-Rb/actions/workflows/ci.yml)

## 10. Video Demonstrasi MLOps

Video demonstrasi proyek Prediksi Harga Rumah DKI Jakarta dengan Implementasi MLOps dapat diakses melalui Google Drive berikut:

**[Video Demo MLOps Kelompok 04 – Google Drive](https://drive.google.com/drive/folders/1np32PYUAxn5WXjydJz4IrbjiQUJAiDOq?usp=drive_link)**

Video demonstrasi mencakup implementasi pipeline MLOps, mulai dari eksperimen model, retraining, model registry, deployment API, hingga monitoring dan CI/CD.

## 11. Repository

Repository proyek:

https://github.com/MLOps-Kelompok04/MLOps-Kelompok04-Rb

Panduan kontribusi dan alur kerja Git dapat dilihat pada [CONTRIBUTING.md](https://github.com/MLOps-Kelompok04/MLOps-Kelompok04-Rb/blob/main/CONTRIBUTING.md).

### Video Demo

Video demonstrasi proyek Prediksi Harga Rumah DKI Jakarta dengan Implementasi MLOps dapat diakses melalui Google Drive:

**[Video Demo MLOps Kelompok 04 – Google Drive](https://drive.google.com/drive/folders/1np32PYUAxn5WXjydJz4IrbjiQUJAiDOq?usp=drive_link)**

## 11. Keterbatasan Integrasi dan Pengujian

Pada tahap akhir implementasi, MLflow Tracking Server mengalami kendala startup saat dijalankan melalui Docker Compose. Proses server tetap berjalan dengan penggunaan CPU tinggi, tetapi port 5000 belum dapat diakses.

Komponen yang telah berhasil:
- API Serving K4 pernah berhasil diuji menggunakan model versi 1.
- Endpoint `/health` dan `/predict` berhasil dijalankan.
- Validasi input tidak valid menghasilkan HTTP 422.
- Request log berhasil mencatat aktivitas prediksi.
- Retraining model versi 2 berhasil dilakukan.
- Model versi 2 berhasil dipromosikan menjadi alias `champion`.
- Evaluasi menunjukkan perbaikan MAE sebesar 9,5% pada data baru.

Keterbatasan yang belum terselesaikan:
- Startup MLflow Server di Docker belum berhasil diverifikasi.
- API Docker belum terbukti memuat model versi 2.
- Pengujian reload API setelah pergantian alias `champion` belum selesai.

Database dan artefak MLflow tetap dipertahankan agar proses integrasi dan pengujian dapat dilanjutkan tanpa mengulang retraining dan promosi model.

