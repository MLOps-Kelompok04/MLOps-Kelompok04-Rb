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
python -m dvc repro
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

Model terbaik dicatat pada MLflow dan didaftarkan ke Model Registry dengan nama `harga-rumah` serta alias `champion`.

### 4.5 Menjalankan Serving API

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

**Dokumentasi bukti eksperimen dan Model Registry:** TODO — tambahkan screenshot MLflow.

## 6. Hasil Eksperimen Model

Perbandingan performa model versi 1 (v1) dan versi 2 (v2) dilakukan menggunakan metrik evaluasi berikut:

| Metrik | v1 | v2 |
|---|---:|---:|
| MAE | TODO | TODO |
| MdAPE | TODO | TODO |
| RMSE | TODO | TODO |
| R² | TODO | TODO |

Keterangan:
- MAE mengukur rata-rata kesalahan absolut prediksi.
- MdAPE mengukur median persentase kesalahan absolut.
- RMSE memberikan penalti lebih besar terhadap kesalahan prediksi yang besar.
- R² mengukur proporsi variasi target yang dapat dijelaskan model.

**Catatan:** Nilai metrik harus diisi berdasarkan hasil eksperimen aktual pada MLflow, bukan perkiraan.

## 7. Pembagian Tugas

| Nama Anggota | NIM | Fokus Tugas | Branch |
|---|---|---|---|
| Refa Destiny Pranata | 123450016 | Data, DVC, validasi, split, simulasi batch baru | `123450016` |
| TODO | TODO | Eksperimen, Optuna, MLflow, registry, promosi | `feat/training` |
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

**Penggunaan AI Assistant:** TODO — cantumkan nama AI assistant dan bentuk bantuan yang digunakan sesuai ketentuan akademik.

## 9. CI/CD dan Pengujian

Repository menggunakan GitHub Actions untuk menjalankan pemeriksaan otomatis terhadap kode dan proses pembangunan Docker image.

Pemeriksaan CI meliputi:
- Linting menggunakan Ruff.
- Pengujian kode melalui test suite.
- Docker image build.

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
