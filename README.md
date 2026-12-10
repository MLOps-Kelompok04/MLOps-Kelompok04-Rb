# Prediksi Harga Rumah DKI Jakarta dengan Implementasi MLOps

[![CI](https://github.com/MLOps-Kelompok04/MLOps-Kelompok04-Rb/actions/workflows/ci.yml/badge.svg)](https://github.com/MLOps-Kelompok04/MLOps-Kelompok04-Rb/actions/workflows/ci.yml)

Project Akhir Machine Learning Operations (MLOps), Sains Data ITERA.
Kelompok 04.

## 1. Deskripsi masalah

Calon pembeli, penjual, dan agen properti sulit menentukan harga wajar sebuah rumah.
Model regresi memberi estimasi harga dari atribut rumah (luas tanah, luas bangunan,
kamar tidur, kamar mandi, carport, kecamatan, kota).

Pengguna model: agen properti atau platform listing yang butuh estimasi harga awal.

## 2. Dataset

- Berkas: `jakarta_house.csv` (10.000 baris, 9 kolom)
- Sumber: [Jakarta House Price Dataset (Kaggle)](https://www.kaggle.com/datasets/abiyyurasyiq/jakarta-house-price-dataset)
- Lisensi: MIT License
- Kolom: `price`, `district`, `city`, `bed_rooms`, `bath_rooms`, `carport`, `land_area`, `building_area`
- Data mentah TIDAK disimpan di Git, tetapi dilacak DVC (lihat `data/README.md`).

## 3. Arsitektur pipeline

TODO: tempel diagram (Data -> Eksperimen -> Registry -> Serving -> Monitoring -> Retraining).

## 4. Cara menjalankan dari nol

```bash
git clone https://github.com/MLOps-Kelompok04/MLOps-Kelompok04-Rb.git
cd MLOps-Kelompok04-Rb
pip install -r requirements.txt
dvc pull
docker compose up
```

(Bagian `dvc pull` dan `docker compose up` akan berfungsi setelah tahap data dan serving selesai.)

## 5. Tracking MLflow

TODO: tautan/screenshot MLflow.

## 6. Hasil v1 vs v2

TODO: tabel perbandingan metrik (MAE, MdAPE, RMSE, R2) v1 vs v2.

## 7. Pembagian tugas

| Anggota | Fokus | Branch |
|---|---|---|
| A (Refa Destiny Pranata) | Data, DVC, validasi, split, simulasi batch baru | `123450016` |
| B (TODO nama) | Eksperimen, Optuna, MLflow, registry, promosi | `feat/training` |
| C (TODO nama) | FastAPI, Docker, Compose, logging request | `feat/api` |
| D (Ridho Benedictus Togi Manik) | CI/CD, test suite, monitoring Evidently, trigger | `123450060` |

Semua anggota ikut menulis README dan slide serta saling mereview PR.
Alur kerja Git: lihat [CONTRIBUTING.md](CONTRIBUTING.md).

## 8. Sumber kode tutorial / AI assistant

TODO: cantumkan bila ada (wajib menurut aturan akademik).
