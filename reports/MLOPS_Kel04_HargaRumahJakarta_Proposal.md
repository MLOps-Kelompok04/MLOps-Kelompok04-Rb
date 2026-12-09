
# Proposal M1: Prediksi Harga Rumah DKI Jakarta dengan Pipeline MLOps

**Kelompok 4 – MLOps RB**

## 1. Anggota dan Pembagian Tugas

| Peran | Nama                        | NIM       | Fokus                                            | Branch    |
|-------|-----------------------------|-----------|--------------------------------------------------|-----------|
| A     | Refa Destiny Pranata        | 123450016 | Data, DVC, validasi, split, simulasi batch baru  | 123450016 |
| B     | Aditya Taufiqurohman        | 123450032 | Eksperimen, Optuna, MLflow, registry, promosi    | 123450032 |
| C     | Dharu Cahyoaji Sasongko     | 123450023 | FastAPI, Docker, Compose, logging request       | 123450023 |
| D     | Ridho Benedictus Togi Manik | 123450060 | CI/CD, test suite, monitoring Evidently, trigger | 123450060 |

## 2. Rumusan Masalah dan Pengguna Model

Harga rumah dipengaruhi luas tanah, luas bangunan, kamar tidur, kamar mandi, carport, dan lokasi, sehingga bervariasi besar di DKI Jakarta (5 wilayah, 253 district). Machine Learning dapat memberi estimasi yang lebih konsisten daripada penilaian manual, tetapi model yang dilatih sekali bisa menurun performanya saat data berubah, sehingga perlu dikelola dengan MLOps.

| No | Rumusan masalah                                                                                   | Tujuan                                                                                                 |
|----|---------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------|
| 1  | Bagaimana membangun model yang memperkirakan harga rumah DKI Jakarta dari karakteristik properti? | Membangun model prediksi dengan dua metode: Ridge Regression dan XGBoost.                              |
| 2  | Bagaimana mengelola model agar performanya terjaga saat data berubah?                             | Mengelola model lewat pipeline MLOps: versioning data, eksperimen, deployment, monitoring, retraining. |
| 3  | Bagaimana menentukan secara objektif kapan model baru layak menggantikan model berjalan?          | Menetapkan aturan promosi berbasis ambang MAE (bagian 4).                                              |

**Pengguna:** calon pembeli (estimasi sebelum membeli), penjual (pertimbangan harga jual), agen properti (alat bantu estimasi).

## 3. Dataset dan Rencana Simulasi Data Baru

- **Sumber:** [Jakarta House Price Dataset (Kaggle)](https://www.kaggle.com/datasets/abiyyurasyiq/jakarta-house-price-dataset)
- **Ukuran:** 10.000 baris, 9 kolom
- **Lisensi:** [ISI: lisensi dari halaman Kaggle]
- **Simulasi data baru:** karena tidak ada tanggal listing, dataset dibagi dengan random seed tetap dan diversi dengan DVC. **80% data historis** dibagi 60:20:20 (latih 4.800, validasi 1.600, uji lama 1.600 baris). **20% data baru** (2.000 baris) disimpan terpisah untuk mensimulasikan data bulan berikutnya.

## 4. Metrik Evaluasi dan Ambang Promosi

Metrik: MAE (utama, satuan rupiah), MdAPE, RMSE, dan R². Baseline: Dummy Regressor, hanya pembanding bagi dua metode di atas.

| Tahap                         | Aturan                                           | Data      |
|-------------------------------|--------------------------------------------------|-----------|
| Registrasi ke MLflow Registry | MAE tidak lebih dari 85% MAE baseline            | Uji lama  |
| Promosi v2 menjadi champion   | MAE v2 turun minimal 5% dibanding v1             | Data baru |
| Tanpa regresi                 | MAE v2 tidak memburuk lebih dari 3% dibanding v1 | Uji lama  |

Jika syarat promosi tidak terpenuhi, v1 tetap champion. Retraining dipicu jika Evidently mendeteksi drift signifikan atau MAE pada data baru naik melebihi batas yang disepakati.

## 5. Arsitektur Pipeline

Arsitektur pipeline MLOps yang dirancang untuk mendukung proses pengelolaan model prediksi harga rumah DKI Jakarta ditunjukkan pada gambar berikut.

![Arsitektur Pipeline MLOps](arsitektur.png)