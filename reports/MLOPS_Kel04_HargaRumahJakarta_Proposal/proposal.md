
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
