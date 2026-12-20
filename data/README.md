# Data

Data mentah dilacak dengan DVC (`raw.dvc`), bukan disimpan di Git.

## Kolom `jakarta_house.csv`

| Kolom | Tipe | Keterangan |
|---|---|---|
| index | int | nomor baris (dibuang saat training) |
| price | int | harga rumah (Rupiah), target |
| district | str | kecamatan/kawasan (253 nilai unik) |
| city | str | kota administrasi (5 nilai) |
| bed_rooms | int | jumlah kamar tidur |
| bath_rooms | int | jumlah kamar mandi |
| carport | int | jumlah carport |
| land_area | float | luas tanah (m2) |
| building_area | float | luas bangunan (m2) |

## Catatan kualitas data (hasil pemeriksaan awal)
- Harga ekstrem (min Rp1,85 juta, max Rp900 miliar)
- Kamar tidur/mandi bernilai 0 dan sampai 63
- Nilai hilang: land_area (3), building_area (5)
- 0 baris duplikat

## Sumber dan lisensi
- Sumber: [Jakarta House Price Dataset (Kaggle)](https://www.kaggle.com/datasets/abiyyurasyiq/jakarta-house-price-dataset)
- Lisensi: MIT License

## Pipeline Data (`dvc repro`)

1. `clean_validate` (`src/data/clean_validate.py`): membuang kolom `index`, menangani nilai hilang, menyaring outlier ekstrem (`price` Rp100 juta–Rp100 miliar, kamar 1–20, carport 0–10, luas 10–10.000 m²), dan memvalidasi skema data menggunakan Pandera. Data mentah tidak memiliki baris duplikat. Hasil pembersihan disimpan sebagai `data/processed/clean.csv`.

2. `split` (`src/data/split.py`): memisahkan 20% data menjadi `data/new_batch/new_batch.csv` untuk simulasi *covariate drift* melalui `favored_weight` dan pergeseran harga (`price_shift: 0.25`). Sebanyak 80% data sisanya digunakan sebagai data historis, kemudian dibagi menjadi:
   - `train.csv` (60%)
   - `val.csv` (20%)
   - `test.csv` (20%)

   Pembagian data menggunakan `random_state=42`.

### Jumlah Data Setelah Pipeline

| Dataset | Jumlah Baris |
|---|---:|
| Data mentah (`jakarta_house.csv`) | 10.000 |
| Data bersih (`clean.csv`) | 9.023 |
| Train (`train.csv`) | 4.330 |
| Validation (`val.csv`) | 1.444 |
| Test (`test.csv`) | 1.444 |
| New batch (`new_batch.csv`) | 1.805 |