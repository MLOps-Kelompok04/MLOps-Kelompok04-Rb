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
- 526 baris duplikat

## Sumber dan lisensi
- Sumber: [Jakarta House Price Dataset (Kaggle)](https://www.kaggle.com/datasets/abiyyurasyiq/jakarta-house-price-dataset)
- Lisensi: MIT License

## Pipeline data (`dvc repro`)
1. `clean_validate` (`src/data/clean_validate.py`): membuang kolom `index`, menghapus duplikat dan nilai hilang, menyaring outlier ekstrem (`price` Rp100 juta–Rp100 miliar, kamar 1–20, carport 0–10, luas 10–10.000 m²), dan memvalidasi skema dengan Pandera -> `data/processed/clean.csv`.
2. `split` (`src/data/split.py`): memisahkan 20% `data/new_batch/new_batch.csv` (simulasi covariate drift via `favored_weight` & pergeseran harga `price_shift: 0.25`) dan 80% data historis menjadi `train.csv` (60%), `val.csv` (20%), dan `test.csv` (20%) dengan `random_state=42`.

Data mentah (jakarta_house.csv): 10000 baris
Data bersih lolos Pandera (clean.csv): 9023 baris
train.csv (60% historis): 4330 baris
val.csv (20% historis): 1444 baris
test.csv (20% historis): 1444 baris
new_batch.csv (20% simulasi bulan depan): 1805 baris
