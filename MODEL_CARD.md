# Model Card: Prediksi Harga Rumah DKI Jakarta

Model: `harga-rumah` (MLflow Model Registry). Versi pertama (v1) adalah RandomForest
hasil tuning Optuna dengan transformasi log pada target harga.

## Tujuan dan batas penggunaan
Memberi **estimasi harga awal** rumah di DKI Jakarta dari luas tanah, luas bangunan, jumlah
kamar tidur, kamar mandi, carport, kota, dan kecamatan. Cocok untuk gambaran kasar sebelum
mencari data pembanding. **Bukan** pengganti penilaian properti resmi (appraisal) dan tidak
boleh dipakai sendiri untuk keputusan jual-beli, kredit, atau pajak.

## Data latih
- Sumber: Jakarta House Price Dataset (Kaggle, `abiyyurasyiq/jakarta-house-price-dataset`), lisensi MIT.
- Data mentah 10.000 baris, setelah cleaning dan validasi (Pandera) tersisa **9.023 baris**
  (kolom `index` dibuang, duplikat dihapus, nilai di luar batas wajar disaring; batas ada di `params.yaml`).
- Pembagian (seed 42): 20% disisihkan sebagai **batch baru** untuk simulasi retraining (1.805 baris);
  sisanya 80% dibagi train 4.330, validasi 1.444, test 1.444.
- Fitur: `land_area`, `building_area`, `bed_rooms`, `bath_rooms`, `carport`, `city`, `district`.
  Target: `price` (Rupiah).

## Model dan pelatihan
- Pipeline: log1p dan standardisasi luas, standardisasi jumlah kamar/carport, one-hot `city`,
  target encoding `district`, lalu estimator. Harga dilatih dalam skala log (`log1p`) dan
  dikembalikan ke Rupiah (`expm1`).
- Algoritma yang dibandingkan: baseline median (Dummy), Ridge, RandomForest, XGBoost.
  Pemenang dipilih dari **MAE validasi**; data test tidak dipakai untuk memilih model.
- Model v1: RandomForest hasil Optuna (15 trial): `n_estimators=492`, `max_depth=23`,
  `min_samples_leaf=1`, `max_features=0.687`.

## Metrik
MAE adalah metrik utama karena mudah dibaca dalam Rupiah dan tidak terlalu dikuasai outlier
seperti RMSE.

| Model | MAE validasi |
|---|---|
| Baseline (median) | Rp5,77 miliar |
| Ridge tanpa log target | Rp4,07 miliar |
| Ridge dengan log target | Rp2,31 miliar |
| RandomForest (kecil / besar) | Rp2,02 / Rp1,98 miliar |
| XGBoost (kecil / besar) | Rp2,09 / Rp2,00 miliar |
| **RandomForest + Optuna (v1)** | **Rp1,96 miliar** |

Pada data test: MAE v1 **Rp2,21 miliar** berbanding baseline **Rp6,00 miliar**
(sekitar 37% dari baseline; syarat masuk registry adalah <= 85%).
MdAPE, RMSE, dan R2 pada test: TODO (salin dari run `tuned_rf` di MLflow).

Perbandingan v1 dan v2 setelah retraining: TODO (diisi setelah `retrain` dan `promote` dijalankan).

## Keterbatasan
- Tidak ada kolom waktu, sehingga model tidak bisa mengikuti tren harga dan tidak bisa
  dievaluasi berdasarkan urutan waktu.
- Harga pada data kemungkinan besar harga penawaran (listing) hasil pengumpulan data, bukan
  harga transaksi.
- Galat rata-rata masih sekitar Rp2 miliar. Gunakan hasilnya sebagai rentang kasar, bukan angka pasti.
- Batch data baru untuk retraining adalah **simulasi** (komposisi kota dan harga digeser sesuai
  `params.yaml`), bukan data nyata bulan berikutnya.
- Model tidak memakai informasi lokasi detail (jalan, akses, kondisi bangunan).

## Risiko bias
- Wilayah dengan sedikit data (TODO: sebutkan kota/kecamatan paling sedikit dari laporan split)
  bisa diprediksi kurang akurat.
- Harga penawaran dapat dipengaruhi cara penjual memasarkan, sehingga estimasi cenderung mengikuti
  kebiasaan penawaran, bukan nilai wajar.
- Model hanya valid untuk DKI Jakarta dan rentang harga yang lolos cleaning.
