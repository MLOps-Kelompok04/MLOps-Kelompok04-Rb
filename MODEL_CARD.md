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
- Model v1: RandomForest hasil Optuna (15 trial): `n_estimators=341`, `max_depth=23`,
  `min_samples_leaf=1`, `max_features=0.979`.

## Metrik
MAE adalah metrik utama karena mudah dibaca dalam Rupiah dan tidak terlalu dikuasai outlier
seperti RMSE.

| Model | MAE validasi |
|---|---|
| Baseline (median) | Rp5,77 miliar |
| Ridge tanpa log target | Rp4,07 miliar |
| Ridge dengan log target | Rp2,31 miliar |
| RandomForest (kecil / besar) | Rp2,02 / Rp1,98 miliar |
| XGBoost (kecil / besar) | Rp2,08 / Rp1,98 miliar |
| **RandomForest + Optuna (v1)** | **Rp1,98 miliar** |

Pada data test: MAE v1 **Rp2,21 miliar** berbanding baseline **Rp6,00 miliar**
(sekitar 37% dari baseline; syarat masuk registry adalah <= 85%).
Metrik v1 lain pada test: MdAPE 16,5%, RMSE Rp5,34 miliar, R2 0,794.

### Perbandingan v1 dan v2 setelah retraining
v2 dilatih ulang dengan hiperparameter v1 pada data train ditambah separuh batch baru
(5.232 baris). Separuh batch lainnya (903 baris) disisihkan sebagai uji agar perbandingan adil.

| Model | Data evaluasi | MAE (Rp miliar) | MdAPE (%) | RMSE (Rp miliar) | R2 |
|---|---|---|---|---|---|
| v1 | batch baru (holdout) | 4,618 | 24,2 | 9,759 | 0,725 |
| v2 | batch baru (holdout) | 4,172 | 21,9 | 9,015 | 0,765 |
| v1 | test lama | 2,211 | 16,5 | 5,341 | 0,794 |
| v2 | test lama | 2,160 | 16,3 | 5,142 | 0,809 |

MAE pada data baru turun 9,7% (syarat >= 5%) dan MAE pada test lama membaik 2,3% (batas
memburuk <= 3%), sehingga **v2 dipromosikan menjadi champion**. Tabel lengkap dan keputusan ada di
`reports/v1_vs_v2.md` dan `reports/promotion_log.jsonl`.

## Keterbatasan
- Tidak ada kolom waktu, sehingga model tidak bisa mengikuti tren harga dan tidak bisa
  dievaluasi berdasarkan urutan waktu.
- Harga pada data kemungkinan besar harga penawaran (listing) hasil pengumpulan data, bukan
  harga transaksi.
- Galat rata-rata masih sekitar Rp2 miliar pada data lama dan sekitar Rp4 miliar pada data baru yang bergeser. Gunakan hasilnya sebagai rentang kasar, bukan angka pasti.
- Batch data baru untuk retraining adalah **simulasi** (komposisi kota dan harga digeser sesuai
  `params.yaml`), bukan data nyata bulan berikutnya.
- Model tidak memakai informasi lokasi detail (jalan, akses, kondisi bangunan).

## Risiko bias
- Wilayah dengan sedikit data bisa diprediksi kurang akurat. Pada data latih, Jakarta Pusat hanya
  190 baris (Jakarta Selatan 1.307, Jakarta Barat 1.242, Jakarta Utara 821, Jakarta Timur 770).
  Banyak kecamatan hanya muncul 1 kali (misalnya Duta Garden, Tanjung Priok, Pondok Ranggon,
  Roxy, Simprug Garden), sehingga estimasi untuk kecamatan itu kurang andal.
- Harga penawaran dapat dipengaruhi cara penjual memasarkan, sehingga estimasi cenderung mengikuti
  kebiasaan penawaran, bukan nilai wajar.
- Model hanya valid untuk DKI Jakarta dan rentang harga yang lolos cleaning.
