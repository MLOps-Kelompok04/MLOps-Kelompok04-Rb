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
TODO: isi tautan dan lisensi dataset.
