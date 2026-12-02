# Alur kerja Git kelompok

Aturan: **jangan push langsung ke `main`**. Setiap fitur dikerjakan di branch sendiri,
lalu digabung lewat Pull Request (PR) setelah CI hijau dan di-review anggota lain.

## Langkah untuk setiap anggota

```bash
# 1. Ambil kode terbaru
git checkout main
git pull origin main

# 2. Buat branch sesuai peran (feat/data, feat/training, feat/api, feat/ci-monitoring)
git checkout -b feat/nama-fitur

# 3. Kerjakan, lalu commit kecil dan sering
git add <file-yang-diubah>
git commit -m "pesan singkat yang jelas"

# 4. Push branch ke GitHub
git push origin feat/nama-fitur
```

5. Buka GitHub, klik **Compare & pull request**, minta review anggota lain.
6. Setelah CI hijau dan ada yang approve, klik **Merge**.
7. Kembali ke langkah 1 sebelum mulai pekerjaan berikutnya.

## Aturan penting

- Hanya edit folder milik perananmu agar tidak konflik.
- File bersama (`requirements.txt`, `README.md`) diubah lewat PR kecil.
- Jangan commit kredensial (`.env`, token) atau data besar.
- Jangan menunggu hari terakhir untuk commit. Riwayat commit menentukan nilai kontribusi individu.
